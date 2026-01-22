"""Model performance comparison benchmark.

Compares different spaCy models for speed vs accuracy tradeoffs.
Goal: Find configurations that maintain confidence >= 0.70 with latency < 1s.
"""

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import structlog

from src.extractors.text_extractor import SpacyModel, preload_model, clear_model_cache

logger = structlog.get_logger(__name__)


@dataclass
class ModelMetrics:
    """Metrics for a single model run.
    
    Attributes:
        model: spaCy model name.
        latency_ms: Processing time (excluding model load).
        load_time_ms: Time to load model.
        entity_count: Number of entities extracted.
        relation_count: Number of relations extracted.
        confidence: Final confidence score.
        ner_count: Number of NER entities.
        chunk_count: Number of noun chunk entities.
        meets_target: Whether latency < 1s AND confidence >= 0.70.
    """
    model: str
    latency_ms: float
    load_time_ms: float
    entity_count: int
    relation_count: int
    confidence: float
    ner_count: int = 0
    chunk_count: int = 0
    meets_target: bool = False


def benchmark_model(
    model_name: str,
    text: str,
    threshold: float = 0.7,
    warm_cache: bool = True,
) -> ModelMetrics:
    """Benchmark a single spaCy model.
    
    Args:
        model_name: The spaCy model to test.
        text: Input text.
        threshold: Confidence threshold.
        warm_cache: If True, preload model before timing.
        
    Returns:
        ModelMetrics for this model.
    """
    from src.extractors.text_extractor import TextExtractor
    from src.core.merger import SemanticMerger
    from src.confidence.scorer import ConfidenceScorer
    
    # Clear cache to get fresh load time
    clear_model_cache()
    
    # Measure load time
    load_start = time.perf_counter()
    preload_model(model_name)
    load_time_ms = (time.perf_counter() - load_start) * 1000
    
    # Now measure processing time with warm cache
    extractor = TextExtractor(model_name=model_name)
    merger = SemanticMerger()
    scorer = ConfidenceScorer()
    
    start = time.perf_counter()
    entities, relations = extractor.extract(text)
    core = merger.merge([(entities, relations)])
    confidence = scorer.compute(core)
    latency_ms = (time.perf_counter() - start) * 1000
    
    # Count NER vs noun chunks
    ner_count = sum(1 for e in entities if e.attributes and e.attributes.get("extraction_method") == "ner")
    chunk_count = sum(1 for e in entities if e.attributes and e.attributes.get("extraction_method") == "noun_chunk")
    
    # Check if meets target
    meets_target = latency_ms < 1000 and confidence >= threshold
    
    return ModelMetrics(
        model=model_name,
        latency_ms=latency_ms,
        load_time_ms=load_time_ms,
        entity_count=len(entities),
        relation_count=len(relations),
        confidence=confidence,
        ner_count=ner_count,
        chunk_count=chunk_count,
        meets_target=meets_target,
    )


def run_comparison(
    text: str,
    models: list[str] | None = None,
    threshold: float = 0.7,
) -> list[ModelMetrics]:
    """Run comparison across multiple models.
    
    Args:
        text: Input text.
        models: List of model names. Defaults to all SpacyModel options.
        threshold: Confidence threshold.
        
    Returns:
        List of ModelMetrics, sorted by latency.
    """
    if models is None:
        models = [m.value for m in SpacyModel]
    
    results = []
    for model in models:
        logger.info("benchmarking_model", model=model)
        try:
            metrics = benchmark_model(model, text, threshold)
            results.append(metrics)
            logger.info(
                "model_benchmark_complete",
                model=model,
                latency_ms=f"{metrics.latency_ms:.1f}",
                confidence=f"{metrics.confidence:.3f}",
                entities=metrics.entity_count,
                meets_target=metrics.meets_target,
            )
        except Exception as e:
            logger.error("model_benchmark_failed", model=model, error=str(e))
    
    # Sort by latency
    results.sort(key=lambda m: m.latency_ms)
    return results


def format_comparison_table(metrics: list[ModelMetrics]) -> str:
    """Format metrics as a readable table.
    
    Args:
        metrics: List of ModelMetrics.
        
    Returns:
        Formatted table string.
    """
    lines = [
        "",
        "=" * 90,
        "MODEL PERFORMANCE COMPARISON",
        "=" * 90,
        f"{'Model':<20} {'Load (ms)':<12} {'Process (ms)':<14} {'Entities':<10} {'Conf':<8} {'Target?':<8}",
        "-" * 90,
    ]
    
    for m in metrics:
        target_str = "✓ YES" if m.meets_target else "✗ NO"
        lines.append(
            f"{m.model:<20} {m.load_time_ms:<12.1f} {m.latency_ms:<14.1f} "
            f"{m.entity_count:<10} {m.confidence:<8.3f} {target_str:<8}"
        )
    
    lines.append("-" * 90)
    
    # Find best options
    meeting_target = [m for m in metrics if m.meets_target]
    if meeting_target:
        best = meeting_target[0]  # Already sorted by latency
        lines.append(f"\n✓ RECOMMENDED: {best.model}")
        lines.append(f"  - Latency: {best.latency_ms:.1f}ms (< 1000ms target)")
        lines.append(f"  - Confidence: {best.confidence:.3f} (>= 0.70 target)")
        lines.append(f"  - Speedup vs TRF: {metrics[-1].latency_ms / best.latency_ms:.1f}x")
    else:
        lines.append("\n✗ No model meets both targets (latency < 1s AND confidence >= 0.70)")
        lines.append("  Consider adjusting threshold or using GPU acceleration.")
    
    lines.append("=" * 90)
    return "\n".join(lines)


# Test sentence with named entities AND common nouns
DEFAULT_TEST_TEXT = (
    "John Smith works at Google in New York City. "
    "He met Sarah Johnson at Central Park yesterday. "
    "A dog was playing with a ball near the fountain."
)


def main() -> None:
    """CLI entry point for model comparison benchmark."""
    parser = argparse.ArgumentParser(description="spaCy Model Performance Comparison")
    parser.add_argument("--text", type=str, default=DEFAULT_TEST_TEXT)
    parser.add_argument(
        "--models", 
        nargs="+", 
        default=None,
        help="Models to test. Default: all (sm, md, lg, trf)"
    )
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    # Parse model names
    models = args.models
    if models:
        # Allow short names
        model_map = {
            "sm": SpacyModel.SM.value,
            "md": SpacyModel.MD.value,
            "lg": SpacyModel.LG.value,
            "trf": SpacyModel.TRF.value,
        }
        models = [model_map.get(m, m) for m in models]
    
    logger.info("starting_model_comparison", models=models or "all", threshold=args.threshold)
    
    # Run comparison
    metrics = run_comparison(args.text, models, args.threshold)
    
    # Print table
    print(format_comparison_table(metrics))
    
    # Save results
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "threshold": args.threshold,
        "input_text": args.text,
        "metrics": [asdict(m) for m in metrics],
        "recommendation": next(
            (m.model for m in metrics if m.meets_target), 
            None
        ),
    }
    
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        logger.info("results_saved", path=args.output)


if __name__ == "__main__":
    main()
