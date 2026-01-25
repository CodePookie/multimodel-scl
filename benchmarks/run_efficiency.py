"""Efficiency benchmarks: latency, memory, token count, storage.

Compares SCL against baselines on computational efficiency metrics.
"""

import argparse
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class EfficiencyMetrics:
    """Efficiency metrics for a single run.

    Attributes:
        method: Name of the method (scl, clip, embedding_only).
        latency_ms: Processing time in milliseconds.
        memory_mb: Peak memory usage in megabytes.
        token_count: Estimated token count for LLM.
        storage_kb: Storage footprint in kilobytes.
        entity_count: Number of entities (SCL only).
        relation_count: Number of relations (SCL only).
    """

    method: str
    latency_ms: float
    memory_mb: float
    token_count: int
    storage_kb: float
    entity_count: int = 0
    relation_count: int = 0


def run_scl_benchmark(
    text: str | None = None,
    image: str | Path | None = None,
    threshold: float = 0.7,
    text_model: str = "en_core_web_trf",
) -> EfficiencyMetrics:
    """Run SCL pipeline and collect efficiency metrics.

    Args:
        text: Text input.
        image: Image path.
        threshold: Confidence threshold.
        text_model: spaCy model for text extraction.

    Returns:
        EfficiencyMetrics for SCL.
    """
    from src.pipeline import SCLPipeline

    pipeline = SCLPipeline(confidence_threshold=threshold, text_model=text_model)
    result = pipeline.process(text=text, image=image)

    # Estimate storage from JSON size
    json_size = len(result.core.to_json().encode("utf-8"))

    return EfficiencyMetrics(
        method="scl",
        latency_ms=result.latency_ms,
        memory_mb=result.memory_bytes / 1024 / 1024,
        token_count=result.token_count,
        storage_kb=json_size / 1024,
        entity_count=len(result.core.entities),
        relation_count=len(result.core.relations),
    )


def run_clip_benchmark(
    text: str | None = None,
    image: str | Path | None = None,
) -> EfficiencyMetrics:
    """Run CLIP baseline and collect efficiency metrics.

    Args:
        text: Text input.
        image: Image path.

    Returns:
        EfficiencyMetrics for CLIP.
    """
    from baselines.clip_baseline import CLIPBaseline

    baseline = CLIPBaseline()
    result = baseline.process(text=text, image=image)

    # Token count: embedding dimension (not directly comparable)
    token_count = 0
    if result.text_embedding is not None:
        token_count += result.text_embedding.shape[0]
    if result.image_embedding is not None:
        token_count += result.image_embedding.shape[0]

    return EfficiencyMetrics(
        method="clip",
        latency_ms=result.latency_ms,
        memory_mb=result.memory_bytes / 1024 / 1024,
        token_count=token_count,
        storage_kb=result.storage_bytes / 1024,
    )


def run_embedding_only_benchmark(
    text: str | None = None,
    image: str | Path | None = None,
) -> EfficiencyMetrics:
    """Run embedding-only baseline.

    Args:
        text: Text input.
        image: Image path.

    Returns:
        EfficiencyMetrics for embedding-only.
    """
    from baselines.embedding_only import EmbeddingOnlyBaseline

    baseline = EmbeddingOnlyBaseline()
    result = baseline.process(text=text, image=image)

    return EfficiencyMetrics(
        method="embedding_only",
        latency_ms=result.latency_ms,
        memory_mb=result.memory_bytes / 1024 / 1024,
        token_count=result.total_dimensions,
        storage_kb=result.storage_bytes / 1024,
    )


def run_all_benchmarks(
    text: str | None = None,
    image: str | Path | None = None,
    methods: list[str] | None = None,
    text_model: str = "en_core_web_trf",
) -> list[EfficiencyMetrics]:
    """Run all benchmarks and collect metrics.

    Args:
        text: Text input.
        image: Image path.
        methods: List of methods to benchmark. Defaults to all.
        text_model: spaCy model for text extraction.

    Returns:
        List of EfficiencyMetrics.
    """
    methods = methods or ["scl", "clip", "embedding_only"]
    results = []

    for method in methods:
        logger.info("running_benchmark", method=method)

        try:
            if method == "scl":
                metrics = run_scl_benchmark(text=text, image=image, text_model=text_model)
            elif method == "clip":
                metrics = run_clip_benchmark(text=text, image=image)
            elif method == "embedding_only":
                metrics = run_embedding_only_benchmark(text=text, image=image)
            else:
                logger.warning("unknown_method", method=method)
                continue

            results.append(metrics)

        except Exception as e:
            logger.error("benchmark_failed", method=method, error=str(e))

    return results


def compute_comparisons(metrics: list[EfficiencyMetrics]) -> dict[str, Any]:
    """Compute relative performance comparisons.

    Args:
        metrics: List of metrics from different methods.

    Returns:
        Dictionary with comparison statistics.
    """
    scl = next((m for m in metrics if m.method == "scl"), None)
    if scl is None:
        return {}

    comparisons = {"scl": asdict(scl)}

    for m in metrics:
        if m.method == "scl":
            continue

        comparisons[m.method] = {
            **asdict(m),
            "latency_ratio": m.latency_ms / scl.latency_ms if scl.latency_ms > 0 else 0,
            "memory_ratio": m.memory_mb / scl.memory_mb if scl.memory_mb > 0 else 0,
            "storage_ratio": m.storage_kb / scl.storage_kb if scl.storage_kb > 0 else 0,
        }

    # Compute SCL improvements
    baselines = [m for m in metrics if m.method != "scl"]
    if baselines:
        avg_baseline_latency = sum(m.latency_ms for m in baselines) / len(baselines)
        avg_baseline_storage = sum(m.storage_kb for m in baselines) / len(baselines)

        comparisons["scl_improvement"] = {
            "latency_reduction_pct": (1 - scl.latency_ms / avg_baseline_latency) * 100
            if avg_baseline_latency > 0
            else 0,
            "storage_reduction_pct": (1 - scl.storage_kb / avg_baseline_storage) * 100
            if avg_baseline_storage > 0
            else 0,
        }

    return comparisons


# Better test sentence with named entities AND common nouns
DEFAULT_TEST_SENTENCE = (
    "John Smith works at Google in New York City. "
    "He met Sarah Johnson at Central Park yesterday. "
    "A dog was playing with a ball near the fountain."
)


def main() -> None:
    """CLI entry point for efficiency benchmarks."""
    parser = argparse.ArgumentParser(description="SCL Efficiency Benchmarks")
    parser.add_argument("--text", type=str, default=DEFAULT_TEST_SENTENCE)
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["scl"],
        choices=["scl", "clip", "embedding_only"],
    )
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="en_core_web_sm", help="spaCy model for text extraction")
    args = parser.parse_args()

    # Set seed
    import random
    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Run benchmarks
    metrics = run_all_benchmarks(
        text=args.text,
        image=args.image,
        methods=args.methods,
        text_model=args.model,
    )

    # Compute comparisons
    comparisons = compute_comparisons(metrics)

    # Output
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "inputs": {"text": args.text, "image": args.image},
        "metrics": [asdict(m) for m in metrics],
        "comparisons": comparisons,
    }

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("results_saved", path=args.output)
    else:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
