"""Ablation: SCL without progressive expansion.

Tests what happens when we score confidence but never expand.
Answers: "Does progressive expansion help?"
"""

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from src.confidence.gate import ConfidenceGate
from src.core.merger import SemanticMerger
from src.extractors.text_extractor import TextExtractor, preload_model
from src.extractors.image_extractor import ImageExtractor

logger = structlog.get_logger(__name__)


@dataclass
class AblationResult:
    """Result of ablation experiment."""

    variant: str
    entity_count: int
    relation_count: int
    latency_ms: float
    confidence: float
    expansion_would_trigger: bool
    notes: str


def run_no_expansion_ablation(
    text: str | None = None,
    image: str | Path | None = None,
    threshold: float = 0.7,
    text_model: str = "en_core_web_trf",
) -> AblationResult:
    """Run SCL without progressive expansion.

    This ablation:
    - Extracts semantics as normal
    - Merges into semantic core
    - Computes confidence
    - NEVER triggers expansion (even if confidence is low)

    Args:
        text: Text input.
        image: Image path.
        threshold: Confidence threshold.
        text_model: spaCy model for text extraction.

    Returns:
        AblationResult.
    """
    import time
    import tracemalloc

    start_time = time.perf_counter()
    tracemalloc.start()

    # Initialize components
    text_extractor = TextExtractor(model_name=text_model)
    image_extractor = ImageExtractor()
    merger = SemanticMerger()
    gate = ConfidenceGate(threshold=threshold)

    extractions = []

    if text is not None:
        entities, relations = text_extractor.extract(text)
        extractions.append((entities, relations))

    if image is not None:
        entities, relations = image_extractor.extract(image)
        extractions.append((entities, relations))

    # Merge
    core = merger.merge(extractions)

    # Check gate (but don't act on it)
    decision = gate.evaluate(core)

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    tracemalloc.stop()

    return AblationResult(
        variant="no_expansion",
        entity_count=len(core.entities),
        relation_count=len(core.relations),
        latency_ms=elapsed_ms,
        confidence=decision.overall_confidence,
        expansion_would_trigger=decision.should_expand,
        notes="Expansion disabled. Low confidence results returned as-is.",
    )


def run_with_expansion(
    text: str | None = None,
    image: str | Path | None = None,
    text_model: str = "en_core_web_trf",
) -> AblationResult:
    """Run full SCL pipeline for comparison.

    Args:
        text: Text input.
        image: Image path.
        text_model: spaCy model for text extraction.

    Returns:
        AblationResult.
    """
    from src.pipeline import SCLPipeline

    pipeline = SCLPipeline(text_model=text_model)
    result = pipeline.process(text=text, image=image)

    return AblationResult(
        variant="full_scl",
        entity_count=len(result.core.entities),
        relation_count=len(result.core.relations),
        latency_ms=result.latency_ms,
        confidence=result.confidence,
        expansion_would_trigger=result.expansion_triggered,
        notes="Full pipeline with expansion enabled.",
    )


# Better test sentence with named entities AND common nouns
DEFAULT_TEST_TEXT = (
    "John Smith works at Google in New York City. "
    "A dog was playing with a ball in Central Park."
)


def main() -> None:
    """CLI entry point for no-expansion ablation."""
    parser = argparse.ArgumentParser(description="Ablation: No Progressive Expansion")
    parser.add_argument("--text", type=str, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--dataset", type=str, default="synthetic")
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="en_core_web_trf",
                        help="spaCy model: en_core_web_sm, en_core_web_md, en_core_web_lg, en_core_web_trf")
    args = parser.parse_args()

    # Set seed
    random.seed(args.seed)
    np.random.seed(args.seed)

    logger.info("running_no_expansion_ablation", seed=args.seed, model=args.model)

    # CRITICAL: Preload model BEFORE timing to get fair comparison
    preload_model(args.model)

    # Run both variants (model is now cached)
    no_exp_result = run_no_expansion_ablation(
        text=args.text, image=args.image, threshold=args.threshold, text_model=args.model
    )
    full_result = run_with_expansion(text=args.text, image=args.image, text_model=args.model)

    output = {
        "experiment": "ablation_no_expansion",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "threshold": args.threshold,
        "dataset": args.dataset,
        "inputs": {"text": args.text, "image": args.image},
        "results": {
            "no_expansion": asdict(no_exp_result),
            "full_scl": asdict(full_result),
        },
        "comparison": {
            "latency_diff_ms": no_exp_result.latency_ms - full_result.latency_ms,
            "confidence_diff": full_result.confidence - no_exp_result.confidence,
            "expansion_would_help": no_exp_result.expansion_would_trigger,
        },
        "conclusion": (
            "Without expansion, confidence is {:.3f} vs {:.3f} with expansion. "
            "Expansion would have triggered: {}"
        ).format(
            no_exp_result.confidence,
            full_result.confidence,
            no_exp_result.expansion_would_trigger,
        ),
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
