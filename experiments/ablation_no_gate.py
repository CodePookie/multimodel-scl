"""Ablation: SCL without confidence gate.

Tests what happens when we skip confidence scoring and never trigger
progressive expansion. Answers: "Does the confidence gate help?"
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

from src.core.merger import SemanticMerger
from src.extractors.text_extractor import TextExtractor, preload_model
from src.extractors.image_extractor import ImageExtractor

logger = structlog.get_logger(__name__)


@dataclass
class AblationResult:
    """Result of ablation experiment.

    Attributes:
        variant: Name of the ablation variant.
        entity_count: Number of entities extracted.
        relation_count: Number of relations extracted.
        latency_ms: Processing time.
        confidence: Confidence score (if computed).
        notes: Additional notes.
    """

    variant: str
    entity_count: int
    relation_count: int
    latency_ms: float
    confidence: float
    notes: str


def run_no_gate_ablation(
    text: str | None = None,
    image: str | Path | None = None,
    text_model: str = "en_core_web_trf",
) -> AblationResult:
    """Run SCL without confidence gating.

    This ablation:
    - Extracts semantics as normal
    - Merges into semantic core
    - SKIPS confidence scoring
    - NEVER triggers expansion

    Args:
        text: Text input.
        image: Image path.
        text_model: spaCy model for text extraction.

    Returns:
        AblationResult.
    """
    import time
    import tracemalloc

    start_time = time.perf_counter()
    tracemalloc.start()

    # Initialize extractors
    text_extractor = TextExtractor(model_name=text_model)
    image_extractor = ImageExtractor()
    merger = SemanticMerger()

    extractions = []

    # Extract from available modalities
    if text is not None:
        entities, relations = text_extractor.extract(text)
        extractions.append((entities, relations))

    if image is not None:
        entities, relations = image_extractor.extract(image)
        extractions.append((entities, relations))

    # Merge (no gate check)
    core = merger.merge(extractions)

    # Skip confidence scoring entirely
    # No expansion ever happens

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    tracemalloc.stop()

    return AblationResult(
        variant="no_confidence_gate",
        entity_count=len(core.entities),
        relation_count=len(core.relations),
        latency_ms=elapsed_ms,
        confidence=0.0,  # Not computed
        notes="Confidence gate disabled. No expansion possible.",
    )


def run_with_gate(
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
        notes="Full pipeline with confidence gate.",
    )


# Better test sentence with named entities AND common nouns
DEFAULT_TEST_TEXT = (
    "John Smith works at Google in New York City. "
    "A dog was playing with a ball in Central Park."
)


def main() -> None:
    """CLI entry point for no-gate ablation."""
    parser = argparse.ArgumentParser(description="Ablation: No Confidence Gate")
    parser.add_argument("--text", type=str, default=DEFAULT_TEST_TEXT)
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument("--dataset", type=str, default="synthetic")
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="en_core_web_trf",
                        help="spaCy model: en_core_web_sm, en_core_web_md, en_core_web_lg, en_core_web_trf")
    args = parser.parse_args()

    # Set seed
    random.seed(args.seed)
    np.random.seed(args.seed)

    logger.info("running_no_gate_ablation", seed=args.seed, model=args.model)

    # CRITICAL: Preload model BEFORE timing to get fair comparison
    # This ensures both variants use cached model
    preload_model(args.model)

    # Run both variants (model is now cached)
    no_gate_result = run_no_gate_ablation(text=args.text, image=args.image, text_model=args.model)
    full_result = run_with_gate(text=args.text, image=args.image, text_model=args.model)

    output = {
        "experiment": "ablation_no_gate",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "dataset": args.dataset,
        "inputs": {"text": args.text, "image": args.image},
        "results": {
            "no_gate": asdict(no_gate_result),
            "full_scl": asdict(full_result),
        },
        "comparison": {
            "latency_diff_ms": no_gate_result.latency_ms - full_result.latency_ms,
            "confidence_available": full_result.confidence > 0,
        },
        "conclusion": (
            "Without confidence gate, we save ~{:.1f}ms but lose ability to "
            "detect low-confidence results and trigger expansion."
        ).format(full_result.latency_ms - no_gate_result.latency_ms),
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
