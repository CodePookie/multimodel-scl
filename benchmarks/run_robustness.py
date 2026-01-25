"""Robustness benchmarks: accuracy with missing modalities and corruption.

Tests how well SCL handles incomplete or noisy inputs compared to baselines.
"""

import argparse
import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class RobustnessMetrics:
    """Robustness metrics for a method.

    Attributes:
        method: Name of the method.
        missing_rate: Rate of simulated missing modalities.
        accuracy: Task accuracy (placeholder until dataset integration).
        confidence: Average confidence score.
        graceful_degradation: Whether the method handled missing data gracefully.
        error_count: Number of errors during processing.
    """

    method: str
    missing_rate: float
    accuracy: float
    confidence: float
    graceful_degradation: bool
    error_count: int


def simulate_missing_modality(
    data: dict[str, Any],
    missing_rate: float,
) -> dict[str, Any]:
    """Randomly remove modalities from input data.

    Args:
        data: Dictionary with text/image/audio keys.
        missing_rate: Probability of removing each modality.

    Returns:
        Data with some modalities removed.
    """
    result = {}
    for key, value in data.items():
        if random.random() > missing_rate:
            result[key] = value
    return result


def run_scl_robustness(
    samples: list[dict[str, Any]],
    missing_rate: float = 0.3,
    text_model: str = "en_core_web_trf",
) -> RobustnessMetrics:
    """Test SCL robustness with missing modalities.

    Args:
        samples: List of sample inputs.
        missing_rate: Rate of simulated missing data.
        text_model: spaCy model for text extraction.

    Returns:
        RobustnessMetrics for SCL.
    """
    from src.pipeline import SCLPipeline

    pipeline = SCLPipeline(text_model=text_model)
    confidences = []
    errors = 0
    graceful = True

    for sample in samples:
        # Simulate missing modality
        degraded = simulate_missing_modality(sample, missing_rate)

        try:
            result = pipeline.process(
                text=degraded.get("text"),
                image=degraded.get("image"),
                audio=degraded.get("audio"),
            )
            confidences.append(result.confidence)
        except Exception as e:
            logger.warning("scl_error", error=str(e))
            errors += 1
            graceful = False

    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    return RobustnessMetrics(
        method="scl",
        missing_rate=missing_rate,
        accuracy=avg_confidence,  # Placeholder: use confidence as proxy
        confidence=avg_confidence,
        graceful_degradation=graceful and errors == 0,
        error_count=errors,
    )


def run_baseline_robustness(
    samples: list[dict[str, Any]],
    missing_rate: float = 0.3,
    baseline_name: str = "embedding_only",
) -> RobustnessMetrics:
    """Test baseline robustness with missing modalities.

    Args:
        samples: List of sample inputs.
        missing_rate: Rate of simulated missing data.
        baseline_name: Which baseline to test.

    Returns:
        RobustnessMetrics for the baseline.
    """
    if baseline_name == "embedding_only":
        from baselines.embedding_only import EmbeddingOnlyBaseline

        baseline = EmbeddingOnlyBaseline()
    else:
        from baselines.clip_baseline import CLIPBaseline

        baseline = CLIPBaseline()

    errors = 0
    graceful = True
    successes = 0

    for sample in samples:
        degraded = simulate_missing_modality(sample, missing_rate)

        try:
            result = baseline.process(
                text=degraded.get("text"),
                image=degraded.get("image") if hasattr(baseline, "process") else None,
            )
            successes += 1
        except Exception as e:
            logger.warning("baseline_error", baseline=baseline_name, error=str(e))
            errors += 1
            graceful = False

    accuracy = successes / len(samples) if samples else 0.0

    return RobustnessMetrics(
        method=baseline_name,
        missing_rate=missing_rate,
        accuracy=accuracy,
        confidence=accuracy,  # Baselines don't have confidence
        graceful_degradation=graceful,
        error_count=errors,
    )


def generate_synthetic_samples(count: int = 10) -> list[dict[str, Any]]:
    """Generate synthetic test samples.

    Args:
        count: Number of samples to generate.

    Returns:
        List of sample dictionaries.
    """
    texts = [
        "A dog playing in the park with a red ball.",
        "Two people having coffee at a cafe.",
        "A cat sleeping on a sunny windowsill.",
        "Children playing soccer on a green field.",
        "A chef preparing food in a restaurant kitchen.",
        "Birds flying over a calm lake at sunset.",
        "A student reading a book in the library.",
        "Cars driving on a busy city street.",
        "A family having a picnic in the garden.",
        "Musicians performing on stage at a concert.",
    ]

    samples = []
    for i in range(count):
        samples.append({
            "text": texts[i % len(texts)],
            "image": None,  # Placeholder for actual images
            "audio": None,
        })

    return samples


def run_robustness_sweep(
    samples: list[dict[str, Any]],
    missing_rates: list[float] | None = None,
    methods: list[str] | None = None,
    text_model: str = "en_core_web_trf",
) -> list[RobustnessMetrics]:
    """Run robustness tests across multiple missing rates.

    Args:
        samples: Test samples.
        missing_rates: List of missing rates to test.
        methods: Methods to test.
        text_model: spaCy model for text extraction.

    Returns:
        List of RobustnessMetrics.
    """
    missing_rates = missing_rates or [0.0, 0.1, 0.3, 0.5, 0.7]
    methods = methods or ["scl", "embedding_only"]
    results = []

    for rate in missing_rates:
        for method in methods:
            logger.info("testing_robustness", method=method, missing_rate=rate)

            if method == "scl":
                metrics = run_scl_robustness(samples, rate, text_model=text_model)
            else:
                metrics = run_baseline_robustness(samples, rate, method)

            results.append(metrics)

    return results


def main() -> None:
    """CLI entry point for robustness benchmarks."""
    parser = argparse.ArgumentParser(description="SCL Robustness Benchmarks")
    parser.add_argument("--missing-rate", type=float, default=0.3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["scl"],
        choices=["scl", "embedding_only", "clip"],
    )
    parser.add_argument("--sweep", action="store_true", help="Run missing rate sweep")
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="en_core_web_sm", help="spaCy model for text extraction")
    args = parser.parse_args()

    # Set seed
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Generate samples
    samples = generate_synthetic_samples(args.samples)

    # Run benchmarks
    if args.sweep:
        results = run_robustness_sweep(samples, methods=args.methods, text_model=args.model)
    else:
        results = []
        for method in args.methods:
            if method == "scl":
                metrics = run_scl_robustness(samples, args.missing_rate, text_model=args.model)
            else:
                metrics = run_baseline_robustness(samples, args.missing_rate, method)
            results.append(metrics)

    # Output
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "sample_count": len(samples),
        "results": [asdict(r) for r in results],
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
