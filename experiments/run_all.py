"""Run all experiments and ablations.

Master script for running the full experiment suite.
"""

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run."""

    name: str
    script: str
    args: list[str]


def get_experiment_suite(
    dataset: str = "synthetic",
    seed: int = 42,
    output_dir: str = "logs",
    model: str = "en_core_web_sm",
) -> list[ExperimentConfig]:
    """Get the full experiment suite configuration.

    Args:
        dataset: Dataset to use.
        seed: Random seed.
        output_dir: Directory for output files.
        model: spaCy model for text extraction.

    Returns:
        List of experiment configurations.
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_args = ["--seed", str(seed), "--dataset", dataset, "--model", model]

    experiments = [
        # Ablation studies
        ExperimentConfig(
            name="ablation_no_gate",
            script="experiments.ablation_no_gate",
            args=[*base_args, "--output", f"{output_dir}/ablation_no_gate_{timestamp}.json"],
        ),
        ExperimentConfig(
            name="ablation_no_expansion",
            script="experiments.ablation_no_expansion",
            args=[*base_args, "--output", f"{output_dir}/ablation_no_expansion_{timestamp}.json"],
        ),
        # Benchmarks
        ExperimentConfig(
            name="efficiency_benchmark",
            script="benchmarks.run_efficiency",
            args=["--seed", str(seed), "--model", model, "--output", f"{output_dir}/efficiency_{timestamp}.json"],
        ),
        ExperimentConfig(
            name="robustness_benchmark",
            script="benchmarks.run_robustness",
            args=["--seed", str(seed), "--model", model, "--sweep", "--output", f"{output_dir}/robustness_{timestamp}.json"],
        ),
        ExperimentConfig(
            name="interpretability_benchmark",
            script="benchmarks.run_interpretability",
            args=["--output", f"{output_dir}/interpretability_{timestamp}.json"],
        ),
    ]

    return experiments


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """Run a single experiment.

    Args:
        config: Experiment configuration.

    Returns:
        Result dictionary.
    """
    logger.info("running_experiment", name=config.name)

    start_time = time.perf_counter()

    try:
        result = subprocess.run(
            [sys.executable, "-m", config.script, *config.args],
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout
        )

        elapsed = time.perf_counter() - start_time

        return {
            "name": config.name,
            "success": result.returncode == 0,
            "elapsed_seconds": elapsed,
            "stdout": result.stdout[-1000:] if len(result.stdout) > 1000 else result.stdout,
            "stderr": result.stderr[-500:] if len(result.stderr) > 500 else result.stderr,
        }

    except subprocess.TimeoutExpired:
        return {
            "name": config.name,
            "success": False,
            "error": "Timeout",
        }
    except Exception as e:
        return {
            "name": config.name,
            "success": False,
            "error": str(e),
        }


def main() -> None:
    """CLI entry point for running all experiments."""
    parser = argparse.ArgumentParser(description="Run All SCL Experiments")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "coco"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="logs")
    parser.add_argument("--dry-run", action="store_true", help="Print experiments without running")
    parser.add_argument("--model", type=str, default="en_core_web_sm", help="spaCy model for text extraction")
    parser.add_argument(
        "--only",
        nargs="+",
        help="Run only specified experiments",
    )
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get experiment suite
    experiments = get_experiment_suite(
        dataset=args.dataset,
        seed=args.seed,
        output_dir=args.output_dir,
        model=args.model,
    )

    # Filter if --only specified
    if args.only:
        experiments = [e for e in experiments if e.name in args.only]

    if args.dry_run:
        print("Experiments to run:")
        for exp in experiments:
            print(f"  - {exp.name}: python -m {exp.script} {' '.join(exp.args)}")
        return

    # Run experiments
    results = []
    for exp in experiments:
        result = run_experiment(exp)
        results.append(result)

        if result["success"]:
            logger.info("experiment_complete", name=exp.name, elapsed=result.get("elapsed_seconds"))
        else:
            logger.error("experiment_failed", name=exp.name, error=result.get("error", result.get("stderr")))

    # Summary
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset": args.dataset,
        "seed": args.seed,
        "total_experiments": len(experiments),
        "successful": sum(1 for r in results if r["success"]),
        "failed": sum(1 for r in results if not r["success"]),
        "results": results,
    }

    summary_path = output_dir / f"run_all_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Experiment Summary ===")
    print(f"Total: {summary['total_experiments']}")
    print(f"Successful: {summary['successful']}")
    print(f"Failed: {summary['failed']}")
    print(f"Results saved to: {summary_path}")


if __name__ == "__main__":
    main()
