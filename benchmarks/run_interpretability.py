"""Interpretability benchmarks: human-readable traces and explanations.

Evaluates how well SCL's semantic representations can be understood
and explained compared to embedding-based approaches.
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
class InterpretabilityMetrics:
    """Interpretability metrics.

    Attributes:
        method: Name of the method.
        has_readable_output: Whether output is human-readable.
        entity_labels: List of extracted entity labels.
        relation_labels: List of extracted relation labels.
        explanation_length: Length of explanation in tokens.
        structure_score: Score for structural clarity (0-1).
    """

    method: str
    has_readable_output: bool
    entity_labels: list[str]
    relation_labels: list[str]
    explanation_length: int
    structure_score: float


def evaluate_scl_interpretability(
    text: str | None = None,
    image: str | Path | None = None,
) -> InterpretabilityMetrics:
    """Evaluate SCL output interpretability.

    Args:
        text: Text input.
        image: Image path.

    Returns:
        InterpretabilityMetrics for SCL.
    """
    from src.pipeline import SCLPipeline

    pipeline = SCLPipeline()
    result = pipeline.process(text=text, image=image)

    # Extract labels
    entity_labels = [e.label for e in result.core.entities]
    relation_labels = [f"{r.source}-{r.label}->{r.target}" for r in result.core.relations]

    # Structure score: presence of entities, relations, and metadata
    structure_score = 0.0
    if result.core.entities:
        structure_score += 0.4
    if result.core.relations:
        structure_score += 0.3
    if result.core.meta.modalities_present:
        structure_score += 0.2
    if all(e.confidence > 0 for e in result.core.entities):
        structure_score += 0.1

    return InterpretabilityMetrics(
        method="scl",
        has_readable_output=True,
        entity_labels=entity_labels,
        relation_labels=relation_labels,
        explanation_length=result.token_count,
        structure_score=structure_score,
    )


def evaluate_baseline_interpretability(
    text: str | None = None,
    image: str | Path | None = None,
) -> InterpretabilityMetrics:
    """Evaluate baseline interpretability (embeddings are not interpretable).

    Args:
        text: Text input.
        image: Image path.

    Returns:
        InterpretabilityMetrics for baselines.
    """
    from baselines.embedding_only import EmbeddingOnlyBaseline

    baseline = EmbeddingOnlyBaseline()
    result = baseline.process(text=text, image=image)

    # Embeddings are not human-readable
    return InterpretabilityMetrics(
        method="embedding_only",
        has_readable_output=False,
        entity_labels=[],  # No labels from embeddings
        relation_labels=[],
        explanation_length=result.total_dimensions,  # Dimensions, not tokens
        structure_score=0.0,  # No structure
    )


def generate_explanation(
    text: str | None = None,
    image: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a human-readable explanation from SCL output.

    Args:
        text: Text input.
        image: Image path.

    Returns:
        Dictionary with explanation components.
    """
    from src.pipeline import SCLPipeline

    pipeline = SCLPipeline()
    result = pipeline.process(text=text, image=image)

    # Build explanation
    explanation = {
        "summary": f"Found {len(result.core.entities)} entities and {len(result.core.relations)} relations.",
        "entities": [],
        "relations": [],
        "confidence": result.confidence,
    }

    for entity in result.core.entities:
        explanation["entities"].append({
            "what": entity.label,
            "type": entity.type,
            "from": entity.source_modality,
            "confidence": f"{entity.confidence:.0%}",
        })

    for relation in result.core.relations:
        source = result.core.get_entity(relation.source)
        target = result.core.get_entity(relation.target)
        if source and target:
            explanation["relations"].append({
                "description": f"{source.label} {relation.label} {target.label}",
                "confidence": f"{relation.confidence:.0%}",
            })

    return explanation


def main() -> None:
    """CLI entry point for interpretability benchmarks."""
    parser = argparse.ArgumentParser(description="SCL Interpretability Benchmarks")
    parser.add_argument("--text", type=str, default="A dog playing with a ball next to a cat.")
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--explain", action="store_true", help="Generate explanation")
    args = parser.parse_args()

    if args.explain:
        # Generate explanation only
        explanation = generate_explanation(text=args.text, image=args.image)
        print("\n=== Explanation ===")
        print(json.dumps(explanation, indent=2))
        return

    # Run interpretability benchmarks
    scl_metrics = evaluate_scl_interpretability(text=args.text, image=args.image)
    baseline_metrics = evaluate_baseline_interpretability(text=args.text, image=args.image)

    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": {"text": args.text, "image": args.image},
        "scl": asdict(scl_metrics),
        "baseline": asdict(baseline_metrics),
        "comparison": {
            "scl_is_readable": scl_metrics.has_readable_output,
            "baseline_is_readable": baseline_metrics.has_readable_output,
            "scl_structure_score": scl_metrics.structure_score,
            "scl_entities_found": len(scl_metrics.entity_labels),
            "scl_relations_found": len(scl_metrics.relation_labels),
        },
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
