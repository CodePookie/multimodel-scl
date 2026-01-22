"""Confidence scoring for semantic cores.

Computes overall confidence based on:
- Intra-modal confidence (per-entity scores)
- Cross-modal agreement (entities appearing in multiple modalities)
- Contradiction detection
- Completeness checks
"""

import structlog

from src.core.schema import SemanticCore

logger = structlog.get_logger(__name__)


class ConfidenceScorer:
    """Compute confidence scores for a SemanticCore.

    Aggregates multiple confidence signals into a single score that
    determines whether progressive expansion should be triggered.

    Example:
        >>> scorer = ConfidenceScorer()
        >>> score = scorer.compute(semantic_core)
        >>> if score < 0.7:
        ...     trigger_expansion()
    """

    def __init__(
        self,
        intra_modal_weight: float = 0.4,
        cross_modal_weight: float = 0.3,
        completeness_weight: float = 0.2,
        contradiction_weight: float = 0.1,
    ) -> None:
        """Initialize the confidence scorer.

        Args:
            intra_modal_weight: Weight for per-entity confidence scores.
            cross_modal_weight: Weight for cross-modal agreement.
            completeness_weight: Weight for semantic completeness.
            contradiction_weight: Weight (penalty) for contradictions.
        """
        self.intra_modal_weight = intra_modal_weight
        self.cross_modal_weight = cross_modal_weight
        self.completeness_weight = completeness_weight
        self.contradiction_weight = contradiction_weight

        # Validate weights sum to 1.0
        total = (
            intra_modal_weight
            + cross_modal_weight
            + completeness_weight
            + contradiction_weight
        )
        if abs(total - 1.0) > 0.001:
            logger.warning("confidence_weights_not_normalized", total=total)

    def compute(self, core: SemanticCore) -> float:
        """Compute overall confidence score for a semantic core.

        Args:
            core: The semantic core to evaluate.

        Returns:
            Confidence score in [0, 1].
        """
        if not core.entities:
            logger.debug("empty_core_zero_confidence")
            return 0.0

        intra_score = self._compute_intra_modal_confidence(core)
        cross_score = self._compute_cross_modal_agreement(core)
        completeness_score = self._compute_completeness(core)
        contradiction_penalty = self._detect_contradictions(core)

        # Weighted combination
        confidence = (
            self.intra_modal_weight * intra_score
            + self.cross_modal_weight * cross_score
            + self.completeness_weight * completeness_score
            - self.contradiction_weight * contradiction_penalty
        )

        # Clamp to [0, 1]
        confidence = max(0.0, min(1.0, confidence))

        logger.info(
            "confidence_computed",
            intra=round(intra_score, 3),
            cross=round(cross_score, 3),
            completeness=round(completeness_score, 3),
            contradictions=round(contradiction_penalty, 3),
            final=round(confidence, 3),
        )

        return confidence

    def _compute_intra_modal_confidence(self, core: SemanticCore) -> float:
        """Compute average confidence across all entities.

        Args:
            core: The semantic core.

        Returns:
            Average entity confidence in [0, 1].
        """
        if not core.entities:
            return 0.0

        total = sum(e.confidence for e in core.entities)
        return total / len(core.entities)

    def _compute_cross_modal_agreement(self, core: SemanticCore) -> float:
        """Measure agreement between entities from different modalities.

        Higher score when the same concepts appear across modalities.

        Args:
            core: The semantic core.

        Returns:
            Cross-modal agreement score in [0, 1].
        """
        modalities = set(e.source_modality for e in core.entities)

        if len(modalities) < 2:
            # Single modality, assume full agreement
            return 1.0

        # Group entities by normalized label
        label_modalities: dict[str, set[str]] = {}
        for entity in core.entities:
            label = entity.label.lower()
            if label not in label_modalities:
                label_modalities[label] = set()
            label_modalities[label].add(entity.source_modality)

        # Count labels appearing in multiple modalities
        cross_modal_count = sum(
            1 for mods in label_modalities.values() if len(mods) > 1
        )
        total_labels = len(label_modalities)

        if total_labels == 0:
            return 0.0

        return cross_modal_count / total_labels

    def _compute_completeness(self, core: SemanticCore) -> float:
        """Measure semantic completeness of the core.

        Considers:
        - Entity-relation ratio (isolated entities reduce score)
        - Presence of multiple modalities

        Args:
            core: The semantic core.

        Returns:
            Completeness score in [0, 1].
        """
        entity_count = len(core.entities)
        relation_count = len(core.relations)
        modality_count = len(set(e.source_modality for e in core.entities))

        if entity_count == 0:
            return 0.0

        # Entities should have some relations
        relation_ratio = min(relation_count / entity_count, 1.0)

        # Multi-modal is better
        modality_bonus = min(modality_count / 3, 1.0)  # Max at 3 modalities

        return 0.6 * relation_ratio + 0.4 * modality_bonus

    def _detect_contradictions(self, core: SemanticCore) -> float:
        """Detect contradictions in the semantic core.

        Checks for conflicting relations (e.g., "left_of" and "right_of"
        between the same entities).

        Args:
            core: The semantic core.

        Returns:
            Contradiction penalty in [0, 1].
        """
        # Define contradictory relation pairs
        contradictions = {
            ("left_of", "right_of"),
            ("above", "below"),
            ("before", "after"),
            ("contains", "inside"),
        }

        # Build relation lookup: (source, target) -> labels
        relation_map: dict[tuple[str, str], set[str]] = {}
        for rel in core.relations:
            key = (rel.source, rel.target)
            if key not in relation_map:
                relation_map[key] = set()
            relation_map[key].add(rel.label.lower())

            # Also check reverse
            reverse_key = (rel.target, rel.source)
            if reverse_key not in relation_map:
                relation_map[reverse_key] = set()
            relation_map[reverse_key].add(rel.label.lower())

        # Count contradictions
        contradiction_count = 0
        for labels in relation_map.values():
            for r1, r2 in contradictions:
                if r1 in labels and r2 in labels:
                    contradiction_count += 1

        if not core.relations:
            return 0.0

        return min(contradiction_count / len(core.relations), 1.0)


def compute_confidence(core: SemanticCore) -> float:
    """Convenience function to compute confidence with default settings.

    Args:
        core: The semantic core to evaluate.

    Returns:
        Confidence score in [0, 1].
    """
    scorer = ConfidenceScorer()
    return scorer.compute(core)
