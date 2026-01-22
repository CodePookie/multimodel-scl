"""Confidence gate for triggering progressive expansion.

Decides when and which modalities need re-processing at higher resolution.
"""

from dataclasses import dataclass
from enum import Enum

import structlog

from src.confidence.scorer import ConfidenceScorer
from src.core.schema import SemanticCore

logger = structlog.get_logger(__name__)


class ExpansionReason(Enum):
    """Reasons for triggering expansion."""

    LOW_CONFIDENCE = "low_confidence"
    MISSING_MODALITY = "missing_modality"
    CONTRADICTION_DETECTED = "contradiction_detected"
    USER_REQUESTED = "user_requested"
    INCOMPLETE_RELATIONS = "incomplete_relations"


@dataclass
class GateDecision:
    """Result of the confidence gate evaluation.

    Attributes:
        should_expand: Whether expansion is recommended.
        failing_modalities: Modalities that need re-processing.
        reasons: Why expansion was triggered.
        overall_confidence: The computed confidence score.
        per_modality_confidence: Confidence breakdown by modality.
    """

    should_expand: bool
    failing_modalities: list[str]
    reasons: list[ExpansionReason]
    overall_confidence: float
    per_modality_confidence: dict[str, float]


class ConfidenceGate:
    """Gate that decides whether progressive expansion should be triggered.

    Evaluates a SemanticCore and determines:
    1. Whether confidence is below threshold
    2. Which modalities are underperforming
    3. What type of expansion is needed

    Example:
        >>> gate = ConfidenceGate(threshold=0.7)
        >>> decision = gate.evaluate(semantic_core)
        >>> if decision.should_expand:
        ...     for modality in decision.failing_modalities:
        ...         expand_modality(modality)
    """

    def __init__(
        self,
        threshold: float = 0.7,
        per_modality_threshold: float = 0.6,
        min_entities_per_modality: int = 1,
    ) -> None:
        """Initialize the confidence gate.

        Args:
            threshold: Overall confidence threshold. Below this triggers expansion.
            per_modality_threshold: Per-modality threshold for identifying weak modalities.
            min_entities_per_modality: Minimum entities expected per modality.
        """
        self.threshold = threshold
        self.per_modality_threshold = per_modality_threshold
        self.min_entities_per_modality = min_entities_per_modality
        self.scorer = ConfidenceScorer()

    def evaluate(
        self,
        core: SemanticCore,
        expected_modalities: list[str] | None = None,
    ) -> GateDecision:
        """Evaluate a semantic core and decide on expansion.

        Args:
            core: The semantic core to evaluate.
            expected_modalities: Modalities that should be present.

        Returns:
            GateDecision with expansion recommendation.
        """
        reasons: list[ExpansionReason] = []
        failing_modalities: list[str] = []

        # Compute overall confidence
        overall_confidence = self.scorer.compute(core)

        # Compute per-modality confidence
        per_modality = self._compute_per_modality_confidence(core)

        # Check overall threshold
        if overall_confidence < self.threshold:
            reasons.append(ExpansionReason.LOW_CONFIDENCE)

        # Check for missing modalities
        if expected_modalities:
            present = set(e.source_modality for e in core.entities)
            missing = set(expected_modalities) - present
            if missing:
                reasons.append(ExpansionReason.MISSING_MODALITY)
                failing_modalities.extend(missing)

        # Find weak modalities
        for modality, confidence in per_modality.items():
            if confidence < self.per_modality_threshold:
                if modality not in failing_modalities:
                    failing_modalities.append(modality)

        # Check for incomplete relations (many isolated entities)
        if self._has_incomplete_relations(core):
            reasons.append(ExpansionReason.INCOMPLETE_RELATIONS)

        # Check for contradictions
        if self._has_contradictions(core):
            reasons.append(ExpansionReason.CONTRADICTION_DETECTED)

        should_expand = len(reasons) > 0

        decision = GateDecision(
            should_expand=should_expand,
            failing_modalities=failing_modalities,
            reasons=reasons,
            overall_confidence=overall_confidence,
            per_modality_confidence=per_modality,
        )

        logger.info(
            "gate_evaluation",
            should_expand=should_expand,
            confidence=round(overall_confidence, 3),
            failing=failing_modalities,
            reasons=[r.value for r in reasons],
        )

        return decision

    def _compute_per_modality_confidence(
        self, core: SemanticCore
    ) -> dict[str, float]:
        """Compute confidence for each modality separately.

        Args:
            core: The semantic core.

        Returns:
            Dictionary mapping modality to confidence score.
        """
        modality_entities: dict[str, list[float]] = {}

        for entity in core.entities:
            mod = entity.source_modality
            if mod not in modality_entities:
                modality_entities[mod] = []
            modality_entities[mod].append(entity.confidence)

        return {
            mod: sum(confs) / len(confs)
            for mod, confs in modality_entities.items()
            if confs
        }

    def _has_incomplete_relations(self, core: SemanticCore) -> bool:
        """Check if there are too many isolated entities.

        Args:
            core: The semantic core.

        Returns:
            True if relations are incomplete.
        """
        if len(core.entities) <= 1:
            return False

        # Get entities involved in relations
        related_entities = set()
        for rel in core.relations:
            related_entities.add(rel.source)
            related_entities.add(rel.target)

        entity_ids = {e.id for e in core.entities}
        isolated = entity_ids - related_entities

        # More than half isolated is problematic
        return len(isolated) > len(core.entities) / 2

    def _has_contradictions(self, core: SemanticCore) -> bool:
        """Check for contradictory relations.

        Args:
            core: The semantic core.

        Returns:
            True if contradictions detected.
        """
        scorer = ConfidenceScorer()
        penalty = scorer._detect_contradictions(core)
        return penalty > 0.1
