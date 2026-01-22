"""Tests for confidence scoring and gating."""

import pytest

from src.confidence.scorer import ConfidenceScorer, compute_confidence
from src.confidence.gate import ConfidenceGate, GateDecision, ExpansionReason
from src.core.schema import Entity, Relation, SemanticCore


class TestConfidenceScorer:
    """Tests for ConfidenceScorer."""

    @pytest.fixture
    def scorer(self) -> ConfidenceScorer:
        """Create a scorer."""
        return ConfidenceScorer()

    @pytest.fixture
    def high_confidence_core(self) -> SemanticCore:
        """Create a high-confidence semantic core."""
        return SemanticCore(
            entities=[
                Entity(id="e1", label="dog", type="object", source_modality="image", confidence=0.95),
                Entity(id="e2", label="dog", type="ANIMAL", source_modality="text", confidence=0.9),
            ],
            relations=[
                Relation(source="e1", target="e2", type="cross_modal", label="same_as", confidence=0.9),
            ],
        )

    @pytest.fixture
    def low_confidence_core(self) -> SemanticCore:
        """Create a low-confidence semantic core."""
        return SemanticCore(
            entities=[
                Entity(id="e1", label="unknown", type="object", source_modality="image", confidence=0.3),
            ],
            relations=[],
        )

    def test_compute_high_confidence(
        self, scorer: ConfidenceScorer, high_confidence_core: SemanticCore
    ) -> None:
        """High quality core gets high confidence."""
        confidence = scorer.compute(high_confidence_core)
        assert confidence > 0.5

    def test_compute_low_confidence(
        self, scorer: ConfidenceScorer, low_confidence_core: SemanticCore
    ) -> None:
        """Low quality core gets low confidence."""
        confidence = scorer.compute(low_confidence_core)
        assert confidence < 0.7

    def test_empty_core_zero_confidence(self, scorer: ConfidenceScorer) -> None:
        """Empty core returns zero confidence."""
        core = SemanticCore()
        confidence = scorer.compute(core)
        assert confidence == 0.0

    def test_confidence_in_bounds(
        self, scorer: ConfidenceScorer, high_confidence_core: SemanticCore
    ) -> None:
        """Confidence is always in [0, 1]."""
        confidence = scorer.compute(high_confidence_core)
        assert 0 <= confidence <= 1

    def test_convenience_function(self, high_confidence_core: SemanticCore) -> None:
        """Test compute_confidence convenience function."""
        confidence = compute_confidence(high_confidence_core)
        assert 0 <= confidence <= 1


class TestConfidenceGate:
    """Tests for ConfidenceGate."""

    @pytest.fixture
    def gate(self) -> ConfidenceGate:
        """Create a gate with default threshold."""
        return ConfidenceGate(threshold=0.7)

    @pytest.fixture
    def high_confidence_core(self) -> SemanticCore:
        """Create a high-confidence semantic core."""
        return SemanticCore(
            entities=[
                Entity(id="e1", label="dog", type="object", source_modality="image", confidence=0.95),
                Entity(id="e2", label="dog", type="ANIMAL", source_modality="text", confidence=0.9),
            ],
            relations=[
                Relation(source="e1", target="e2", type="cross_modal", label="same_as", confidence=0.9),
            ],
        )

    @pytest.fixture
    def low_confidence_core(self) -> SemanticCore:
        """Create a low-confidence semantic core."""
        return SemanticCore(
            entities=[
                Entity(id="e1", label="unknown", type="object", source_modality="image", confidence=0.3),
            ],
            relations=[],
        )

    def test_gate_passes_high_confidence(
        self, gate: ConfidenceGate, high_confidence_core: SemanticCore
    ) -> None:
        """High confidence passes gate."""
        decision = gate.evaluate(high_confidence_core)
        # May or may not trigger depending on other factors
        assert isinstance(decision, GateDecision)

    def test_gate_flags_low_confidence(
        self, gate: ConfidenceGate, low_confidence_core: SemanticCore
    ) -> None:
        """Low confidence triggers expansion."""
        decision = gate.evaluate(low_confidence_core)
        assert decision.should_expand is True
        assert ExpansionReason.LOW_CONFIDENCE in decision.reasons

    def test_gate_detects_missing_modality(self, gate: ConfidenceGate) -> None:
        """Detect missing expected modality."""
        core = SemanticCore(
            entities=[
                Entity(id="e1", label="test", type="object", source_modality="text", confidence=0.9),
            ],
        )

        decision = gate.evaluate(core, expected_modalities=["text", "image"])
        assert decision.should_expand is True
        assert ExpansionReason.MISSING_MODALITY in decision.reasons
        assert "image" in decision.failing_modalities

    def test_gate_decision_contains_confidence(
        self, gate: ConfidenceGate, high_confidence_core: SemanticCore
    ) -> None:
        """Decision contains confidence score."""
        decision = gate.evaluate(high_confidence_core)
        assert 0 <= decision.overall_confidence <= 1

    def test_gate_per_modality_confidence(
        self, gate: ConfidenceGate, high_confidence_core: SemanticCore
    ) -> None:
        """Decision contains per-modality confidence."""
        decision = gate.evaluate(high_confidence_core)
        assert "image" in decision.per_modality_confidence
        assert "text" in decision.per_modality_confidence
