"""Progressive expansion for failing modalities.

Selectively revisits raw modalities at higher resolution when confidence
is low or conflicts are detected.
"""

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any

import structlog

from src.confidence.gate import ConfidenceGate, GateDecision, ExpansionReason
from src.core.schema import Entity, Relation, SemanticCore
from src.core.merger import SemanticMerger
from src.extractors.base import BaseExtractor

logger = structlog.get_logger(__name__)


@dataclass
class ExpansionResult:
    """Result of a progressive expansion operation.

    Attributes:
        core: The updated SemanticCore after expansion.
        expanded_modalities: Which modalities were re-processed.
        expansion_latency_ms: Time spent on expansion.
        expansion_memory_bytes: Memory used during expansion.
        iterations: Number of expansion iterations performed.
        final_confidence: Confidence after expansion.
    """

    core: SemanticCore
    expanded_modalities: list[str] = field(default_factory=list)
    expansion_latency_ms: float = 0.0
    expansion_memory_bytes: int = 0
    iterations: int = 0
    final_confidence: float = 0.0


class ProgressiveExpander:
    """Progressively expand failing modalities to improve confidence.

    Key principles:
    - Expand only failing modalities (not all)
    - Expand at increasing resolution levels
    - Track expansion cost (latency, memory)
    - Stop when confidence threshold is met

    Example:
        >>> expander = ProgressiveExpander(extractors, threshold=0.8)
        >>> result = expander.expand(core, raw_data, gate_decision)
    """

    def __init__(
        self,
        extractors: dict[str, BaseExtractor],
        threshold: float = 0.7,
        max_iterations: int = 3,
    ) -> None:
        """Initialize the progressive expander.

        Args:
            extractors: Mapping of modality name to extractor instance.
            threshold: Confidence threshold to achieve.
            max_iterations: Maximum expansion iterations per modality.
        """
        self.extractors = extractors
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.gate = ConfidenceGate(threshold=threshold)
        self.merger = SemanticMerger()

    def expand(
        self,
        core: SemanticCore,
        raw_data: dict[str, Any],
        decision: GateDecision,
    ) -> ExpansionResult:
        """Perform progressive expansion on failing modalities.

        Args:
            core: Current semantic core.
            raw_data: Raw modality data keyed by modality name.
            decision: Gate decision indicating what needs expansion.

        Returns:
            ExpansionResult with updated core and metrics.
        """
        if not decision.should_expand:
            return ExpansionResult(
                core=core,
                final_confidence=decision.overall_confidence,
            )

        start_time = time.perf_counter()
        tracemalloc.start()

        expanded_modalities: list[str] = []
        current_core = core
        iteration = 0

        for modality in decision.failing_modalities:
            if modality not in self.extractors:
                logger.warning("no_extractor_for_modality", modality=modality)
                continue

            if modality not in raw_data:
                logger.warning("no_raw_data_for_modality", modality=modality)
                continue

            for level in range(self.max_iterations):
                iteration += 1

                # Re-extract with higher resolution
                new_entities, new_relations = self._expand_modality(
                    modality, raw_data[modality], level
                )

                # Merge new extractions into core
                current_core = self._merge_expansion(
                    current_core, new_entities, new_relations, modality
                )

                # Check if we've reached threshold
                new_decision = self.gate.evaluate(current_core)

                if new_decision.overall_confidence >= self.threshold:
                    logger.info(
                        "expansion_threshold_reached",
                        modality=modality,
                        level=level,
                        confidence=new_decision.overall_confidence,
                    )
                    break

            expanded_modalities.append(modality)

        # Compute metrics
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        final_decision = self.gate.evaluate(current_core)

        # Update core metadata
        current_core.meta.expansion_triggered = True
        current_core.meta.expansion_cost_ms = elapsed_ms

        result = ExpansionResult(
            core=current_core,
            expanded_modalities=expanded_modalities,
            expansion_latency_ms=elapsed_ms,
            expansion_memory_bytes=peak,
            iterations=iteration,
            final_confidence=final_decision.overall_confidence,
        )

        logger.info(
            "expansion_complete",
            modalities=expanded_modalities,
            iterations=iteration,
            latency_ms=round(elapsed_ms, 2),
            memory_mb=round(peak / 1024 / 1024, 2),
            final_confidence=round(result.final_confidence, 3),
        )

        return result

    def _expand_modality(
        self, modality: str, data: Any, level: int
    ) -> tuple[list[Entity], list[Relation]]:
        """Re-extract from a modality at higher resolution.

        Args:
            modality: The modality to expand.
            data: Raw modality data.
            level: Resolution level (0=base, higher=more detail).

        Returns:
            Tuple of (entities, relations) from expanded extraction.
        """
        extractor = self.extractors[modality]

        # For now, re-run extraction (future: use level for resolution scaling)
        logger.debug(
            "expanding_modality",
            modality=modality,
            level=level,
        )

        entities, relations = extractor.extract(data)

        return entities, relations

    def _merge_expansion(
        self,
        core: SemanticCore,
        new_entities: list[Entity],
        new_relations: list[Relation],
        modality: str,
    ) -> SemanticCore:
        """Merge expanded entities into existing core.

        Args:
            core: Existing semantic core.
            new_entities: Newly extracted entities.
            new_relations: Newly extracted relations.
            modality: The modality being expanded.

        Returns:
            Updated SemanticCore.
        """
        # Remove old entities from this modality (they'll be replaced)
        filtered_entities = [
            e for e in core.entities if e.source_modality != modality
        ]
        filtered_relations = [
            r for r in core.relations
            if not any(
                (e.id == r.source or e.id == r.target)
                and e.source_modality == modality
                for e in core.entities
            )
        ]

        # Add new entities and relations
        updated_entities = filtered_entities + new_entities
        updated_relations = filtered_relations + new_relations

        return SemanticCore(
            id=core.id,
            timestamp=core.timestamp,
            entities=updated_entities,
            relations=updated_relations,
            temporal_context=core.temporal_context,
            meta=core.meta,
        )


def expand_if_needed(
    core: SemanticCore,
    raw_data: dict[str, Any],
    extractors: dict[str, BaseExtractor],
    threshold: float = 0.7,
) -> ExpansionResult:
    """Convenience function: evaluate and expand if needed.

    Args:
        core: Current semantic core.
        raw_data: Raw modality data.
        extractors: Available extractors.
        threshold: Confidence threshold.

    Returns:
        ExpansionResult (may be unchanged if no expansion needed).
    """
    gate = ConfidenceGate(threshold=threshold)
    decision = gate.evaluate(core)

    if not decision.should_expand:
        return ExpansionResult(
            core=core,
            final_confidence=decision.overall_confidence,
        )

    expander = ProgressiveExpander(extractors, threshold=threshold)
    return expander.expand(core, raw_data, decision)
