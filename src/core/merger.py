"""Cross-modal semantic merger.

Merges entities and relations from multiple modalities into a unified
SemanticCore, handling deduplication and conflict resolution.
"""

import structlog

from src.core.schema import Entity, Relation, SemanticCore, Meta

logger = structlog.get_logger(__name__)


class SemanticMerger:
    """Merge semantic elements from multiple modalities.

    Handles:
    - Entity deduplication across modalities
    - Relation consolidation
    - Conflict detection and resolution
    - Confidence aggregation

    Example:
        >>> merger = SemanticMerger()
        >>> text_entities, text_relations = text_extractor.extract(text)
        >>> image_entities, image_relations = image_extractor.extract(image)
        >>> core = merger.merge(
        ...     [(text_entities, text_relations), (image_entities, image_relations)]
        ... )
    """

    def __init__(
        self,
        dedup_threshold: float = 0.8,
        conflict_strategy: str = "higher_confidence",
    ) -> None:
        """Initialize the merger.

        Args:
            dedup_threshold: Similarity threshold for entity deduplication.
            conflict_strategy: How to resolve conflicts:
                - "higher_confidence": Keep entity with higher confidence.
                - "merge": Combine attributes from both.
                - "keep_all": Keep both entities.
        """
        self.dedup_threshold = dedup_threshold
        self.conflict_strategy = conflict_strategy

    def merge(
        self,
        extractions: list[tuple[list[Entity], list[Relation]]],
        modalities: list[str] | None = None,
    ) -> SemanticCore:
        """Merge multiple extraction results into a SemanticCore.

        Args:
            extractions: List of (entities, relations) tuples from each modality.
            modalities: Optional list of modality names for metadata.

        Returns:
            Unified SemanticCore containing merged data.
        """
        all_entities: list[Entity] = []
        all_relations: list[Relation] = []
        id_mapping: dict[str, str] = {}  # old_id -> new_id after dedup

        for entities, relations in extractions:
            for entity in entities:
                dedup_result = self._find_duplicate(entity, all_entities)

                if dedup_result is not None:
                    existing_entity, similarity = dedup_result
                    merged_id = self._resolve_duplicate(
                        entity, existing_entity, all_entities
                    )
                    id_mapping[entity.id] = merged_id
                else:
                    all_entities.append(entity)
                    id_mapping[entity.id] = entity.id

            # Remap relation IDs and add
            for relation in relations:
                remapped_relation = Relation(
                    source=id_mapping.get(relation.source, relation.source),
                    target=id_mapping.get(relation.target, relation.target),
                    type=relation.type,
                    label=relation.label,
                    confidence=relation.confidence,
                )
                all_relations.append(remapped_relation)

        # Deduplicate relations
        unique_relations = self._deduplicate_relations(all_relations)

        # Build metadata
        detected_modalities = list(
            set(e.source_modality for e in all_entities)
        )

        meta = Meta(
            modalities_present=modalities or detected_modalities,
            expansion_triggered=False,
        )

        core = SemanticCore(
            entities=all_entities,
            relations=unique_relations,
            meta=meta,
        )

        logger.info(
            "semantic_merge_complete",
            entity_count=len(all_entities),
            relation_count=len(unique_relations),
            modalities=meta.modalities_present,
        )

        return core

    def _find_duplicate(
        self, entity: Entity, existing: list[Entity]
    ) -> tuple[Entity, float] | None:
        """Find a duplicate entity in the existing list.

        Args:
            entity: Entity to check.
            existing: List of existing entities.

        Returns:
            Tuple of (matching_entity, similarity) or None.
        """
        for existing_entity in existing:
            similarity = self._compute_similarity(entity, existing_entity)
            if similarity >= self.dedup_threshold:
                return existing_entity, similarity
        return None

    def _compute_similarity(self, e1: Entity, e2: Entity) -> float:
        """Compute semantic similarity between two entities.

        Uses label matching and type matching as heuristics.

        Args:
            e1: First entity.
            e2: Second entity.

        Returns:
            Similarity score in [0, 1].
        """
        score = 0.0

        # Exact label match
        if e1.label.lower() == e2.label.lower():
            score += 0.6

        # Type match
        if e1.type.lower() == e2.type.lower():
            score += 0.3

        # Cross-modal bonus (same concept in different modalities)
        if e1.source_modality != e2.source_modality:
            if e1.label.lower() == e2.label.lower():
                score += 0.1

        return min(score, 1.0)

    def _resolve_duplicate(
        self, new_entity: Entity, existing_entity: Entity, all_entities: list[Entity]
    ) -> str:
        """Resolve duplicate entities based on strategy.

        Args:
            new_entity: The new entity being added.
            existing_entity: The existing duplicate.
            all_entities: Full entity list (for modifications).

        Returns:
            The ID to use for this entity.
        """
        if self.conflict_strategy == "higher_confidence":
            if new_entity.confidence > existing_entity.confidence:
                # Replace existing with new
                idx = all_entities.index(existing_entity)
                all_entities[idx] = new_entity
                return new_entity.id
            return existing_entity.id

        elif self.conflict_strategy == "merge":
            # Merge attributes
            idx = all_entities.index(existing_entity)
            merged_attrs = {**(existing_entity.attributes or {})}
            if new_entity.attributes:
                merged_attrs.update(new_entity.attributes)

            merged = Entity(
                id=existing_entity.id,
                label=existing_entity.label,
                type=existing_entity.type,
                source_modality=f"{existing_entity.source_modality}+{new_entity.source_modality}",
                confidence=max(existing_entity.confidence, new_entity.confidence),
                attributes=merged_attrs,
                bounding_box=existing_entity.bounding_box or new_entity.bounding_box,
            )
            all_entities[idx] = merged
            return merged.id

        else:  # keep_all
            all_entities.append(new_entity)
            return new_entity.id

    def _deduplicate_relations(
        self, relations: list[Relation]
    ) -> list[Relation]:
        """Remove duplicate relations.

        Args:
            relations: List of relations.

        Returns:
            Deduplicated list.
        """
        seen: set[tuple[str, str, str]] = set()
        unique: list[Relation] = []

        for rel in relations:
            key = (rel.source, rel.target, rel.label)
            if key not in seen:
                seen.add(key)
                unique.append(rel)

        return unique
