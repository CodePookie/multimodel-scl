"""Pydantic models for the unified semantic core schema.

This module defines the modality-agnostic representation used throughout SCL.
All extractors output data conforming to these schemas.
"""

from datetime import datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class Entity(BaseModel):
    """A semantic entity extracted from any modality.

    Entities represent objects, named entities, or concepts with associated
    metadata and confidence scores.

    Attributes:
        id: Unique identifier for the entity.
        label: Human-readable label (e.g., "dog", "John", "meeting").
        type: Entity type (e.g., "object", "PERSON", "EVENT").
        source_modality: The modality this entity was extracted from.
        confidence: Extraction confidence in [0, 1].
        attributes: Additional modality-specific attributes.
        bounding_box: [x, y, width, height] for image entities.
    """

    model_config = ConfigDict(frozen=False)

    id: str = Field(default_factory=lambda: f"e_{uuid4().hex[:8]}")
    label: str
    type: str
    source_modality: str
    confidence: float = Field(ge=0.0, le=1.0)
    attributes: dict[str, Any] | None = None
    bounding_box: list[float] | None = None


class Relation(BaseModel):
    """A typed relation between two entities.

    Relations can be semantic (e.g., "works_at"), spatial (e.g., "left_of"),
    or temporal (e.g., "before").

    Attributes:
        source: ID of the source entity.
        target: ID of the target entity.
        type: Relation category (semantic, spatial, temporal).
        label: Specific relation label (e.g., "next_to", "owns").
        confidence: Relation confidence in [0, 1].
    """

    source: str
    target: str
    type: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class TemporalContext(BaseModel):
    """Temporal context for the semantic core.

    Attributes:
        event_time: When the event occurred (if applicable).
        duration: Duration of the event in seconds.
    """

    event_time: datetime | None = None
    duration: float | None = None


class Meta(BaseModel):
    """Metadata about the semantic core processing.

    Attributes:
        modalities_present: List of modalities in this semantic core.
        expansion_triggered: Whether progressive expansion was triggered.
        processing_latency_ms: Total processing time in milliseconds.
        expansion_cost_ms: Additional time spent on expansion (if any).
        token_count: Estimated token count for LLM consumption.
    """

    modalities_present: list[str] = Field(default_factory=list)
    expansion_triggered: bool = False
    processing_latency_ms: float = 0.0
    expansion_cost_ms: float = 0.0
    token_count: int = 0


class SemanticCore(BaseModel):
    """The unified, modality-agnostic semantic representation.

    This is the central data structure of SCL. All extractors produce
    entities and relations that are merged into a single SemanticCore.

    Example:
        >>> core = SemanticCore(
        ...     entities=[Entity(label="dog", type="object", ...)],
        ...     relations=[Relation(source="e1", target="e2", ...)],
        ... )
        >>> core.to_json()

    Attributes:
        id: Unique identifier for this semantic core.
        timestamp: When this semantic core was created.
        entities: All extracted entities across modalities.
        relations: All relations between entities.
        temporal_context: Temporal information if applicable.
        meta: Processing metadata.
    """

    id: str = Field(default_factory=lambda: uuid4().hex)
    timestamp: datetime = Field(default_factory=datetime.now)
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    temporal_context: TemporalContext = Field(default_factory=TemporalContext)
    meta: Meta = Field(default_factory=Meta)

    def get_entity(self, entity_id: str) -> Entity | None:
        """Retrieve an entity by ID.

        Args:
            entity_id: The entity ID to look up.

        Returns:
            The Entity if found, else None.
        """
        for entity in self.entities:
            if entity.id == entity_id:
                return entity
        return None

    def get_entities_by_modality(self, modality: str) -> list[Entity]:
        """Get all entities from a specific modality.

        Args:
            modality: The modality to filter by (text, image, audio).

        Returns:
            List of entities from that modality.
        """
        return [e for e in self.entities if e.source_modality == modality]

    def get_relations_for_entity(self, entity_id: str) -> list[Relation]:
        """Get all relations involving an entity.

        Args:
            entity_id: The entity ID to find relations for.

        Returns:
            List of relations where entity is source or target.
        """
        return [
            r for r in self.relations
            if r.source == entity_id or r.target == entity_id
        ]

    def average_confidence(self) -> float:
        """Compute average confidence across all entities and relations.

        Returns:
            Mean confidence score, or 0.0 if empty.
        """
        all_confidences = [e.confidence for e in self.entities]
        all_confidences += [r.confidence for r in self.relations]

        if not all_confidences:
            return 0.0
        return sum(all_confidences) / len(all_confidences)

    def to_json(self) -> str:
        """Serialize to JSON string.

        Returns:
            JSON representation of the semantic core.
        """
        return self.model_dump_json(indent=2)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary.

        Returns:
            Dictionary representation.
        """
        return self.model_dump()
