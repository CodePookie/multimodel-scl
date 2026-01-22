"""Abstract base class for semantic extractors.

All modality-specific extractors inherit from BaseExtractor.
"""

from abc import ABC, abstractmethod
from typing import Any

from src.core.schema import Entity, Relation


class BaseExtractor(ABC):
    """Abstract base class for semantic extractors.

    Extractors process raw modality data and output structured semantic
    elements (entities, relations) with confidence scores.

    Attributes:
        modality: The modality this extractor handles (text, image, audio).
        model_name: Name of the underlying model used for extraction.
    """

    def __init__(self, modality: str, model_name: str) -> None:
        """Initialize the base extractor.

        Args:
            modality: The modality type (e.g., "text", "image", "audio").
            model_name: Identifier for the extraction model.
        """
        self.modality = modality
        self.model_name = model_name

    @abstractmethod
    def extract_entities(self, data: Any) -> list[Entity]:
        """Extract entities from raw modality data.

        Args:
            data: Raw input data (text string, image array, audio array).

        Returns:
            List of Entity objects with confidence scores.
        """
        ...

    @abstractmethod
    def extract_relations(
        self, data: Any, entities: list[Entity]
    ) -> list[Relation]:
        """Extract relations between entities.

        Args:
            data: Raw input data.
            entities: Previously extracted entities.

        Returns:
            List of Relation objects linking entities.
        """
        ...

    def extract(self, data: Any) -> tuple[list[Entity], list[Relation]]:
        """Full extraction pipeline: entities then relations.

        Args:
            data: Raw input data for the modality.

        Returns:
            Tuple of (entities, relations).
        """
        entities = self.extract_entities(data)
        relations = self.extract_relations(data, entities)
        return entities, relations

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(modality={self.modality!r}, model={self.model_name!r})"
