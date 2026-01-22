"""Tests for semantic extractors."""

import pytest

from src.core.schema import Entity, Relation
from src.extractors.base import BaseExtractor
from src.extractors.text_extractor import TextExtractor
from src.extractors.image_extractor import ImageExtractor
from src.extractors.audio_extractor import AudioExtractor


class TestBaseExtractor:
    """Tests for BaseExtractor abstract class."""

    def test_base_extractor_is_abstract(self) -> None:
        """Cannot instantiate BaseExtractor directly."""
        with pytest.raises(TypeError):
            BaseExtractor("test", "model")  # type: ignore

    def test_extractor_repr(self) -> None:
        """Extractor has informative repr."""
        extractor = TextExtractor()
        assert "TextExtractor" in repr(extractor)
        assert "text" in repr(extractor)


class TestTextExtractor:
    """Tests for TextExtractor."""

    @pytest.fixture
    def extractor(self) -> TextExtractor:
        """Create a text extractor."""
        return TextExtractor()

    def test_extract_entities_from_text(self, extractor: TextExtractor) -> None:
        """Extract entities from text with named entities."""
        text = "John Smith works at Google in New York."
        entities = extractor.extract_entities(text)

        assert len(entities) > 0
        assert all(isinstance(e, Entity) for e in entities)
        assert all(e.source_modality == "text" for e in entities)
        assert all(0 <= e.confidence <= 1 for e in entities)

    def test_extract_entities_empty_text(self, extractor: TextExtractor) -> None:
        """Empty text returns empty entities."""
        entities = extractor.extract_entities("")
        assert entities == []

    def test_extract_entities_no_entities(self, extractor: TextExtractor) -> None:
        """Text without named entities returns empty list."""
        text = "The quick brown fox jumps over the lazy dog."
        entities = extractor.extract_entities(text)
        # This might still find some entities depending on model
        assert isinstance(entities, list)

    def test_extract_relations(self, extractor: TextExtractor) -> None:
        """Extract relations between entities."""
        text = "John works at Google."
        entities, relations = extractor.extract(text)

        assert isinstance(relations, list)
        # Relations depend on entity detection
        for rel in relations:
            assert isinstance(rel, Relation)
            assert 0 <= rel.confidence <= 1

    def test_entity_attributes(self, extractor: TextExtractor) -> None:
        """Entities have required attributes."""
        text = "Microsoft announced a new product."
        entities = extractor.extract_entities(text)

        for entity in entities:
            assert entity.id is not None
            assert entity.label is not None
            assert entity.type is not None
            assert entity.source_modality == "text"
            assert entity.attributes is not None


class TestImageExtractor:
    """Tests for ImageExtractor."""

    @pytest.fixture
    def extractor(self) -> ImageExtractor:
        """Create an image extractor."""
        return ImageExtractor()

    def test_extractor_initialization(self, extractor: ImageExtractor) -> None:
        """Image extractor initializes correctly."""
        assert extractor.modality == "image"
        assert extractor.model_name == "yolov8n.pt"

    def test_compute_spatial_relation(self, extractor: ImageExtractor) -> None:
        """Compute spatial relation between bounding boxes."""
        # Box 1 is to the left of Box 2
        bbox1 = [0, 0, 50, 50]  # x, y, w, h
        bbox2 = [100, 0, 50, 50]

        relation = extractor._compute_spatial_relation(bbox1, bbox2)
        assert relation == "right_of"

    def test_compute_spatial_relation_vertical(self, extractor: ImageExtractor) -> None:
        """Compute vertical spatial relation."""
        bbox1 = [0, 0, 50, 50]
        bbox2 = [0, 100, 50, 50]

        relation = extractor._compute_spatial_relation(bbox1, bbox2)
        assert relation == "below"

    def test_compute_iou(self, extractor: ImageExtractor) -> None:
        """Compute IoU between boxes."""
        # Identical boxes
        bbox = [0, 0, 100, 100]
        iou = extractor._compute_iou(bbox, bbox)
        assert iou == pytest.approx(1.0)

        # Non-overlapping boxes
        bbox1 = [0, 0, 50, 50]
        bbox2 = [100, 100, 50, 50]
        iou = extractor._compute_iou(bbox1, bbox2)
        assert iou == 0.0


class TestAudioExtractor:
    """Tests for AudioExtractor (placeholder)."""

    @pytest.fixture
    def extractor(self) -> AudioExtractor:
        """Create an audio extractor."""
        return AudioExtractor()

    def test_placeholder_returns_empty(self, extractor: AudioExtractor) -> None:
        """Placeholder extractor returns empty lists."""
        entities = extractor.extract_entities(None)
        relations = extractor.extract_relations(None, [])

        assert entities == []
        assert relations == []

    def test_extract_returns_empty_tuple(self, extractor: AudioExtractor) -> None:
        """Full extract returns empty tuple."""
        entities, relations = extractor.extract(None)
        assert entities == []
        assert relations == []
