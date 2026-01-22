"""Tests for semantic core module."""

import pytest
from datetime import datetime

from src.core.schema import Entity, Relation, SemanticCore, Meta, TemporalContext
from src.core.merger import SemanticMerger
from src.core.graph import SemanticGraph


class TestEntity:
    """Tests for Entity model."""

    def test_entity_creation(self) -> None:
        """Create entity with required fields."""
        entity = Entity(
            label="dog",
            type="object",
            source_modality="image",
            confidence=0.95,
        )

        assert entity.label == "dog"
        assert entity.type == "object"
        assert entity.source_modality == "image"
        assert entity.confidence == 0.95
        assert entity.id is not None

    def test_entity_with_attributes(self) -> None:
        """Entity with optional attributes."""
        entity = Entity(
            label="person",
            type="PERSON",
            source_modality="text",
            confidence=0.9,
            attributes={"age": "adult", "role": "engineer"},
            bounding_box=[10, 20, 100, 150],
        )

        assert entity.attributes["age"] == "adult"
        assert entity.bounding_box == [10, 20, 100, 150]

    def test_entity_confidence_bounds(self) -> None:
        """Confidence must be in [0, 1]."""
        with pytest.raises(ValueError):
            Entity(
                label="test",
                type="test",
                source_modality="text",
                confidence=1.5,  # Invalid
            )


class TestRelation:
    """Tests for Relation model."""

    def test_relation_creation(self) -> None:
        """Create relation with required fields."""
        relation = Relation(
            source="e1",
            target="e2",
            type="spatial",
            label="next_to",
            confidence=0.85,
        )

        assert relation.source == "e1"
        assert relation.target == "e2"
        assert relation.label == "next_to"


class TestSemanticCore:
    """Tests for SemanticCore model."""

    @pytest.fixture
    def sample_core(self) -> SemanticCore:
        """Create a sample semantic core."""
        entities = [
            Entity(id="e1", label="dog", type="object", source_modality="image", confidence=0.9),
            Entity(id="e2", label="ball", type="object", source_modality="image", confidence=0.85),
            Entity(id="e3", label="park", type="GPE", source_modality="text", confidence=0.92),
        ]
        relations = [
            Relation(source="e1", target="e2", type="spatial", label="next_to", confidence=0.8),
        ]
        return SemanticCore(entities=entities, relations=relations)

    def test_semantic_core_creation(self, sample_core: SemanticCore) -> None:
        """Create semantic core."""
        assert len(sample_core.entities) == 3
        assert len(sample_core.relations) == 1
        assert sample_core.id is not None

    def test_get_entity(self, sample_core: SemanticCore) -> None:
        """Retrieve entity by ID."""
        entity = sample_core.get_entity("e1")
        assert entity is not None
        assert entity.label == "dog"

        # Non-existent entity
        assert sample_core.get_entity("e999") is None

    def test_get_entities_by_modality(self, sample_core: SemanticCore) -> None:
        """Filter entities by modality."""
        image_entities = sample_core.get_entities_by_modality("image")
        text_entities = sample_core.get_entities_by_modality("text")

        assert len(image_entities) == 2
        assert len(text_entities) == 1

    def test_get_relations_for_entity(self, sample_core: SemanticCore) -> None:
        """Get relations involving an entity."""
        relations = sample_core.get_relations_for_entity("e1")
        assert len(relations) == 1

        relations = sample_core.get_relations_for_entity("e3")
        assert len(relations) == 0

    def test_average_confidence(self, sample_core: SemanticCore) -> None:
        """Compute average confidence."""
        avg = sample_core.average_confidence()
        # (0.9 + 0.85 + 0.92 + 0.8) / 4 = 0.8675
        assert avg == pytest.approx(0.8675)

    def test_to_json(self, sample_core: SemanticCore) -> None:
        """Serialize to JSON."""
        json_str = sample_core.to_json()
        assert "dog" in json_str
        assert "next_to" in json_str

    def test_empty_core(self) -> None:
        """Empty core has zero confidence."""
        core = SemanticCore()
        assert core.average_confidence() == 0.0


class TestSemanticMerger:
    """Tests for SemanticMerger."""

    @pytest.fixture
    def merger(self) -> SemanticMerger:
        """Create a merger."""
        return SemanticMerger()

    def test_merge_single_modality(self, merger: SemanticMerger) -> None:
        """Merge single modality extraction."""
        entities = [
            Entity(id="e1", label="dog", type="object", source_modality="image", confidence=0.9),
        ]
        relations = []

        core = merger.merge([(entities, relations)])

        assert len(core.entities) == 1
        assert core.entities[0].label == "dog"

    def test_merge_multiple_modalities(self, merger: SemanticMerger) -> None:
        """Merge extractions from multiple modalities."""
        text_entities = [
            Entity(id="t1", label="dog", type="ANIMAL", source_modality="text", confidence=0.8),
        ]
        image_entities = [
            Entity(id="i1", label="dog", type="object", source_modality="image", confidence=0.9),
        ]

        core = merger.merge([
            (text_entities, []),
            (image_entities, []),
        ])

        # May deduplicate or keep both depending on strategy
        assert len(core.entities) >= 1

    def test_relation_id_remapping(self, merger: SemanticMerger) -> None:
        """Relations are remapped when entities are deduplicated."""
        entities = [
            Entity(id="e1", label="cat", type="object", source_modality="image", confidence=0.9),
            Entity(id="e2", label="mouse", type="object", source_modality="image", confidence=0.8),
        ]
        relations = [
            Relation(source="e1", target="e2", type="semantic", label="chases", confidence=0.7),
        ]

        core = merger.merge([(entities, relations)])

        assert len(core.relations) == 1
        assert core.relations[0].label == "chases"


class TestSemanticGraph:
    """Tests for SemanticGraph."""

    @pytest.fixture
    def sample_graph(self) -> SemanticGraph:
        """Create a sample graph from core."""
        core = SemanticCore(
            entities=[
                Entity(id="e1", label="A", type="node", source_modality="test", confidence=1.0),
                Entity(id="e2", label="B", type="node", source_modality="test", confidence=1.0),
                Entity(id="e3", label="C", type="node", source_modality="test", confidence=1.0),
            ],
            relations=[
                Relation(source="e1", target="e2", type="edge", label="connects", confidence=1.0),
                Relation(source="e2", target="e3", type="edge", label="connects", confidence=1.0),
            ],
        )
        return SemanticGraph.from_core(core)

    def test_graph_creation(self, sample_graph: SemanticGraph) -> None:
        """Create graph from semantic core."""
        assert sample_graph.graph.number_of_nodes() == 3
        assert sample_graph.graph.number_of_edges() == 2

    def test_get_neighbors(self, sample_graph: SemanticGraph) -> None:
        """Get neighbors of a node."""
        neighbors = sample_graph.get_neighbors("e2")
        assert "e1" in neighbors or "e3" in neighbors

    def test_find_path(self, sample_graph: SemanticGraph) -> None:
        """Find path between nodes."""
        path = sample_graph.find_path("e1", "e3")
        assert path is not None
        assert path[0] == "e1"
        assert path[-1] == "e3"

    def test_no_path(self, sample_graph: SemanticGraph) -> None:
        """No path between disconnected nodes."""
        # Add isolated node
        sample_graph.graph.add_node("e4", label="D")
        path = sample_graph.find_path("e1", "e4")
        assert path is None

    def test_to_and_from_core(self, sample_graph: SemanticGraph) -> None:
        """Convert graph back to core."""
        core = sample_graph.to_core()
        assert len(core.entities) == 3
        assert len(core.relations) == 2

    def test_get_connected_components(self, sample_graph: SemanticGraph) -> None:
        """Get connected components."""
        components = sample_graph.get_connected_components()
        assert len(components) == 1
        assert len(components[0]) == 3
