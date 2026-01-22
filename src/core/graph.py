"""NetworkX graph abstraction for the semantic core.

Provides graph-based operations on the semantic representation.
"""

import networkx as nx
import structlog

from src.core.schema import SemanticCore, Entity, Relation

logger = structlog.get_logger(__name__)


class SemanticGraph:
    """Graph representation of a SemanticCore.

    Wraps NetworkX for graph-based reasoning, traversal, and analysis.

    Example:
        >>> graph = SemanticGraph.from_core(semantic_core)
        >>> neighbors = graph.get_neighbors("entity_id")
        >>> path = graph.find_path("e1", "e2")
    """

    def __init__(self, graph: nx.DiGraph | None = None) -> None:
        """Initialize the semantic graph.

        Args:
            graph: Optional pre-built NetworkX DiGraph.
        """
        self._graph = graph or nx.DiGraph()

    @classmethod
    def from_core(cls, core: SemanticCore) -> "SemanticGraph":
        """Build a SemanticGraph from a SemanticCore.

        Args:
            core: The semantic core to convert.

        Returns:
            A new SemanticGraph instance.
        """
        graph = nx.DiGraph()

        # Add entities as nodes
        for entity in core.entities:
            graph.add_node(
                entity.id,
                label=entity.label,
                type=entity.type,
                modality=entity.source_modality,
                confidence=entity.confidence,
                attributes=entity.attributes,
                bounding_box=entity.bounding_box,
            )

        # Add relations as edges
        for relation in core.relations:
            graph.add_edge(
                relation.source,
                relation.target,
                type=relation.type,
                label=relation.label,
                confidence=relation.confidence,
            )

        logger.debug(
            "graph_built",
            nodes=graph.number_of_nodes(),
            edges=graph.number_of_edges(),
        )

        return cls(graph)

    def to_core(self) -> SemanticCore:
        """Convert the graph back to a SemanticCore.

        Returns:
            SemanticCore representation of the graph.
        """
        entities = []
        relations = []

        for node_id, data in self._graph.nodes(data=True):
            entity = Entity(
                id=node_id,
                label=data.get("label", ""),
                type=data.get("type", ""),
                source_modality=data.get("modality", "unknown"),
                confidence=data.get("confidence", 0.0),
                attributes=data.get("attributes"),
                bounding_box=data.get("bounding_box"),
            )
            entities.append(entity)

        for source, target, data in self._graph.edges(data=True):
            relation = Relation(
                source=source,
                target=target,
                type=data.get("type", ""),
                label=data.get("label", ""),
                confidence=data.get("confidence", 0.0),
            )
            relations.append(relation)

        return SemanticCore(entities=entities, relations=relations)

    @property
    def graph(self) -> nx.DiGraph:
        """Access the underlying NetworkX graph."""
        return self._graph

    def get_neighbors(self, entity_id: str) -> list[str]:
        """Get all neighbor entity IDs.

        Args:
            entity_id: The entity to find neighbors for.

        Returns:
            List of neighboring entity IDs.
        """
        if entity_id not in self._graph:
            return []
        return list(self._graph.successors(entity_id)) + list(
            self._graph.predecessors(entity_id)
        )

    def find_path(self, source_id: str, target_id: str) -> list[str] | None:
        """Find shortest path between two entities.

        Args:
            source_id: Starting entity ID.
            target_id: Target entity ID.

        Returns:
            List of entity IDs forming the path, or None if no path exists.
        """
        try:
            return nx.shortest_path(self._graph, source_id, target_id)
        except nx.NetworkXNoPath:
            return None

    def get_subgraph(self, entity_ids: list[str]) -> "SemanticGraph":
        """Extract a subgraph containing only specified entities.

        Args:
            entity_ids: List of entity IDs to include.

        Returns:
            A new SemanticGraph with only the specified entities.
        """
        subgraph = self._graph.subgraph(entity_ids).copy()
        return SemanticGraph(subgraph)

    def get_entities_by_type(self, entity_type: str) -> list[str]:
        """Get all entity IDs of a specific type.

        Args:
            entity_type: The entity type to filter by.

        Returns:
            List of matching entity IDs.
        """
        return [
            node_id
            for node_id, data in self._graph.nodes(data=True)
            if data.get("type") == entity_type
        ]

    def get_connected_components(self) -> list[set[str]]:
        """Get all connected components in the graph.

        Returns:
            List of sets, each containing entity IDs in a component.
        """
        undirected = self._graph.to_undirected()
        return [set(c) for c in nx.connected_components(undirected)]

    def compute_centrality(self) -> dict[str, float]:
        """Compute centrality scores for all entities.

        Uses degree centrality as a measure of importance.

        Returns:
            Dictionary mapping entity ID to centrality score.
        """
        return nx.degree_centrality(self._graph)

    def to_json(self) -> dict:
        """Export graph to JSON-serializable format.

        Returns:
            Node-link data format for the graph.
        """
        return nx.node_link_data(self._graph)

    @classmethod
    def from_json(cls, data: dict) -> "SemanticGraph":
        """Load graph from JSON format.

        Args:
            data: Node-link data dictionary.

        Returns:
            A new SemanticGraph instance.
        """
        graph = nx.node_link_graph(data)
        return cls(graph)
