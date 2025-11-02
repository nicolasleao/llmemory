"""
Knowledge graph functionality for LLMemory.
"""

from typing import List, Optional, Dict, Any, Set
import json
import logging
from datetime import datetime
from collections import deque

from llmemory.models import MemoryNode, MemoryEdge
from llmemory.database import Database

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    """Manages the knowledge graph of memory nodes and relationships."""

    def __init__(self, db: Database):
        """
        Initialize Knowledge Graph.

        Args:
            db: Database instance
        """
        self.db = db

    def add_node(
        self,
        name: str,
        node_type: str,
        properties: Optional[Dict[str, Any]] = None,
        memory_id: Optional[str] = None,
        node_id: Optional[str] = None,
    ) -> MemoryNode:
        """
        Add a node to the knowledge graph.

        Args:
            name: Node name
            node_type: Type/category of the node
            properties: Optional properties dictionary
            memory_id: Optional link to a memory document
            node_id: Optional custom ID (auto-generated if not provided)

        Returns:
            MemoryNode object
        """
        node = MemoryNode(
            id=node_id if node_id else None,
            name=name,
            node_type=node_type,
            properties=properties or {},
            memory_id=memory_id,
        )

        with self.db.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO nodes (id, name, node_type, properties, memory_id, created_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    node_type = EXCLUDED.node_type,
                    properties = EXCLUDED.properties,
                    memory_id = EXCLUDED.memory_id
                RETURNING created_at
                """,
                (
                    node.id,
                    node.name,
                    node.node_type,
                    json.dumps(node.properties),
                    node.memory_id,
                    datetime.utcnow(),
                ),
            )
            row = cur.fetchone()
            node.created_at = row["created_at"]

        self.db.conn.commit()
        logger.info(f"Added node: {node.id} ({node.name})")
        return node

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        properties: Optional[Dict[str, Any]] = None,
        weight: float = 1.0,
        edge_id: Optional[str] = None,
    ) -> MemoryEdge:
        """
        Add an edge (relationship) between two nodes.

        Args:
            source_id: Source node ID
            target_id: Target node ID
            relation_type: Type of relationship
            properties: Optional properties dictionary
            weight: Edge weight (default 1.0)
            edge_id: Optional custom ID (auto-generated if not provided)

        Returns:
            MemoryEdge object
        """
        edge = MemoryEdge(
            id=edge_id if edge_id else None,
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            properties=properties or {},
            weight=weight,
        )

        with self.db.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO edges (id, source_id, target_id, relation_type, properties, weight, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    source_id = EXCLUDED.source_id,
                    target_id = EXCLUDED.target_id,
                    relation_type = EXCLUDED.relation_type,
                    properties = EXCLUDED.properties,
                    weight = EXCLUDED.weight
                RETURNING created_at
                """,
                (
                    edge.id,
                    edge.source_id,
                    edge.target_id,
                    edge.relation_type,
                    json.dumps(edge.properties),
                    edge.weight,
                    datetime.utcnow(),
                ),
            )
            row = cur.fetchone()
            edge.created_at = row["created_at"]

        self.db.conn.commit()
        logger.info(f"Added edge: {edge.source_id} -> {edge.target_id} ({edge.relation_type})")
        return edge

    def get_node(self, node_id: str) -> Optional[MemoryNode]:
        """
        Get a node by ID.

        Args:
            node_id: Node ID

        Returns:
            MemoryNode or None if not found
        """
        with self.db.conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, name, node_type, properties, memory_id, created_at
                FROM nodes
                WHERE id = %s
                """,
                (node_id,),
            )
            row = cur.fetchone()

        if row:
            return MemoryNode(
                id=row["id"],
                name=row["name"],
                node_type=row["node_type"],
                properties=row["properties"],
                memory_id=row["memory_id"],
                created_at=row["created_at"],
            )
        return None

    def get_nodes_by_memory(self, memory_id: str) -> List[MemoryNode]:
        """
        Get all nodes linked to a specific memory.

        Args:
            memory_id: Memory ID

        Returns:
            List of MemoryNode objects
        """
        with self.db.conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, name, node_type, properties, memory_id, created_at
                FROM nodes
                WHERE memory_id = %s
                """,
                (memory_id,),
            )
            nodes = [
                MemoryNode(
                    id=row["id"],
                    name=row["name"],
                    node_type=row["node_type"],
                    properties=row["properties"],
                    memory_id=row["memory_id"],
                    created_at=row["created_at"],
                )
                for row in cur.fetchall()
            ]

        return nodes

    def get_edges(
        self, source_id: Optional[str] = None, target_id: Optional[str] = None
    ) -> List[MemoryEdge]:
        """
        Get edges by source and/or target node.

        Args:
            source_id: Optional source node ID filter
            target_id: Optional target node ID filter

        Returns:
            List of MemoryEdge objects
        """
        where_clauses = []
        params = []

        if source_id:
            where_clauses.append("source_id = %s")
            params.append(source_id)
        if target_id:
            where_clauses.append("target_id = %s")
            params.append(target_id)

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        with self.db.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, source_id, target_id, relation_type, properties, weight, created_at
                FROM edges
                {where_sql}
                """,
                params,
            )
            edges = [
                MemoryEdge(
                    id=row["id"],
                    source_id=row["source_id"],
                    target_id=row["target_id"],
                    relation_type=row["relation_type"],
                    properties=row["properties"],
                    weight=row["weight"],
                    created_at=row["created_at"],
                )
                for row in cur.fetchall()
            ]

        return edges

    def traverse(
        self,
        start_node_ids: List[str],
        max_depth: int = 2,
        relation_filter: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Traverse the graph starting from given nodes using BFS.

        Args:
            start_node_ids: List of starting node IDs
            max_depth: Maximum traversal depth
            relation_filter: Optional list of relation types to follow

        Returns:
            Dictionary with 'nodes' and 'edges' lists of discovered elements
        """
        visited_nodes: Set[str] = set()
        visited_edges: Set[str] = set()
        queue: deque = deque([(node_id, 0) for node_id in start_node_ids])

        nodes_result: List[MemoryNode] = []
        edges_result: List[MemoryEdge] = []

        while queue:
            current_id, depth = queue.popleft()

            if current_id in visited_nodes:
                continue

            visited_nodes.add(current_id)

            # Get current node
            node = self.get_node(current_id)
            if node:
                nodes_result.append(node)

            # Stop if max depth reached
            if depth >= max_depth:
                continue

            # Get outgoing edges
            edges = self.get_edges(source_id=current_id)

            for edge in edges:
                # Filter by relation type if specified
                if relation_filter and edge.relation_type not in relation_filter:
                    continue

                if edge.id not in visited_edges:
                    visited_edges.add(edge.id)
                    edges_result.append(edge)

                    # Add target node to queue
                    if edge.target_id not in visited_nodes:
                        queue.append((edge.target_id, depth + 1))

            # Also check incoming edges for bidirectional traversal
            edges = self.get_edges(target_id=current_id)

            for edge in edges:
                if relation_filter and edge.relation_type not in relation_filter:
                    continue

                if edge.id not in visited_edges:
                    visited_edges.add(edge.id)
                    edges_result.append(edge)

                    if edge.source_id not in visited_nodes:
                        queue.append((edge.source_id, depth + 1))

        logger.info(
            f"Graph traversal found {len(nodes_result)} nodes and {len(edges_result)} edges"
        )
        return {"nodes": nodes_result, "edges": edges_result}

    def delete_node(self, node_id: str) -> bool:
        """
        Delete a node (edges will be cascade deleted).

        Args:
            node_id: Node ID

        Returns:
            True if deleted, False if not found
        """
        with self.db.conn.cursor() as cur:
            cur.execute("DELETE FROM nodes WHERE id = %s", (node_id,))
            deleted = cur.rowcount > 0

        self.db.conn.commit()
        if deleted:
            logger.info(f"Deleted node: {node_id}")
        return deleted

    def delete_edge(self, edge_id: str) -> bool:
        """
        Delete an edge.

        Args:
            edge_id: Edge ID

        Returns:
            True if deleted, False if not found
        """
        with self.db.conn.cursor() as cur:
            cur.execute("DELETE FROM edges WHERE id = %s", (edge_id,))
            deleted = cur.rowcount > 0

        self.db.conn.commit()
        if deleted:
            logger.info(f"Deleted edge: {edge_id}")
        return deleted
