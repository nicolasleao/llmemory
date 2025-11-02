"""
Main client interface for LLMemory.
"""

from typing import List, Optional, Dict, Any, Tuple
import logging

from llmemory.database import Database
from llmemory.embeddings import EmbeddingProvider, OpenAIEmbeddings
from llmemory.rag import RAG
from llmemory.graph import KnowledgeGraph
from llmemory.models import Memory, MemoryNode, MemoryEdge, RetrievalResult

logger = logging.getLogger(__name__)


class LLMemory:
    """
    Main interface for LLMemory - combines RAG and Knowledge Graph.

    Example:
        from llmemory import LLMemory
        from llmemory.embeddings import OpenAIEmbeddings

        # Initialize
        llm = LLMemory(
            connection_string="postgresql://user:pass@localhost/llmemory",
            embedding_provider=OpenAIEmbeddings()
        )

        # Initialize schema
        llm.initialize()

        # Add a memory
        memory = llm.add_memory("Python is a programming language")

        # Add graph nodes and relationships
        node1 = llm.add_node("Python", "language", memory_id=memory.id)
        node2 = llm.add_node("Programming", "concept")
        llm.add_edge(node1.id, node2.id, "is_type_of")

        # Retrieve memories (RAG + Graph)
        results = llm.retrieve_memories("Tell me about Python")
    """

    def __init__(
        self,
        connection_string: Optional[str] = None,
        host: str = "localhost",
        port: int = 5432,
        database: str = "llmemory",
        user: str = "postgres",
        password: str = "",
        embedding_provider: Optional[EmbeddingProvider] = None,
        embedding_dim: int = 1536,
    ):
        """
        Initialize LLMemory.

        Args:
            connection_string: PostgreSQL connection string (takes precedence)
            host: Database host
            port: Database port
            database: Database name
            user: Database user
            password: Database password
            embedding_provider: Embedding provider (defaults to OpenAI)
            embedding_dim: Dimension of embeddings (must match provider)
        """
        # Initialize database
        self.db = Database(
            connection_string=connection_string,
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            embedding_dim=embedding_dim,
        )

        # Initialize embedding provider
        if embedding_provider is None:
            logger.warning(
                "No embedding provider specified, defaulting to OpenAI. "
                "Install with: pip install llmemory[openai]"
            )
            embedding_provider = OpenAIEmbeddings()

        self.embedding_provider = embedding_provider

        # Initialize RAG and Knowledge Graph
        self.rag = RAG(self.db, self.embedding_provider)
        self.graph = KnowledgeGraph(self.db)

    def initialize(self, drop_existing: bool = False) -> None:
        """
        Initialize database schema.

        Args:
            drop_existing: If True, drop existing tables first (CAUTION!)
        """
        self.db.connect()
        if drop_existing:
            logger.warning("Dropping existing schema!")
            self.db.drop_schema()
        self.db.initialize_schema()
        logger.info("LLMemory initialized successfully")

    def close(self) -> None:
        """Close database connection."""
        self.db.close()

    # RAG Methods

    def add_memory(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        memory_id: Optional[str] = None,
    ) -> Memory:
        """
        Add a memory document.

        Args:
            content: Text content
            metadata: Optional metadata
            memory_id: Optional custom ID

        Returns:
            Memory object
        """
        return self.rag.add_memory(content, metadata, memory_id)

    def add_memories_batch(
        self, memories: List[Tuple[str, Optional[Dict[str, Any]]]]
    ) -> List[Memory]:
        """
        Add multiple memories in batch.

        Args:
            memories: List of (content, metadata) tuples

        Returns:
            List of Memory objects
        """
        return self.rag.add_memories_batch(memories)

    def search_memories(
        self,
        query: str,
        limit: int = 10,
        similarity_threshold: Optional[float] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Memory, float]]:
        """
        Search for similar memories using RAG.

        Args:
            query: Query text
            limit: Maximum number of results
            similarity_threshold: Minimum similarity score (0-1)
            metadata_filter: Optional metadata filters

        Returns:
            List of (Memory, similarity_score) tuples
        """
        return self.rag.search(query, limit, similarity_threshold, metadata_filter)

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """Get a specific memory by ID."""
        return self.rag.get_memory(memory_id)

    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory by ID."""
        return self.rag.delete_memory(memory_id)

    # Knowledge Graph Methods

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
            node_id: Optional custom ID

        Returns:
            MemoryNode object
        """
        return self.graph.add_node(name, node_type, properties, memory_id, node_id)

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
            weight: Edge weight
            edge_id: Optional custom ID

        Returns:
            MemoryEdge object
        """
        return self.graph.add_edge(
            source_id, target_id, relation_type, properties, weight, edge_id
        )

    def get_node(self, node_id: str) -> Optional[MemoryNode]:
        """Get a node by ID."""
        return self.graph.get_node(node_id)

    def get_nodes_by_memory(self, memory_id: str) -> List[MemoryNode]:
        """Get all nodes linked to a specific memory."""
        return self.graph.get_nodes_by_memory(memory_id)

    def get_edges(
        self, source_id: Optional[str] = None, target_id: Optional[str] = None
    ) -> List[MemoryEdge]:
        """Get edges by source and/or target node."""
        return self.graph.get_edges(source_id, target_id)

    def delete_node(self, node_id: str) -> bool:
        """Delete a node (and its edges)."""
        return self.graph.delete_node(node_id)

    def delete_edge(self, edge_id: str) -> bool:
        """Delete an edge."""
        return self.graph.delete_edge(edge_id)

    # Combined Retrieval Method

    def retrieve_memories(
        self,
        query: str,
        rag_limit: int = 10,
        similarity_threshold: Optional[float] = None,
        graph_depth: int = 2,
        include_graph: bool = True,
        relation_filter: Optional[List[str]] = None,
    ) -> RetrievalResult:
        """
        Retrieve memories using both RAG and Knowledge Graph.

        This method:
        1. Performs vector similarity search to find relevant memories
        2. Finds nodes linked to those memories
        3. Traverses the knowledge graph to find related nodes

        Args:
            query: Query text
            rag_limit: Maximum number of RAG results
            similarity_threshold: Minimum similarity score for RAG
            graph_depth: Maximum graph traversal depth
            include_graph: Whether to include graph traversal
            relation_filter: Optional list of relation types to follow

        Returns:
            RetrievalResult with memories, nodes, edges, and similarity scores
        """
        logger.info(f"Retrieving memories for query: {query[:50]}...")

        # Step 1: RAG search
        rag_results = self.rag.search(query, rag_limit, similarity_threshold)
        memories = [memory for memory, _ in rag_results]
        similarity_scores = {memory.id: score for memory, score in rag_results}

        # Step 2: Get nodes linked to retrieved memories
        all_nodes: List[MemoryNode] = []
        all_edges: List[MemoryEdge] = []
        start_node_ids: List[str] = []

        if include_graph:
            for memory in memories:
                linked_nodes = self.graph.get_nodes_by_memory(memory.id)
                all_nodes.extend(linked_nodes)
                start_node_ids.extend([node.id for node in linked_nodes])

            # Step 3: Traverse graph from linked nodes
            if start_node_ids and graph_depth > 0:
                graph_result = self.graph.traverse(
                    start_node_ids, max_depth=graph_depth, relation_filter=relation_filter
                )

                # Combine with existing nodes/edges (avoid duplicates)
                node_ids = {node.id for node in all_nodes}
                for node in graph_result["nodes"]:
                    if node.id not in node_ids:
                        all_nodes.append(node)
                        node_ids.add(node.id)

                edge_ids = {edge.id for edge in all_edges}
                for edge in graph_result["edges"]:
                    if edge.id not in edge_ids:
                        all_edges.append(edge)
                        edge_ids.add(edge.id)

        result = RetrievalResult(
            memories=memories,
            related_nodes=all_nodes,
            related_edges=all_edges,
            similarity_scores=similarity_scores,
        )

        logger.info(
            f"Retrieved {len(memories)} memories, {len(all_nodes)} nodes, "
            f"{len(all_edges)} edges"
        )

        return result

    def __enter__(self) -> "LLMemory":
        """Context manager entry."""
        self.db.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.close()
