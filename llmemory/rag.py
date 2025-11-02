"""
RAG (Retrieval-Augmented Generation) functionality for LLMemory.
"""

from typing import List, Optional, Dict, Any, Tuple
import json
import logging
from datetime import datetime

from llmemory.models import Memory
from llmemory.database import Database
from llmemory.embeddings import EmbeddingProvider

logger = logging.getLogger(__name__)


class RAG:
    """Handles document storage and retrieval using vector similarity."""

    def __init__(self, db: Database, embedding_provider: EmbeddingProvider):
        """
        Initialize RAG.

        Args:
            db: Database instance
            embedding_provider: Embedding provider for generating embeddings
        """
        self.db = db
        self.embedding_provider = embedding_provider

    def add_memory(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        memory_id: Optional[str] = None,
    ) -> Memory:
        """
        Add a new memory to the database.

        Args:
            content: Text content of the memory
            metadata: Optional metadata dictionary
            memory_id: Optional custom ID (auto-generated if not provided)

        Returns:
            Memory object with generated embedding
        """
        memory = Memory(
            id=memory_id if memory_id else None,
            content=content,
            metadata=metadata or {},
        )

        # Generate embedding
        embedding = self.embedding_provider.embed(content)
        memory.embedding = embedding

        # Insert into database
        with self.db.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memories (id, content, metadata, embedding, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    content = EXCLUDED.content,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding,
                    updated_at = EXCLUDED.updated_at
                RETURNING created_at, updated_at
                """,
                (
                    memory.id,
                    memory.content,
                    json.dumps(memory.metadata),
                    embedding,
                    datetime.utcnow(),
                    datetime.utcnow(),
                ),
            )
            row = cur.fetchone()
            memory.created_at = row["created_at"]
            memory.updated_at = row["updated_at"]

        self.db.conn.commit()
        logger.info(f"Added memory: {memory.id}")
        return memory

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
        contents = [m[0] for m in memories]
        embeddings = self.embedding_provider.embed_batch(contents)

        memory_objects = []
        with self.db.conn.cursor() as cur:
            for i, (content, metadata) in enumerate(memories):
                memory = Memory(content=content, metadata=metadata or {})
                memory.embedding = embeddings[i]

                cur.execute(
                    """
                    INSERT INTO memories (id, content, metadata, embedding, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING created_at, updated_at
                    """,
                    (
                        memory.id,
                        memory.content,
                        json.dumps(memory.metadata),
                        embeddings[i],
                        datetime.utcnow(),
                        datetime.utcnow(),
                    ),
                )
                row = cur.fetchone()
                memory.created_at = row["created_at"]
                memory.updated_at = row["updated_at"]
                memory_objects.append(memory)

        self.db.conn.commit()
        logger.info(f"Added {len(memory_objects)} memories in batch")
        return memory_objects

    def search(
        self,
        query: str,
        limit: int = 10,
        similarity_threshold: Optional[float] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Memory, float]]:
        """
        Search for similar memories using vector similarity.

        Args:
            query: Query text
            limit: Maximum number of results
            similarity_threshold: Minimum similarity score (0-1)
            metadata_filter: Optional metadata filters (exact match)

        Returns:
            List of (Memory, similarity_score) tuples
        """
        # Generate query embedding
        query_embedding = self.embedding_provider.embed(query)

        # Build query with optional filters
        where_clauses = []
        params: List[Any] = [query_embedding, limit]

        if similarity_threshold is not None:
            where_clauses.append("(1 - (embedding <=> %s::vector)) >= %s")
            params.insert(2, similarity_threshold)

        if metadata_filter:
            for key, value in metadata_filter.items():
                where_clauses.append(f"metadata->>%s = %s")
                params.extend([key, str(value)])

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        sql = f"""
            SELECT
                id, content, metadata, embedding,
                created_at, updated_at,
                1 - (embedding <=> %s::vector) AS similarity
            FROM memories
            {where_sql}
            ORDER BY similarity DESC
            LIMIT %s
        """

        results = []
        with self.db.conn.cursor() as cur:
            cur.execute(sql, params)
            for row in cur.fetchall():
                memory = Memory(
                    id=row["id"],
                    content=row["content"],
                    metadata=row["metadata"],
                    embedding=row["embedding"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
                similarity = float(row["similarity"])
                results.append((memory, similarity))

        logger.info(f"Found {len(results)} similar memories for query")
        return results

    def get_memory(self, memory_id: str) -> Optional[Memory]:
        """
        Get a specific memory by ID.

        Args:
            memory_id: Memory ID

        Returns:
            Memory object or None if not found
        """
        with self.db.conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content, metadata, embedding, created_at, updated_at
                FROM memories
                WHERE id = %s
                """,
                (memory_id,),
            )
            row = cur.fetchone()

        if row:
            return Memory(
                id=row["id"],
                content=row["content"],
                metadata=row["metadata"],
                embedding=row["embedding"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
        return None

    def delete_memory(self, memory_id: str) -> bool:
        """
        Delete a memory by ID.

        Args:
            memory_id: Memory ID

        Returns:
            True if deleted, False if not found
        """
        with self.db.conn.cursor() as cur:
            cur.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
            deleted = cur.rowcount > 0

        self.db.conn.commit()
        if deleted:
            logger.info(f"Deleted memory: {memory_id}")
        return deleted
