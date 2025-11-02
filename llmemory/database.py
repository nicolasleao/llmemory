"""
Database connection and schema management for LLMemory.
"""

import psycopg
from psycopg.rows import dict_row
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class Database:
    """Manages PostgreSQL connection and schema for LLMemory."""

    def __init__(
        self,
        connection_string: Optional[str] = None,
        host: str = "localhost",
        port: int = 5432,
        database: str = "llmemory",
        user: str = "postgres",
        password: str = "",
        embedding_dim: int = 1536,
    ):
        """
        Initialize database connection.

        Args:
            connection_string: PostgreSQL connection string (takes precedence)
            host: Database host
            port: Database port
            database: Database name
            user: Database user
            password: Database password
            embedding_dim: Dimension of embedding vectors (default 1536 for OpenAI)
        """
        if connection_string:
            self.connection_string = connection_string
        else:
            self.connection_string = (
                f"postgresql://{user}:{password}@{host}:{port}/{database}"
            )

        self.embedding_dim = embedding_dim
        self._conn: Optional[psycopg.Connection] = None

    def connect(self) -> None:
        """Establish database connection."""
        try:
            self._conn = psycopg.connect(
                self.connection_string, row_factory=dict_row, autocommit=False
            )
            logger.info("Database connection established")
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise

    def close(self) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()
            logger.info("Database connection closed")

    @property
    def conn(self) -> psycopg.Connection:
        """Get database connection, creating it if needed."""
        if self._conn is None or self._conn.closed:
            self.connect()
        return self._conn

    def initialize_schema(self) -> None:
        """
        Initialize database schema with pgvector extension and required tables.
        """
        with self.conn.cursor() as cur:
            # Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            # Create memories table (for RAG)
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata JSONB DEFAULT '{{}}',
                    embedding vector({self.embedding_dim}),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create index for vector similarity search
            cur.execute("""
                CREATE INDEX IF NOT EXISTS memories_embedding_idx
                ON memories USING ivfflat (embedding vector_cosine_ops)
                WITH (lists = 100);
            """)

            # Create nodes table (for knowledge graph)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    node_type TEXT NOT NULL,
                    properties JSONB DEFAULT '{}',
                    memory_id TEXT REFERENCES memories(id) ON DELETE SET NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create edges table (for knowledge graph relationships)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    target_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL,
                    properties JSONB DEFAULT '{}',
                    weight FLOAT DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # Create indices for graph traversal
            cur.execute("""
                CREATE INDEX IF NOT EXISTS edges_source_idx ON edges(source_id);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS edges_target_idx ON edges(target_id);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS nodes_memory_idx ON nodes(memory_id);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS nodes_type_idx ON nodes(node_type);
            """)

            self.conn.commit()
            logger.info("Database schema initialized successfully")

    def drop_schema(self) -> None:
        """Drop all tables (use with caution!)."""
        with self.conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS edges CASCADE;")
            cur.execute("DROP TABLE IF EXISTS nodes CASCADE;")
            cur.execute("DROP TABLE IF EXISTS memories CASCADE;")
            self.conn.commit()
            logger.info("Database schema dropped")

    def __enter__(self) -> "Database":
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.close()
