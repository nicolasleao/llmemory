"""
Data models for LLMemory.
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
import uuid


class Memory(BaseModel):
    """Represents a memory document with text content and metadata."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    class Config:
        json_schema_extra = {
            "example": {
                "id": "123e4567-e89b-12d3-a456-426614174000",
                "content": "Python is a high-level programming language.",
                "metadata": {"source": "wikipedia", "topic": "programming"},
            }
        }


class MemoryNode(BaseModel):
    """Represents a node in the knowledge graph."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    node_type: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    memory_id: Optional[str] = None  # Link to a Memory document
    created_at: Optional[datetime] = None

    class Config:
        json_schema_extra = {
            "example": {
                "id": "node_123",
                "name": "Python",
                "node_type": "programming_language",
                "properties": {"paradigm": "multi-paradigm"},
            }
        }


class MemoryEdge(BaseModel):
    """Represents an edge (relationship) between nodes in the knowledge graph."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_id: str
    target_id: str
    relation_type: str
    properties: Dict[str, Any] = Field(default_factory=dict)
    weight: float = 1.0
    created_at: Optional[datetime] = None

    class Config:
        json_schema_extra = {
            "example": {
                "id": "edge_123",
                "source_id": "node_1",
                "target_id": "node_2",
                "relation_type": "is_related_to",
                "weight": 0.85,
            }
        }


class RetrievalResult(BaseModel):
    """Result from retrieve_memories containing both RAG matches and graph nodes."""

    memories: List[Memory] = Field(default_factory=list)
    related_nodes: List[MemoryNode] = Field(default_factory=list)
    related_edges: List[MemoryEdge] = Field(default_factory=list)
    similarity_scores: Dict[str, float] = Field(default_factory=dict)

    class Config:
        json_schema_extra = {
            "example": {
                "memories": [],
                "related_nodes": [],
                "related_edges": [],
                "similarity_scores": {"mem_1": 0.95, "mem_2": 0.87},
            }
        }
