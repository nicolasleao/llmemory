"""Tests for data models."""

import pytest
from llmemory.models import Memory, MemoryNode, MemoryEdge, RetrievalResult


def test_memory_creation():
    """Test Memory model creation."""
    memory = Memory(content="Test content", metadata={"key": "value"})

    assert memory.content == "Test content"
    assert memory.metadata == {"key": "value"}
    assert memory.id is not None  # Auto-generated UUID
    assert memory.embedding is None
    assert memory.created_at is None
    assert memory.updated_at is None


def test_memory_with_embedding():
    """Test Memory model with embedding."""
    memory = Memory(content="Test", embedding=[0.1, 0.2, 0.3])

    assert memory.embedding == [0.1, 0.2, 0.3]


def test_memory_node_creation():
    """Test MemoryNode model creation."""
    node = MemoryNode(
        name="Python",
        node_type="language",
        properties={"paradigm": "multi"},
        memory_id="mem_123",
    )

    assert node.name == "Python"
    assert node.node_type == "language"
    assert node.properties == {"paradigm": "multi"}
    assert node.memory_id == "mem_123"
    assert node.id is not None


def test_memory_edge_creation():
    """Test MemoryEdge model creation."""
    edge = MemoryEdge(
        source_id="node_1",
        target_id="node_2",
        relation_type="is_related_to",
        weight=0.85,
    )

    assert edge.source_id == "node_1"
    assert edge.target_id == "node_2"
    assert edge.relation_type == "is_related_to"
    assert edge.weight == 0.85
    assert edge.id is not None


def test_retrieval_result():
    """Test RetrievalResult model."""
    memory = Memory(content="Test")
    node = MemoryNode(name="Test", node_type="test")
    edge = MemoryEdge(source_id="1", target_id="2", relation_type="test")

    result = RetrievalResult(
        memories=[memory],
        related_nodes=[node],
        related_edges=[edge],
        similarity_scores={"test": 0.95},
    )

    assert len(result.memories) == 1
    assert len(result.related_nodes) == 1
    assert len(result.related_edges) == 1
    assert result.similarity_scores["test"] == 0.95
