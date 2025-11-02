"""Tests for embedding providers."""

import pytest
from llmemory.embeddings import CustomEmbeddings


def test_custom_embeddings():
    """Test custom embedding provider."""

    def embed_fn(text: str):
        return [0.1, 0.2, 0.3]

    embeddings = CustomEmbeddings(embed_fn=embed_fn, dimension=3)

    result = embeddings.embed("test")
    assert result == [0.1, 0.2, 0.3]
    assert embeddings.dimension == 3


def test_custom_embeddings_batch():
    """Test custom embedding provider batch mode."""

    def embed_fn(text: str):
        return [len(text) * 0.1, len(text) * 0.2]

    def batch_fn(texts):
        return [embed_fn(text) for text in texts]

    embeddings = CustomEmbeddings(embed_fn=embed_fn, dimension=2, batch_fn=batch_fn)

    results = embeddings.embed_batch(["hi", "hello"])
    assert len(results) == 2
    assert results[0] == [0.2, 0.4]  # len("hi") = 2
    assert results[1] == [0.5, 1.0]  # len("hello") = 5


def test_custom_embeddings_batch_fallback():
    """Test custom embedding provider batch fallback."""

    def embed_fn(text: str):
        return [float(len(text))]

    embeddings = CustomEmbeddings(embed_fn=embed_fn, dimension=1)

    # Should fall back to sequential embedding
    results = embeddings.embed_batch(["a", "bb", "ccc"])
    assert results == [[1.0], [2.0], [3.0]]
