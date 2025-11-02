"""Pytest configuration and fixtures."""

import pytest
import os


@pytest.fixture
def db_config():
    """Database configuration for tests."""
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "port": int(os.getenv("DB_PORT", "5432")),
        "database": os.getenv("DB_NAME", "llmemory_test"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", "postgres"),
    }


@pytest.fixture
def dummy_embeddings():
    """Fixture for dummy embeddings."""
    from llmemory.embeddings import CustomEmbeddings
    import random

    def embed_fn(text: str):
        random.seed(hash(text) % (2**32))
        return [random.random() for _ in range(384)]

    return CustomEmbeddings(embed_fn=embed_fn, dimension=384)
