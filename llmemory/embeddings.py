"""
Embedding generation interface supporting multiple providers.
"""

from typing import List, Protocol, Optional
from abc import abstractmethod
import logging

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers."""

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        ...

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the dimension of the embeddings."""
        ...


class OpenAIEmbeddings:
    """OpenAI embedding provider."""

    def __init__(
        self, api_key: Optional[str] = None, model: str = "text-embedding-3-small"
    ):
        """
        Initialize OpenAI embeddings.

        Args:
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            model: OpenAI embedding model to use
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI package not installed. Install with: pip install llmemory[openai]"
            )

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self._dimension = 1536 if "3-small" in model else 3072

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        response = self.client.embeddings.create(input=[text], model=self.model)
        return response.data[0].embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        response = self.client.embeddings.create(input=texts, model=self.model)
        return [item.embedding for item in response.data]

    @property
    def dimension(self) -> int:
        """Return the dimension of the embeddings."""
        return self._dimension


class AnthropicEmbeddings:
    """Anthropic/Voyage AI embedding provider."""

    def __init__(self, api_key: Optional[str] = None, model: str = "voyage-2"):
        """
        Initialize Anthropic/Voyage embeddings.

        Args:
            api_key: Voyage API key
            model: Voyage embedding model to use
        """
        try:
            import voyageai
        except ImportError:
            raise ImportError(
                "VoyageAI package not installed. Install with: pip install voyageai"
            )

        self.client = voyageai.Client(api_key=api_key)
        self.model = model
        self._dimension = 1024 if "voyage-2" in model else 1536

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        result = self.client.embed([text], model=self.model)
        return result.embeddings[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        result = self.client.embed(texts, model=self.model)
        return result.embeddings

    @property
    def dimension(self) -> int:
        """Return the dimension of the embeddings."""
        return self._dimension


class CustomEmbeddings:
    """
    Custom embedding provider for user-defined embedding functions.

    Example:
        def my_embed_func(text: str) -> List[float]:
            # Your custom embedding logic
            return [0.1, 0.2, ...]

        embeddings = CustomEmbeddings(embed_fn=my_embed_func, dimension=768)
    """

    def __init__(
        self,
        embed_fn: callable,
        dimension: int,
        batch_fn: Optional[callable] = None,
    ):
        """
        Initialize custom embeddings.

        Args:
            embed_fn: Function that takes a string and returns a list of floats
            dimension: Dimension of the embeddings
            batch_fn: Optional function for batch embedding
        """
        self._embed_fn = embed_fn
        self._dimension = dimension
        self._batch_fn = batch_fn

    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        return self._embed_fn(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        if self._batch_fn:
            return self._batch_fn(texts)
        # Fallback to sequential embedding
        return [self.embed(text) for text in texts]

    @property
    def dimension(self) -> int:
        """Return the dimension of the embeddings."""
        return self._dimension
