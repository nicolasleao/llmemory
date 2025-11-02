"""
LLMemory - A library for LLM memory combining RAG and knowledge graphs.
"""

from llmemory.client import LLMemory
from llmemory.models import Memory, MemoryNode, MemoryEdge, RetrievalResult

__version__ = "0.1.0"
__all__ = ["LLMemory", "Memory", "MemoryNode", "MemoryEdge", "RetrievalResult"]
