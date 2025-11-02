"""
Basic usage example for LLMemory.

This example demonstrates:
1. Initializing the library
2. Adding memories
3. Creating knowledge graph nodes and relationships
4. Retrieving memories using combined RAG + Graph
"""

import os
from llmemory import LLMemory
from llmemory.embeddings import OpenAIEmbeddings

# For this example, you can use a custom embedding function
# to avoid needing OpenAI API key
from llmemory.embeddings import CustomEmbeddings
import random


def dummy_embed(text: str):
    """Dummy embedding function for testing (DO NOT USE IN PRODUCTION)."""
    random.seed(hash(text) % (2**32))
    return [random.random() for _ in range(384)]


def main():
    # Initialize with custom embeddings for demo
    # In production, use OpenAIEmbeddings() or another real provider
    embedding_provider = CustomEmbeddings(
        embed_fn=dummy_embed,
        dimension=384,
    )

    # Initialize LLMemory
    llm = LLMemory(
        host="localhost",
        port=5432,
        database="llmemory",
        user="postgres",
        password="postgres",
        embedding_provider=embedding_provider,
        embedding_dim=384,
    )

    # Initialize schema (first time only)
    print("Initializing database schema...")
    llm.initialize(drop_existing=True)  # Use drop_existing=False in production

    # Step 1: Add some memories
    print("\n1. Adding memories...")

    memory1 = llm.add_memory(
        "Python is a high-level, interpreted programming language known for its simplicity.",
        metadata={"source": "wikipedia", "topic": "programming"},
    )
    print(f"Added memory 1: {memory1.id}")

    memory2 = llm.add_memory(
        "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
        metadata={"source": "textbook", "topic": "ai"},
    )
    print(f"Added memory 2: {memory2.id}")

    memory3 = llm.add_memory(
        "TensorFlow is an open-source machine learning framework developed by Google.",
        metadata={"source": "documentation", "topic": "ai"},
    )
    print(f"Added memory 3: {memory3.id}")

    # Step 2: Create knowledge graph nodes
    print("\n2. Creating knowledge graph nodes...")

    node_python = llm.add_node(
        name="Python",
        node_type="programming_language",
        properties={"paradigm": "multi-paradigm", "typing": "dynamic"},
        memory_id=memory1.id,
    )
    print(f"Created node: {node_python.name}")

    node_ml = llm.add_node(
        name="Machine Learning",
        node_type="field",
        properties={"domain": "artificial_intelligence"},
        memory_id=memory2.id,
    )
    print(f"Created node: {node_ml.name}")

    node_tensorflow = llm.add_node(
        name="TensorFlow",
        node_type="framework",
        properties={"developer": "Google", "language": "Python"},
        memory_id=memory3.id,
    )
    print(f"Created node: {node_tensorflow.name}")

    node_ai = llm.add_node(
        name="Artificial Intelligence",
        node_type="field",
        properties={"domain": "computer_science"},
    )
    print(f"Created node: {node_ai.name}")

    # Step 3: Create relationships
    print("\n3. Creating relationships...")

    edge1 = llm.add_edge(
        source_id=node_tensorflow.id,
        target_id=node_python.id,
        relation_type="implemented_in",
        weight=1.0,
    )
    print(f"Created edge: {node_tensorflow.name} -> {node_python.name}")

    edge2 = llm.add_edge(
        source_id=node_tensorflow.id,
        target_id=node_ml.id,
        relation_type="used_for",
        weight=0.9,
    )
    print(f"Created edge: {node_tensorflow.name} -> {node_ml.name}")

    edge3 = llm.add_edge(
        source_id=node_ml.id,
        target_id=node_ai.id,
        relation_type="subset_of",
        weight=1.0,
    )
    print(f"Created edge: {node_ml.name} -> {node_ai.name}")

    # Step 4: Retrieve memories using RAG + Graph
    print("\n4. Retrieving memories for query: 'Tell me about Python and ML frameworks'")

    results = llm.retrieve_memories(
        query="Tell me about Python and ML frameworks",
        rag_limit=5,
        graph_depth=2,
        include_graph=True,
    )

    print(f"\nFound {len(results.memories)} relevant memories:")
    for i, memory in enumerate(results.memories, 1):
        similarity = results.similarity_scores.get(memory.id, 0)
        print(f"  {i}. (similarity: {similarity:.3f}) {memory.content[:80]}...")

    print(f"\nFound {len(results.related_nodes)} related nodes:")
    for node in results.related_nodes:
        print(f"  - {node.name} ({node.node_type})")

    print(f"\nFound {len(results.related_edges)} relationships:")
    for edge in results.related_edges:
        source = llm.get_node(edge.source_id)
        target = llm.get_node(edge.target_id)
        if source and target:
            print(f"  - {source.name} --[{edge.relation_type}]--> {target.name}")

    # Step 5: Search with filters
    print("\n5. Searching with metadata filter (topic='ai')...")

    ai_results = llm.search_memories(
        query="artificial intelligence",
        limit=5,
        metadata_filter={"topic": "ai"},
    )

    print(f"Found {len(ai_results)} AI-related memories:")
    for memory, score in ai_results:
        print(f"  - (score: {score:.3f}) {memory.content[:80]}...")

    # Clean up
    llm.close()
    print("\n✓ Example completed successfully!")


if __name__ == "__main__":
    main()
