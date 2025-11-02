"""
Advanced usage example for LLMemory.

This example demonstrates:
1. Batch operations
2. Graph traversal
3. Complex queries with filters
4. Integration with real embedding providers
"""

from llmemory import LLMemory
from llmemory.embeddings import CustomEmbeddings
import random


def dummy_embed(text: str):
    """Dummy embedding for demo."""
    random.seed(hash(text) % (2**32))
    return [random.random() for _ in range(384)]


def main():
    # Initialize
    embedding_provider = CustomEmbeddings(embed_fn=dummy_embed, dimension=384)

    llm = LLMemory(
        host="localhost",
        database="llmemory",
        user="postgres",
        password="postgres",
        embedding_provider=embedding_provider,
        embedding_dim=384,
    )

    llm.initialize(drop_existing=True)

    # Example 1: Batch memory insertion
    print("1. Batch inserting memories...")

    programming_facts = [
        ("JavaScript is the most popular web programming language.", {"category": "web"}),
        ("React is a JavaScript library for building user interfaces.", {"category": "web"}),
        ("Vue.js is a progressive framework for building UIs.", {"category": "web"}),
        (
            "Neural networks are computing systems inspired by biological neural networks.",
            {"category": "ai"},
        ),
        (
            "Deep learning uses neural networks with multiple layers.",
            {"category": "ai"},
        ),
    ]

    memories = llm.add_memories_batch(programming_facts)
    print(f"Added {len(memories)} memories in batch")

    # Example 2: Build a complex knowledge graph
    print("\n2. Building a complex knowledge graph...")

    # Create nodes for a web development technology stack
    node_js = llm.add_node("JavaScript", "language", memory_id=memories[0].id)
    node_react = llm.add_node("React", "library", memory_id=memories[1].id)
    node_vue = llm.add_node("Vue.js", "framework", memory_id=memories[2].id)
    node_web = llm.add_node("Web Development", "field")
    node_frontend = llm.add_node("Frontend", "subdomain")

    # AI/ML nodes
    node_nn = llm.add_node("Neural Networks", "concept", memory_id=memories[3].id)
    node_dl = llm.add_node("Deep Learning", "field", memory_id=memories[4].id)
    node_ai = llm.add_node("Artificial Intelligence", "field")

    # Create relationships
    llm.add_edge(node_react.id, node_js.id, "built_with", weight=1.0)
    llm.add_edge(node_vue.id, node_js.id, "built_with", weight=1.0)
    llm.add_edge(node_react.id, node_frontend.id, "used_in", weight=0.9)
    llm.add_edge(node_vue.id, node_frontend.id, "used_in", weight=0.9)
    llm.add_edge(node_frontend.id, node_web.id, "part_of", weight=1.0)

    llm.add_edge(node_dl.id, node_nn.id, "uses", weight=1.0)
    llm.add_edge(node_dl.id, node_ai.id, "subset_of", weight=1.0)

    print("Knowledge graph created with 8 nodes and 7 edges")

    # Example 3: Graph traversal
    print("\n3. Traversing graph from 'React' node...")

    traversal = llm.graph.traverse(
        start_node_ids=[node_react.id], max_depth=3, relation_filter=None
    )

    print(f"Discovered {len(traversal['nodes'])} nodes:")
    for node in traversal["nodes"]:
        print(f"  - {node.name} ({node.node_type})")

    print(f"\nDiscovered {len(traversal['edges'])} edges:")
    for edge in traversal["edges"]:
        source = llm.get_node(edge.source_id)
        target = llm.get_node(edge.target_id)
        if source and target:
            print(f"  - {source.name} --[{edge.relation_type}]--> {target.name}")

    # Example 4: Complex retrieval with filters
    print("\n4. Complex retrieval: 'web frameworks' with category filter...")

    results = llm.retrieve_memories(
        query="web frameworks and libraries",
        rag_limit=3,
        graph_depth=2,
        include_graph=True,
    )

    print(f"\nRetrieved {len(results.memories)} memories")
    print(f"Related nodes: {len(results.related_nodes)}")
    print(f"Related edges: {len(results.related_edges)}")

    # Show the complete context
    print("\n5. Complete retrieval context:")
    print("\nMemories:")
    for memory in results.memories:
        print(f"  [{memory.id[:8]}] {memory.content[:60]}...")

    print("\nKnowledge Graph Context:")
    for node in results.related_nodes:
        print(f"  - {node.name} ({node.node_type})")

    # Example 5: Specific metadata filtering
    print("\n6. Searching only AI-related memories...")

    ai_results = llm.retrieve_memories(
        query="neural networks", rag_limit=5, graph_depth=1
    )

    print(f"Found {len(ai_results.memories)} AI memories")
    for memory in ai_results.memories:
        print(f"  - {memory.content[:70]}...")

    llm.close()
    print("\n✓ Advanced example completed!")


if __name__ == "__main__":
    main()
