# LLMemory

A Python library for LLM memory that combines **Retrieval-Augmented Generation (RAG)** with a **Knowledge Graph**, all powered by PostgreSQL with the pgvector extension.

## Features

- **RAG (Retrieval-Augmented Generation)**: Store and retrieve documents using vector similarity search
- **Knowledge Graph**: Create nodes and relationships to capture structured knowledge
- **Combined Retrieval**: `retrieve_memories()` returns both similar documents (RAG) and related graph nodes
- **PostgreSQL + pgvector**: Leverages PostgreSQL for reliable storage and pgvector for efficient vector operations
- **Flexible Embeddings**: Support for OpenAI, custom providers, or bring your own embedding function
- **Graph Traversal**: BFS-based graph traversal with configurable depth and relation filters

## Installation

### Basic Installation

```bash
pip install llmemory
```

### With OpenAI Embeddings

```bash
pip install llmemory[openai]
```

### Development Installation

```bash
pip install llmemory[dev]
```

## Prerequisites

You need PostgreSQL with the pgvector extension installed:

```bash
# Install PostgreSQL (example for Ubuntu)
sudo apt-get install postgresql postgresql-contrib

# Install pgvector
cd /tmp
git clone https://github.com/pgvector/pgvector.git
cd pgvector
make
sudo make install

# Create database
createdb llmemory

# Enable extension (run in psql)
psql llmemory -c "CREATE EXTENSION vector;"
```

## Quick Start

```python
from llmemory import LLMemory
from llmemory.embeddings import OpenAIEmbeddings

# Initialize with OpenAI embeddings
llm = LLMemory(
    host="localhost",
    database="llmemory",
    user="postgres",
    password="your_password",
    embedding_provider=OpenAIEmbeddings(api_key="your_openai_key")
)

# Initialize schema (first time only)
llm.initialize()

# Add a memory
memory = llm.add_memory(
    "Python is a high-level programming language.",
    metadata={"source": "wikipedia", "topic": "programming"}
)

# Create knowledge graph nodes
node_python = llm.add_node(
    name="Python",
    node_type="programming_language",
    memory_id=memory.id
)

node_programming = llm.add_node(
    name="Programming",
    node_type="field"
)

# Create a relationship
llm.add_edge(
    source_id=node_python.id,
    target_id=node_programming.id,
    relation_type="is_type_of"
)

# Retrieve memories (RAG + Graph)
results = llm.retrieve_memories(
    query="Tell me about Python",
    rag_limit=5,
    graph_depth=2
)

print(f"Found {len(results.memories)} memories")
print(f"Found {len(results.related_nodes)} related nodes")
print(f"Found {len(results.related_edges)} related edges")

# Access results
for memory in results.memories:
    similarity = results.similarity_scores[memory.id]
    print(f"[{similarity:.3f}] {memory.content}")

for node in results.related_nodes:
    print(f"Node: {node.name} ({node.node_type})")
```

## Core Concepts

### 1. Memories (RAG)

Memories are text documents with embeddings stored in PostgreSQL. They support:
- Vector similarity search
- Metadata filtering
- Batch operations

```python
# Add single memory
memory = llm.add_memory("Your text here", metadata={"key": "value"})

# Batch add
memories = llm.add_memories_batch([
    ("Text 1", {"category": "tech"}),
    ("Text 2", {"category": "science"}),
])

# Search with filters
results = llm.search_memories(
    query="machine learning",
    limit=10,
    similarity_threshold=0.7,
    metadata_filter={"category": "tech"}
)
```

### 2. Knowledge Graph

The knowledge graph consists of **nodes** (entities/concepts) and **edges** (relationships):

```python
# Create nodes
node1 = llm.add_node(
    name="TensorFlow",
    node_type="framework",
    properties={"language": "Python"}
)

node2 = llm.add_node(
    name="Machine Learning",
    node_type="field"
)

# Create relationship
edge = llm.add_edge(
    source_id=node1.id,
    target_id=node2.id,
    relation_type="used_for",
    weight=0.9
)

# Traverse graph
result = llm.graph.traverse(
    start_node_ids=[node1.id],
    max_depth=2,
    relation_filter=["used_for", "part_of"]
)
```

### 3. Combined Retrieval

The `retrieve_memories()` method combines RAG and graph traversal:

```python
results = llm.retrieve_memories(
    query="deep learning frameworks",
    rag_limit=10,              # Max RAG results
    similarity_threshold=0.7,   # Min similarity
    graph_depth=2,              # Graph traversal depth
    include_graph=True,         # Include graph results
    relation_filter=["uses", "part_of"]  # Filter edge types
)

# Results contain:
# - results.memories: List[Memory] - Similar documents from RAG
# - results.related_nodes: List[MemoryNode] - Related graph nodes
# - results.related_edges: List[MemoryEdge] - Graph relationships
# - results.similarity_scores: Dict[str, float] - Similarity scores
```

## Embedding Providers

### OpenAI

```python
from llmemory.embeddings import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    api_key="your_key",
    model="text-embedding-3-small"  # or "text-embedding-3-large"
)

llm = LLMemory(..., embedding_provider=embeddings)
```

### Custom Embeddings

```python
from llmemory.embeddings import CustomEmbeddings

def my_embed_function(text: str) -> list[float]:
    # Your embedding logic here
    return [0.1, 0.2, 0.3, ...]  # Must return list of floats

embeddings = CustomEmbeddings(
    embed_fn=my_embed_function,
    dimension=768  # Your embedding dimension
)

llm = LLMemory(..., embedding_provider=embeddings, embedding_dim=768)
```

### Anthropic/Voyage AI

```python
from llmemory.embeddings import AnthropicEmbeddings

embeddings = AnthropicEmbeddings(
    api_key="your_voyage_key",
    model="voyage-2"
)
```

## Database Schema

The library creates three main tables:

1. **memories**: Stores documents with embeddings
   - `id`: UUID primary key
   - `content`: Text content
   - `metadata`: JSONB metadata
   - `embedding`: Vector embedding
   - `created_at`, `updated_at`: Timestamps

2. **nodes**: Knowledge graph nodes
   - `id`: UUID primary key
   - `name`: Node name
   - `node_type`: Type/category
   - `properties`: JSONB properties
   - `memory_id`: Optional link to memory
   - `created_at`: Timestamp

3. **edges**: Knowledge graph relationships
   - `id`: UUID primary key
   - `source_id`, `target_id`: Node references
   - `relation_type`: Relationship type
   - `properties`: JSONB properties
   - `weight`: Edge weight (float)
   - `created_at`: Timestamp

## Examples

See the `examples/` directory for more:

- `basic_usage.py`: Complete introduction
- `advanced_usage.py`: Batch operations, complex queries, graph traversal

Run examples:

```bash
python examples/basic_usage.py
python examples/advanced_usage.py
```

## API Reference

### LLMemory

Main client class.

**Methods:**

- `initialize(drop_existing=False)`: Initialize database schema
- `add_memory(content, metadata=None, memory_id=None)`: Add a memory
- `add_memories_batch(memories)`: Batch add memories
- `search_memories(query, limit=10, similarity_threshold=None, metadata_filter=None)`: Search memories
- `get_memory(memory_id)`: Get memory by ID
- `delete_memory(memory_id)`: Delete memory
- `add_node(name, node_type, properties=None, memory_id=None, node_id=None)`: Add graph node
- `add_edge(source_id, target_id, relation_type, properties=None, weight=1.0, edge_id=None)`: Add graph edge
- `get_node(node_id)`: Get node by ID
- `get_nodes_by_memory(memory_id)`: Get nodes linked to memory
- `get_edges(source_id=None, target_id=None)`: Get edges
- `delete_node(node_id)`: Delete node
- `delete_edge(edge_id)`: Delete edge
- `retrieve_memories(query, rag_limit=10, similarity_threshold=None, graph_depth=2, include_graph=True, relation_filter=None)`: Combined retrieval

### Models

- `Memory`: Memory document with content and embedding
- `MemoryNode`: Graph node with type and properties
- `MemoryEdge`: Graph edge with relation type and weight
- `RetrievalResult`: Combined result from `retrieve_memories()`

## Testing

```bash
# Install dev dependencies
pip install llmemory[dev]

# Run tests
pytest tests/

# With coverage
pytest --cov=llmemory tests/
```

## Configuration

Connection via parameters:

```python
llm = LLMemory(
    host="localhost",
    port=5432,
    database="llmemory",
    user="postgres",
    password="password",
    embedding_dim=1536
)
```

Or via connection string:

```python
llm = LLMemory(
    connection_string="postgresql://user:pass@localhost:5432/llmemory",
    embedding_dim=1536
)
```

## Use Cases

- **Chatbot Memory**: Store conversation history with semantic search and context graphs
- **Document QA**: Combine document retrieval with knowledge graphs for better context
- **Personal Knowledge Base**: Build interconnected notes with automatic relationship discovery
- **Research Assistant**: Link papers, concepts, and findings in a queryable graph
- **Code Documentation**: Store code snippets with relationships to concepts and APIs

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License - see LICENSE file for details.

## Roadmap

- [ ] Async support (asyncpg)
- [ ] Advanced graph algorithms (PageRank, community detection)
- [ ] Automatic entity extraction and relationship discovery
- [ ] Vector index optimization for large datasets
- [ ] Graph visualization tools
- [ ] More embedding provider integrations
- [ ] Streaming retrieval for large result sets

## Acknowledgments

Built with:
- [PostgreSQL](https://www.postgresql.org/)
- [pgvector](https://github.com/pgvector/pgvector)
- [psycopg3](https://www.psycopg.org/psycopg3/)
- [Pydantic](https://pydantic.dev/)
