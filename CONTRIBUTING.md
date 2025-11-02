# Contributing to LLMemory

Thank you for your interest in contributing to LLMemory!

## Development Setup

1. Clone the repository:
```bash
git clone https://github.com/nicolasleao/llmemory.git
cd llmemory
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install development dependencies:
```bash
pip install -e ".[dev]"
```

4. Set up PostgreSQL with pgvector:
```bash
# Install PostgreSQL and pgvector (see README.md for details)

# Create test database
createdb llmemory_test

# Enable pgvector extension
psql llmemory_test -c "CREATE EXTENSION vector;"
```

5. Set up environment variables (optional):
```bash
export DB_HOST=localhost
export DB_PORT=5432
export DB_NAME=llmemory_test
export DB_USER=postgres
export DB_PASSWORD=postgres
```

## Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=llmemory tests/

# Run specific test file
pytest tests/test_models.py
```

## Code Style

We use:
- **Black** for code formatting
- **Ruff** for linting
- **MyPy** for type checking

Format your code before committing:

```bash
# Format code
black llmemory/ tests/ examples/

# Lint
ruff check llmemory/ tests/ examples/

# Type check
mypy llmemory/
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Format and lint your code
7. Commit your changes (`git commit -m 'Add amazing feature'`)
8. Push to your branch (`git push origin feature/amazing-feature`)
9. Open a Pull Request

## Guidelines

- Write clear, descriptive commit messages
- Add docstrings to all public functions and classes
- Include type hints for function parameters and return values
- Write tests for new functionality
- Update documentation (README, examples) as needed
- Keep PRs focused on a single feature or fix

## Questions?

Feel free to open an issue for any questions or discussions!
