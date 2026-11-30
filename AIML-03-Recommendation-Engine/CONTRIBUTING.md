# Contributing to Two-Stage Recommender

Thank you for contributing to the Two-Stage Recommendation Engine reference implementation.

## Development Setup

1. Fork and clone the repository.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
   pip install -r requirements-dev.txt
   pip install -r requirements-test.txt
   pip install -e .
   ```
3. Run the test suite:
   ```bash
   pytest -q -o pythonpath="." tests/ --ignore=tests/e2e
   ```
4. Verify code formatting and linting:
   ```bash
   ruff check .
   ```
5. Commit with conventional commit messages (`feat: ...`, `fix: ...`, `docs: ...`, `test: ...`).
