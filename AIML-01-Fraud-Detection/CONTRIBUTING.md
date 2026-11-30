# Contributing to Sentinel Fraud Detection

Thank you for your interest in contributing to Sentinel.

## Development Workflow

1. Fork and clone the repository.
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
3. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. Verify tests pass and run linter:
   ```bash
   ruff check .
   pytest -q
   ```
5. Submit a pull request describing the changes and test results.
