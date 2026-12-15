#!/bin/bash
set -euo pipefail

# Install uv if not present
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Initialize project if needed
if [ ! -f pyproject.toml ]; then
    uv init
fi

# Create venv and install the Mojo nightly the code targets (MAX 27.1 →
# Mojo 1.4.0). Pinned so every host benchmarks the same compiler: bump the pin
# together with a port and an old-vs-new benchmark of built binaries.
uv venv
source .venv/bin/activate
uv pip install "modular==27.1.0.dev2026121305" --index https://whl.modular.com/nightly/simple/ --prerelease allow

# Install Python benchmark, Z3 verification, and test dependencies so
# `bench/sota.py` and `pytest tests/test_solver.py` work out of the box.
uv pip install numpy scipy mkl z3-solver pytest

echo ""
echo "Setup complete! To get started:"
echo "  source .venv/bin/activate"
echo "  mojo -I . examples/demo.mojo"
echo "  python bench/sota.py   # NumPy / SciPy / MKL benchmarks"
