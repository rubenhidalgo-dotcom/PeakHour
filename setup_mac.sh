#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3.12 peakhour.py --setup
.venv/bin/python -m pip install ipykernel jupyterlab
echo "Choose .venv/bin/python in VS Code or launch .venv/bin/jupyter lab PeakHour.ipynb"
