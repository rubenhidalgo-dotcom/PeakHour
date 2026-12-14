#!/usr/bin/env bash
# Only a newly created GitHub Codespace needs the automatic review run.
set -euo pipefail
if [[ "${CODESPACES:-}" != "true" ]]; then
    exit 0
fi

cd "$(dirname "$0")/.."
mkdir -p results
python3.12 -u peakhour.py 2>&1 | tee results/launch.log
