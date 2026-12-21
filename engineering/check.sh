#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 -m venv "$work/env"
source "$work/env/bin/activate"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pytest
python -m pytest -q
python bench.py --streams 16 --seconds 5
