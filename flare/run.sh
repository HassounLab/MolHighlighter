#!/usr/bin/env bash
# Example: run from the `flare/` directory.
#   conda activate flare
#   python train.py
#   python test.py --checkpoint_choice val
#
# Optional overrides:
#   export FLARE_PARAMS=/path/to/params.yaml
#   export CANDIDATES_JSON="$PWD/../data/MassSpecGym_retrieval_candidates_formula.json"
#   python test.py --candidates_pth "${CANDIDATES_JSON}"

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export FLARE_REPO_ROOT="${FLARE_REPO_ROOT:-$REPO_ROOT}"

# python train.py
# python test.py --checkpoint_choice val
