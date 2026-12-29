#!/usr/bin/env bash
# Run the full CBIS-DDSM pipeline (Author: Shaiza Asghar)
# Usage: bash scripts/run_all.sh [config]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${1:-configs/local.yaml}"
if [[ "$CONFIG" != /* && -f "$CONFIG" ]]; then
  CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
fi
cd "$ROOT"
PYTHON="${PYTHON:-python}"

"$PYTHON" -m src.data.audit_and_split --config "$CONFIG"
"$PYTHON" -m src.data.precache --config "$CONFIG" --workers 2
"$PYTHON" -m src.train --config "$CONFIG" --models A B C D --strategy erm --skip-existing
"$PYTHON" -m src.train --config "$CONFIG" --models C D --strategy group_reweight --skip-existing
"$PYTHON" -m src.train --config "$CONFIG" --models C D --strategy grl --skip-existing
"$PYTHON" -m src.eval.metrics --config "$CONFIG"
"$PYTHON" -m src.eval.probe --config "$CONFIG"
"$PYTHON" -m src.xai.explainability --config "$CONFIG" --seed 42
"$PYTHON" -m src.xai.counterfactuals --config "$CONFIG" --seed 42
"$PYTHON" -m src.eval.ablation --config "$CONFIG"
"$PYTHON" -m src.eval.plots --config "$CONFIG" --seed 42
