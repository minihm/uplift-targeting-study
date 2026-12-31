#!/usr/bin/env bash
# Rebuild everything from the raw download: parquet files, models, all 8 notebooks and the figures.
# Takes a few hours on a laptop and overwrites the saved results and notebook outputs.
#   bash scripts/rebuild_all.sh           run everything
#   bash scripts/rebuild_all.sh --check   only check the raw file and list the steps
set -euo pipefail
cd "$(dirname "$0")/.."

RAW=data/raw/criteo-research-uplift-v2.1.csv.gz
SHA=2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc
URL=https://huggingface.co/datasets/criteo/criteo-uplift/resolve/2424920019e49d52d72c13ac1143ec5d53af276b/criteo-research-uplift-v2.1.csv.gz

if [ ! -f "$RAW" ]; then
  echo "Missing $RAW. Download it from $URL (license CC BY-NC-SA 4.0) and put it there."
  exit 1
fi
uv sync --frozen
uv run python - "$RAW" "$SHA" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)
assert h.hexdigest() == sys.argv[2], "the raw file's SHA-256 does not match the one in PLAN.md's source"
print("raw file checksum OK")
PY

CHECK=0
if [ "${1:-}" = "--check" ]; then CHECK=1; fi
run() { echo "+ $*"; if [ "$CHECK" = 0 ]; then "$@"; fi; }
notebook() { run uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$1"; }

run uv run python scripts/prepare_data.py
run rm -f data/val_bootstrap.parquet            # notebook 04 would otherwise reuse saved resamples
notebook 01_experiment_check.ipynb
notebook 02_imbalance_check.ipynb
notebook 03_train_models.ipynb
notebook 04_validation_evaluation.ipynb
notebook 05_dr_learner.ipynb
run uv run python scripts/freeze_models.py      # records the model checksums that notebooks 06 and 08 check
notebook 06_validation_with_challenger.ipynb
notebook 07_why_tlearner_falls_behind.ipynb
notebook 08_test_evaluation.ipynb
run uv run python scripts/make_figures.py
echo "done"
