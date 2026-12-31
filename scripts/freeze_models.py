"""Record the SHA-256 of the model files in results/model_checksums.json.

Notebooks 06 and 08 check the model files against this record before they run.
Run from the repo root, after notebook 05:  uv run python scripts/freeze_models.py
"""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from src.pipeline import model_checksums  # noqa: E402

sums = model_checksums(root / "data")
(root / "results" / "model_checksums.json").write_text(json.dumps(sums, indent=1) + "\n")
print(sums)
