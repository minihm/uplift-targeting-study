"""Setup only: convert the raw Criteo uplift CSV to parquet and draw a fixed sample.

Reads  data/raw/criteo-research-uplift-v2.1.csv.gz
Writes data/criteo_uplift_v2.1.parquet          (all rows)
       data/criteo_uplift_v2.1_sample_1m.parquet (1,000,000 rows, seed 42, no replacement)

Prints only the row count and the column names and types. It computes no statistics.
Run from the repo root:  uv run python scripts/prepare_data.py
"""

from pathlib import Path

import pyarrow.csv as pv
import pyarrow.parquet as pq

SEED = 42
SAMPLE_ROWS = 1_000_000

root = Path(__file__).resolve().parent.parent
raw = root / "data" / "raw" / "criteo-research-uplift-v2.1.csv.gz"
full_out = root / "data" / "criteo_uplift_v2.1.parquet"
sample_out = root / "data" / "criteo_uplift_v2.1_sample_1m.parquet"

table = pv.read_csv(raw)
pq.write_table(table, full_out)

df = table.to_pandas()
sample = df.sample(n=SAMPLE_ROWS, random_state=SEED, replace=False)
sample.to_parquet(sample_out, index=False)

print("rows (full):", table.num_rows)
print("rows (sample):", len(sample))
print("columns:")
for field in table.schema:
    print(f"  {field.name}: {field.type}")
