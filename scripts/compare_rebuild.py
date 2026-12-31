"""Compare a rebuild with the published results. It reads both and writes nothing.

Usage:  uv run python scripts/compare_rebuild.py PUBLISHED_ROOT REBUILD_ROOT
Prints, for the validation and test tables, whether the rows line up and the largest absolute
difference in each number, then whether the main result's decision and the model checksums are the same.
Exit code 1 if a table is missing, its rows do not line up, or the decision on the main measure differs.
Small numeric differences are possible on another machine and are reported, not judged.
"""

import json
import sys
from pathlib import Path

import pandas as pd

KEY = ["kind", "measure", "outcome", "ranking", "fraction"]
NUM = ["estimate", "low", "high", "resamples above 0"]


def compare_tables(published: pd.DataFrame, rebuilt: pd.DataFrame) -> dict:
    """Rows matched on KEY, and the largest absolute difference in each numeric column."""
    j = published.merge(rebuilt, on=KEY, how="outer", suffixes=("", "_rebuilt"), indicator=True)
    both = j[j._merge == "both"]
    out = {"rows published": len(published), "rows rebuilt": len(rebuilt), "rows matched": len(both),
           "rows line up": len(both) == len(published) == len(rebuilt)}
    for c in NUM:
        d = (both[c] - both[c + "_rebuilt"]).abs()
        out[f"largest difference, {c}"] = float(d.max()) if d.notna().any() else 0.0
    return out


def main_interval(results: pd.DataFrame) -> pd.Series:
    q = results[(results.kind == "minus likelihood") & (results.measure == "adjusted") & (results.outcome == "visit")
                & (results.ranking == "T-learner") & (results.fraction == 0.3)]
    assert len(q) == 1
    return q.iloc[0]


def decision(results: pd.DataFrame) -> str:
    """The rule in PLAN.md on the main measure."""
    return "uplift wins" if main_interval(results).low > 0 else "uplift did not win"


def main(published_root: str, rebuild_root: str) -> int:
    pub, new = Path(published_root), Path(rebuild_root)
    ok = True
    for name in ("validation", "test"):
        a, b = pub / "results" / f"{name}_results.csv", new / "results" / f"{name}_results.csv"
        if not (a.exists() and b.exists()):
            print(f"{name}: missing {a if not a.exists() else b}")
            ok = False
            continue
        a, b = pd.read_csv(a), pd.read_csv(b)
        print(f"== {name}")
        for k, v in compare_tables(a, b).items():
            print(f"   {k}: {v:.3g}" if isinstance(v, float) else f"   {k}: {v}")
            ok &= v is not False
        ra, rb = main_interval(a), main_interval(b)
        same = decision(a) == decision(b)
        print(f"   main measure, published: {ra.estimate:+.2f} ({ra.low:+.2f} to {ra.high:+.2f}), {decision(a)}")
        print(f"   main measure, rebuilt:   {rb.estimate:+.2f} ({rb.low:+.2f} to {rb.high:+.2f}), {decision(b)}")
        print(f"   same decision: {same}")
        ok &= same
    sums = [p / "results" / "model_checksums.json" for p in (pub, new)]
    if all(s.exists() for s in sums):
        a, b = (json.loads(s.read_text()) for s in sums)
        print("== model files identical to the published ones:", {f: a[f] == b.get(f) for f in a})
    else:
        print("== model checksums: a record is missing")
    print("rebuild matches in rows and decision" if ok else "REBUILD DIFFERS: see above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
