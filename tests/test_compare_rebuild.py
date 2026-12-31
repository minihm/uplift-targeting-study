"""The rebuild comparison, on tiny made-up tables."""

import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "compare_rebuild", Path(__file__).resolve().parent.parent / "scripts" / "compare_rebuild.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)


def table(low=-2.0, estimate=-1.0):
    return pd.DataFrame({"kind": ["minus likelihood", "gain per 1,000"], "measure": ["adjusted"] * 2,
                         "outcome": ["visit"] * 2, "ranking": ["T-learner"] * 2, "fraction": [0.3, 0.3],
                         "estimate": [estimate, 20.0], "low": [low, 18.0], "high": [0.5, 22.0],
                         "resamples above 0": [0.1, float("nan")]})


def test_identical_tables_have_no_difference():
    r = cr.compare_tables(table(), table())
    assert r["rows line up"] and r["rows matched"] == 2
    assert all(r[f"largest difference, {c}"] == 0 for c in cr.NUM)


def test_difference_is_reported():
    r = cr.compare_tables(table(), table(estimate=-1.25))
    assert r["rows line up"]
    assert r["largest difference, estimate"] == 0.25
    assert r["largest difference, low"] == 0


def test_missing_row_is_caught():
    r = cr.compare_tables(table(), table().iloc[:1])
    assert not r["rows line up"]


def test_decision_follows_the_lower_end():
    assert cr.decision(table(low=-2.0)) == "uplift did not win"
    assert cr.decision(table(low=0.1)) == "uplift wins"


def test_main_reports_a_changed_decision(tmp_path):
    for root, t in (("a", table()), ("b", table(low=0.1))):
        (tmp_path / root / "results").mkdir(parents=True)
        for name in ("validation", "test"):
            t.to_csv(tmp_path / root / "results" / f"{name}_results.csv", index=False)
    assert cr.main(tmp_path / "a", tmp_path / "a") == 0
    assert cr.main(tmp_path / "a", tmp_path / "b") == 1
