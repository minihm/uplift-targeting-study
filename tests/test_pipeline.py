import numpy as np
import pandas as pd
import pytest

from src.bootstrap import all_gains, bootstrap_gains
from src.pipeline import FRACTIONS, OUTCOMES, RANKINGS, main_row, results_table, share_captured, show, verdict


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({r: rng.normal(size=n) for r in RANKINGS})
    df["treatment"] = rng.integers(0, 2, n)
    for o in OUTCOMES:
        df[o] = rng.integers(0, 2, n)
        df[f"adj_{o}"] = rng.normal(0.05, 1, n)
    df["group"] = np.unique(rng.integers(0, 250, n), return_inverse=True)[1]
    return df


def test_share_is_top_sum_over_total_sum():
    df = toy()
    point = all_gains(df, RANKINGS, FRACTIONS, OUTCOMES, everyone=True)
    for r in RANKINGS:
        for f in FRACTIONS:
            # distinct scores, so the top group is just the k highest scores
            top = df.nlargest(round(f * len(df)), r)
            assert share_captured(point, r, f) == pytest.approx(top.adj_visit.sum() / df.adj_visit.sum())


def test_share_of_everyone_is_one():
    df = toy()
    point = all_gains(df, ["uplift_score"], [1.0], ["visit"], everyone=True)
    assert share_captured(point, "uplift_score", 1.0) == pytest.approx(1)


def test_results_table_matches_direct_calculation():
    df = toy()
    point = all_gains(df, RANKINGS, FRACTIONS, OUTCOMES, everyone=True)
    boot = bootstrap_gains(df, df.group.to_numpy(), RANKINGS, FRACTIONS, OUTCOMES, n_resamples=20, workers=2, everyone=True)
    boot.columns = point.index
    res = results_table(point, boot)
    # 4 rankings and 2 differences for each of 2 measures, 2 outcomes, 3 fractions, then 12 shares
    assert len(res) == 2 * 2 * 3 * (4 + 2) + 12
    main = main_row(res)
    d = boot["adjusted", "visit", "uplift_score", 0.3] - boot["adjusted", "visit", "visit_score", 0.3]
    assert main.estimate == pytest.approx(point["adjusted", "visit", "uplift_score", 0.3] - point["adjusted", "visit", "visit_score", 0.3])
    assert (main.low, main.high) == pytest.approx(tuple(np.percentile(d, [2.5, 97.5])))
    assert ("Uplift wins" in verdict(res)) == (main.low > 0)
    assert show(res, "gain per 1,000").shape == (3, 4)
    assert show(res, "minus likelihood").shape == (3, 2)


def test_verdict_follows_the_rule():
    base = dict(kind="minus likelihood", measure="adjusted", outcome="visit", ranking="T-learner", fraction=0.3)
    win = pd.DataFrame([base | dict(estimate=1.0, low=0.1, high=2.0)])
    straddle = pd.DataFrame([base | dict(estimate=1.0, low=-0.1, high=2.0)])
    below = pd.DataFrame([base | dict(estimate=-1.0, low=-2.0, high=-0.1)])
    assert "Uplift wins" in verdict(win)
    assert "did not win" in verdict(straddle) and "did not win" in verdict(below)
