import numpy as np
import pandas as pd

from src.bootstrap import all_gains, bootstrap_gains, resample_rows

GROUPS = np.array([0, 0, 1, 2, 2, 2, 3])


def test_resample_keeps_groups_whole():
    for b in range(20):
        times = np.bincount(resample_rows(GROUPS, b), minlength=len(GROUPS))
        for g in range(4):
            assert len(set(times[GROUPS == g])) == 1  # every row of a group is drawn equally often
        assert times[[0, 2, 3, 6]].sum() == 4  # 4 groups drawn in total


def test_resample_is_repeatable_and_varies():
    assert (resample_rows(GROUPS, 5) == resample_rows(GROUPS, 5)).all()
    assert len({tuple(resample_rows(GROUPS, b)) for b in range(20)}) > 1


def test_bootstrap_matches_doing_it_by_hand():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"s": rng.normal(size=n), "treatment": rng.integers(0, 2, n), "visit": rng.integers(0, 2, n),
                       "adj_visit": rng.normal(size=n)})
    groups = rng.integers(0, 150, n)
    groups = np.unique(groups, return_inverse=True)[1]
    boot = bootstrap_gains(df, groups, ["s"], [0.3, 0.5], ["visit"], n_resamples=3, workers=2)
    assert boot.shape == (3, 4)
    by_hand = all_gains(df.iloc[resample_rows(groups, 2)], ["s"], [0.3, 0.5], ["visit"])
    assert np.allclose(boot.iloc[2].to_numpy(), by_hand.to_numpy())
