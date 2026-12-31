"""Grouped bootstrap for the gains in src/evaluate.py (PLAN.md).

Each resample draws groups of identical feature rows with replacement, then recomputes
every gain with simple_gain and adjusted_gain, so the ranking is redone each time.
The model scores and the adjusted values stay fixed.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.evaluate import adjusted_gain, simple_gain

BOOT_SEED = 2026
_data = {}  # filled once in each worker process


def resample_rows(groups: np.ndarray, b: int, seed: int = BOOT_SEED) -> np.ndarray:
    """Row positions for resample number b: as many groups as there are, drawn with replacement.

    `groups` holds a group number 0..G-1 for each row. A group drawn twice has all its rows twice.
    """
    n_groups = groups.max() + 1
    draws = np.random.default_rng([seed, b]).integers(0, n_groups, n_groups)
    times_drawn = np.bincount(draws, minlength=n_groups)
    return np.repeat(np.arange(len(groups)), times_drawn[groups])


def all_gains(df: pd.DataFrame, rankings: list[str], fractions: list[float], outcomes: list[str],
              everyone: bool = False) -> pd.Series:
    """Every gain in the plan for one set of rows, indexed by (measure, outcome, ranking, fraction).

    With everyone=True it also returns the adjusted gain over all rows for each outcome
    (ranking "everyone", fraction 1.0) and the number of rows (measure "rows"), which the
    shares of all extra visits need.
    """
    out = {}
    for r in rankings:
        score = df[r].to_numpy()
        for o in outcomes:
            for f in fractions:
                out["adjusted", o, r, f] = adjusted_gain(score, df[f"adj_{o}"].to_numpy(), f)
                out["simple", o, r, f] = simple_gain(score, df.treatment.to_numpy(), df[o].to_numpy(), f)
    if everyone:
        for o in outcomes:
            out["adjusted", o, "everyone", 1.0] = adjusted_gain(df[rankings[0]].to_numpy(), df[f"adj_{o}"].to_numpy(), 1.0)
        out["rows", "-", "-", 1.0] = float(len(df))
    return pd.Series(out).rename_axis(["measure", "outcome", "ranking", "fraction"])


def _start(df, groups, args):
    _data.update(df=df, groups=groups, args=args)


def _one(b):
    rows = resample_rows(_data["groups"], b)
    return all_gains(_data["df"].iloc[rows], *_data["args"])


def bootstrap_gains(df, groups, rankings, fractions, outcomes, n_resamples=1000, workers=8, everyone=False) -> pd.DataFrame:
    """One row per resample, one column per gain. Resample b always uses seed [BOOT_SEED, b]."""
    with ProcessPoolExecutor(workers, initializer=_start,
                             initargs=(df, np.asarray(groups), (rankings, fractions, outcomes, everyone))) as pool:
        return pd.DataFrame(list(pool.map(_one, range(n_resamples), chunksize=4)))


def interval(values, low=2.5, high=97.5):
    """Percentile interval (PLAN.md)."""
    return np.percentile(values, [low, high])
