"""Adjusted (AIPW) per-person values, cross-fitted inside one evaluation set.

The models here are fitted only on the set being evaluated (5 folds, identical
feature rows kept in the same fold). They never use the ranking models or train data.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.split import FEATURES

FOLD_KEY = "criteo-folds-001"  # 16 characters; independent of the split's hash key
AIPW_PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=500,
                   n_estimators=300, verbose=-1, n_jobs=8)


def group_folds(df: pd.DataFrame, k: int = 5) -> np.ndarray:
    """Fold number 0..k-1 for each row, from a hash of f0..f11 (identical rows share a fold)."""
    return pd.util.hash_pandas_object(df[FEATURES], index=False, hash_key=FOLD_KEY).to_numpy() % k


def cross_fit_aipw(df: pd.DataFrame, outcomes: list[str], k: int = 5, clip: float = 0.01) -> pd.DataFrame:
    """AIPW value per person for each outcome, plus the predicted treatment probability.

    For a person with features x, treatment t and outcome y:
        adj = mu1(x) - mu0(x) + t * (y - mu1(x)) / e(x) - (1 - t) * (y - mu0(x)) / (1 - e(x))
    where e is P(treated | x) and mu1, mu0 are P(y = 1 | x) among treated and control.
    Each fold is scored by models fitted on the other folds of the same set.
    The mean of adj over any group estimates the treatment effect in that group.
    Also returns control_<outcome> = mu0(x) + (1 - t) * (y - mu0(x)) / (1 - e(x)), whose group
    mean estimates the outcome rate without treatment (so adj + control is the rate with it).
    e is clipped to [clip, 1 - clip]; the returned 'propensity' column is before clipping.
    """
    folds = group_folds(df, k)
    X, t = df[FEATURES], df.treatment.to_numpy()
    e = np.empty(len(df))
    adj = {o: np.empty(len(df)) for o in outcomes}
    base = {o: np.empty(len(df)) for o in outcomes}
    for f in range(k):
        fit, pred = folds != f, folds == f
        e[pred] = lgb.LGBMClassifier(**AIPW_PARAMS).fit(X[fit], t[fit]).predict_proba(X[pred])[:, 1]
        ec, tp = np.clip(e[pred], clip, 1 - clip), t[pred]
        for o in outcomes:
            y = df[o].to_numpy()
            mu = {a: lgb.LGBMClassifier(**AIPW_PARAMS).fit(X[fit & (t == a)], y[fit & (t == a)])
                        .predict_proba(X[pred])[:, 1] for a in (0, 1)}
            yp = y[pred]
            base[o][pred] = mu[0] + (1 - tp) * (yp - mu[0]) / (1 - ec)
            adj[o][pred] = mu[1] + tp * (yp - mu[1]) / ec - base[o][pred]
    out = pd.DataFrame({f"adj_{o}": adj[o] for o in outcomes}
                       | {f"control_{o}": base[o] for o in outcomes}, index=df.index)
    out["propensity"] = e
    return out
