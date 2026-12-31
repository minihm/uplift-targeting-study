"""The two ranking models: an uplift T-learner and a likelihood-to-visit model. Fitted on train only."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.split import FEATURES

ES_KEY = "criteo-es-slice1"  # 16 characters; picks the early-stopping slice inside train
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=500,
              n_estimators=2000, verbose=-1, n_jobs=8)


def early_stopping_slice(df: pd.DataFrame, share: float = 0.1) -> np.ndarray:
    """True for about `share` of rows (identical feature rows together), used only to stop boosting."""
    h = pd.util.hash_pandas_object(df[FEATURES], index=False, hash_key=ES_KEY).to_numpy() % 10_000
    return h < share * 10_000


def fit_classifier(df: pd.DataFrame, target: str) -> lgb.LGBMClassifier:
    """LightGBM on f0..f11, early-stopped on log loss over a 10% slice of the same rows."""
    es = early_stopping_slice(df)
    fit, stop = df[~es], df[es]
    return lgb.LGBMClassifier(**PARAMS).fit(
        fit[FEATURES], fit[target], eval_X=stop[FEATURES], eval_y=stop[target], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)])


def fit_models(train: pd.DataFrame, target: str = "visit") -> dict:
    """T-learner (one model per arm) and a likelihood model on all train users (treatment not used)."""
    return {"treated": fit_classifier(train[train.treatment == 1], target),
            "control": fit_classifier(train[train.treatment == 0], target),
            "likelihood": fit_classifier(train, target)}


def score(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    """uplift_score = P(visit | treated) - P(visit | control); visit_score = P(visit)."""
    p = {k: m.predict_proba(df[FEATURES])[:, 1] for k, m in models.items()}
    return pd.DataFrame({"uplift_score": p["treated"] - p["control"], "visit_score": p["likelihood"]}, index=df.index)
