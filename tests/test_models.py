import numpy as np
import pandas as pd

from src.models import MODEL_FILES, fit_dr_learner, fit_models, score, score_saved
from src.split import FEATURES


def toy(n=12_000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 12)), columns=FEATURES)
    df["treatment"] = (rng.random(n) < 0.85).astype(int)
    p = 1 / (1 + np.exp(-(df.f0 - 1 + 0.8 * df.treatment * (df.f1 > 0))))
    df["visit"] = (rng.random(n) < p).astype(int)
    return df


def test_saved_models_score_the_same_as_the_fitted_ones(tmp_path):
    df = toy()
    models = fit_models(df, "visit")
    dr, aipw = fit_dr_learner(df, "visit")
    assert len(aipw) == len(df) and np.isfinite(aipw.adj_visit).all()
    for name, m in (models | {"dr": dr}).items():
        m.booster_.save_model(str(tmp_path / MODEL_FILES[name]))
    saved, live = score_saved(df, tmp_path), score(models, df)
    assert np.allclose(saved.uplift_score, live.uplift_score)
    assert np.allclose(saved.visit_score, live.visit_score)
    assert np.allclose(saved.dr_score, dr.predict(df[FEATURES]))
    assert list(saved.index) == list(df.index)
