import numpy as np
import pandas as pd

from src.adjust import group_folds
from src.split import FEATURES


def test_identical_rows_share_a_fold():
    df = pd.DataFrame(np.random.default_rng(1).normal(size=(1000, 12)), columns=FEATURES)
    df = pd.concat([df, df.iloc[:100]], ignore_index=True)
    folds = group_folds(df)
    assert (folds[:100] == folds[1000:]).all()


def test_five_folds_of_similar_size():
    df = pd.DataFrame(np.random.default_rng(2).normal(size=(50_000, 12)), columns=FEATURES)
    shares = np.bincount(group_folds(df), minlength=5) / len(df)
    assert set(np.unique(group_folds(df))) == {0, 1, 2, 3, 4}
    assert np.all(np.abs(shares - 0.2) < 0.01)
