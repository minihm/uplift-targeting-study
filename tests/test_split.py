import numpy as np
import pandas as pd

from src.split import FEATURES, assign_split


def make_rows(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, 12)), columns=FEATURES)


def test_identical_feature_rows_share_a_split():
    df = make_rows(1000)
    df = pd.concat([df, df.iloc[:200]], ignore_index=True)  # 200 exact copies
    split = assign_split(df)
    assert (split.iloc[:200].to_numpy() == split.iloc[1000:].to_numpy()).all()


def test_labels_ignore_other_columns():
    df = make_rows(500)
    a = assign_split(df)
    b = assign_split(df.assign(treatment=1, visit=0))
    assert a.equals(b)


def test_shares_are_close_to_60_20_20():
    shares = assign_split(make_rows(50_000)).value_counts(normalize=True)
    assert abs(shares["train"] - 0.6) < 0.01
    assert abs(shares["validation"] - 0.2) < 0.01
    assert abs(shares["test"] - 0.2) < 0.01


def test_split_is_repeatable():
    df = make_rows(1000)
    assert assign_split(df).equals(assign_split(df.copy()))
