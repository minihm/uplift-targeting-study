"""Train / validation / test split that keeps identical feature rows on the same side."""

import numpy as np
import pandas as pd

FEATURES = [f"f{i}" for i in range(12)]
HASH_KEY = "criteo-uplift-01"  # 16 characters, fixes the split like a seed


def assign_split(df: pd.DataFrame, train: float = 0.6, validation: float = 0.2) -> pd.Series:
    """Label each row 'train', 'validation' or 'test' from a hash of its feature values.

    Rows with identical f0..f11 get the same hash, so they always land in the same part.
    The rest of the share goes to test.
    """
    bucket = pd.util.hash_pandas_object(df[FEATURES], index=False, hash_key=HASH_KEY).to_numpy() % 10_000
    labels = np.where(bucket < train * 10_000, "train",
                      np.where(bucket < (train + validation) * 10_000, "validation", "test"))
    return pd.Series(labels, index=df.index, name="split")
