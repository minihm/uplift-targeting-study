"""The whole evaluation in PLAN.md for one part of the split ("validation" or "test").

The same code runs on both parts, so the validation run is a full rehearsal of the test run.
Everything fitted here (the AIPW models) is fitted inside the part being evaluated.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.adjust import cross_fit_aipw
from src.bootstrap import all_gains, bootstrap_gains, interval
from src.models import score_saved
from src.split import FEATURES, assign_split

RANKINGS = ["uplift_score", "dr_score", "visit_score", "random_score"]
NAMES = {"uplift_score": "T-learner", "dr_score": "DR-learner", "visit_score": "likelihood to visit",
         "random_score": "random order"}
UPLIFT_MODELS = ["uplift_score", "dr_score"]
FRACTIONS = [0.1, 0.3, 0.5]
OUTCOMES = ["visit", "conversion"]
RANDOM_SEED = 2026


def prepare(name: str, data_dir="../data") -> pd.DataFrame:
    """Scores from the frozen models, adjusted values cross-fitted inside this part, random order, groups."""
    data_dir = Path(data_dir)
    full = pd.read_parquet(data_dir / "criteo_uplift_v2.1.parquet")
    part = full[assign_split(full) == name]
    del full
    df = part[["treatment"] + OUTCOMES].join(score_saved(part, data_dir / "models"))
    df["random_score"] = np.random.default_rng(RANDOM_SEED).random(len(df))
    df = df.join(cross_fit_aipw(part, OUTCOMES)[[f"adj_{o}" for o in OUTCOMES] + ["propensity"]])
    df["group"] = part.groupby(FEATURES, sort=False).ngroup().to_numpy()
    df = df.reset_index(drop=True)
    df.to_parquet(data_dir / f"{name}_predictions.parquet", index=False)
    return df


def propensity_report(df: pd.DataFrame) -> pd.DataFrame:
    e = df.propensity
    return pd.Series({"rows": len(df), "groups of identical feature rows": df.group.max() + 1,
                      "treatment probability, min": e.min(), "1st percentile": e.quantile(0.01), "median": e.median(),
                      "99th percentile": e.quantile(0.99), "max": e.max(),
                      "rows clipped below 0.01": int((e < 0.01).sum()),
                      "rows clipped above 0.99": int((e > 0.99).sum())}).to_frame("value")


def evaluate(df: pd.DataFrame, name: str, data_dir="../data", n_resamples: int = 1000, workers: int = 8):
    """Point estimates and bootstrap resamples of every gain. The resamples are saved in data/."""
    point = all_gains(df, RANKINGS, FRACTIONS, OUTCOMES, everyone=True)
    boot = bootstrap_gains(df, df.group.to_numpy(), RANKINGS, FRACTIONS, OUTCOMES, n_resamples=n_resamples,
                           workers=workers, everyone=True)
    boot.columns = point.index
    (boot.rename_axis("resample").stack(list(range(4)), future_stack=True).rename("gain").reset_index()
         .to_parquet(Path(data_dir) / f"{name}_bootstrap.parquet", index=False))
    return point, boot


def share_captured(g, ranking: str, fraction: float, outcome: str = "visit"):
    """Share of all extra outcomes in the top group: (k / n) * gain(top) / gain(everyone).

    `g` is the point Series or the bootstrap DataFrame (then one share per resample).
    """
    n = g["rows", "-", "-", 1.0]
    k = np.maximum(1, np.round(fraction * n))
    return k / n * g["adjusted", outcome, ranking, fraction] / g["adjusted", outcome, "everyone", 1.0]


def results_table(point: pd.Series, boot: pd.DataFrame) -> pd.DataFrame:
    """Every result in PLAN.md as one tidy table: estimate and 95% percentile interval."""
    rows = []

    def add(kind, measure, outcome, ranking, fraction, estimate, resamples, above_zero=False):
        lo, hi = interval(resamples)
        rows.append({"kind": kind, "measure": measure, "outcome": outcome, "ranking": NAMES[ranking],
                     "fraction": fraction, "estimate": estimate, "low": lo, "high": hi,
                     "resamples above 0": (resamples > 0).mean() if above_zero else np.nan})

    for m in ["adjusted", "simple"]:
        for o in OUTCOMES:
            for f in FRACTIONS:
                for r in RANKINGS:
                    add("gain per 1,000", m, o, r, f, point[m, o, r, f], boot[m, o, r, f])
                for r in UPLIFT_MODELS:
                    add("minus likelihood", m, o, r, f, point[m, o, r, f] - point[m, o, "visit_score", f],
                        boot[m, o, r, f] - boot[m, o, "visit_score", f], above_zero=True)
    for f in FRACTIONS:
        for r in RANKINGS:
            add("share of all extra visits", "adjusted", "visit", r, f, share_captured(point, r, f), share_captured(boot, r, f))
    return pd.DataFrame(rows)


def verdict(results: pd.DataFrame) -> str:
    """The decision rule in PLAN.md, applied to the main measure."""
    r = main_row(results)
    text = (f"D = {r.estimate:+.2f} adjusted extra visits per 1,000 people in the top 30%, T-learner minus likelihood "
            f"(95% interval {r.low:+.2f} to {r.high:+.2f}).\n")
    return text + ("Uplift wins: the whole interval is above 0." if r.low > 0
                   else "Uplift did not win: the interval is not wholly above 0.")


def main_row(results: pd.DataFrame) -> pd.Series:
    q = results.query("kind == 'minus likelihood' and measure == 'adjusted' and outcome == 'visit' "
                      "and ranking == 'T-learner' and fraction == 0.3")
    assert len(q) == 1
    return q.iloc[0]


def show(results: pd.DataFrame, kind: str, measure: str = "adjusted", outcome: str = "visit", fmt: str = "{:.2f}") -> pd.DataFrame:
    """One readable table: rows are the top fractions, columns the rankings, cells 'estimate (low to high)'."""
    q = results[(results.kind == kind) & (results.measure == measure) & (results.outcome == outcome)]
    cell = q.apply(lambda r: f"{fmt.format(r.estimate)} ({fmt.format(r.low)} to {fmt.format(r.high)})", axis=1)
    t = pd.DataFrame({"top": q.fraction.map("top {:.0%}".format), "ranking": q.ranking, "cell": cell})
    return t.pivot(index="top", columns="ranking", values="cell")[list(dict.fromkeys(q.ranking))]


def model_checksums(data_dir="../data") -> dict:
    """SHA-256 of each frozen model file, to prove the test run used the frozen models."""
    import hashlib
    from src.models import MODEL_FILES
    return {f: hashlib.sha256((Path(data_dir) / "models" / f).read_bytes()).hexdigest() for f in sorted(MODEL_FILES.values())}
