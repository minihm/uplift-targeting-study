"""Independent adjusted (AIPW) visit values on the test set, then the top 30% and 10% comparisons.

Uses nothing from src/. Fits nuisance models only, inside the test set; ranking scores are the saved ones.
Fixed before any result was seen, both versions reported whatever they show:
  logit  logistic regression on one-hot quantile bins of f0..f11 (up to 64 bins each), L2 with C = 1
  hgb    scikit-learn histogram gradient boosting: 150 trees, 31 leaves, rate 0.08, 2,000 rows per leaf, L2 = 10
5 folds drawn at random per group of identical feature rows (seed 4321); treatment probability clipped to [0.01, 0.99].
Intervals: 1,000 resamples of those groups, draws seeded [2026, b]; ties at the cut-off shared fractionally.
Usage (repo root), DIR is a scratch folder:
  .venv/bin/python -B review/aipw_check.py prep DIR
  .venv/bin/python -B review/aipw_check.py fit DIR logit     (and the same with hgb)
  .venv/bin/python -B review/aipw_check.py compare DIR
"""
import sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

F = [f"f{i}" for i in range(12)]
SCORES = ["uplift_score", "dr_score", "visit_score"]
VALUES = ["saved", "logit", "hgb"]
FR = [0.3, 0.1]
G = {}

def prep(d):
    x = pd.read_parquet("data/criteo_uplift_v2.1.parquet", columns=F + ["treatment", "visit"])
    bucket = pd.util.hash_pandas_object(x[F], index=False).to_numpy() % 10_000   # the key has no effect on numbers
    x = x[bucket >= 8000]
    p = pd.read_parquet("data/test_predictions.parquet", columns=["treatment", "visit", "group"])
    assert len(x) == len(p) and all((x[c].to_numpy() == p[c].to_numpy()).all() for c in ("treatment", "visit"))
    g = x.groupby(F, sort=False).ngroup().to_numpy()
    assert (g == p.group.to_numpy()).all()
    np.savez(f"{d}/test.npz", X=x[F].to_numpy(), t=p.treatment.to_numpy(), y=p.visit.to_numpy(), g=g)
    print("test rows", len(x), "groups", g.max() + 1)

def fit(d, kind):
    from sklearn.metrics import log_loss, roc_auc_score
    z = np.load(f"{d}/test.npz"); X, t, y, g = z["X"], z["t"], z["y"], z["g"]
    fold = np.random.default_rng(4321).integers(0, 5, g.max() + 1)[g]
    if kind == "logit":
        from scipy.sparse import csr_matrix
        from sklearn.linear_model import LogisticRegression
        cols, off = [], 0
        for j in range(12):   # bins use features only, never treatment or visits
            edges = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 65)[1:-1]))
            cols.append(np.searchsorted(edges, X[:, j], side="right") + off); off += len(edges) + 1
        n = len(X)
        X = csr_matrix((np.ones(12 * n), np.stack(cols, 1).ravel(), np.arange(0, 12 * n + 1, 12)), shape=(n, off))
        print("logit columns", off)
        new = lambda: LogisticRegression(C=1.0, max_iter=400)
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        new = lambda: HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, learning_rate=0.08,
                                                     min_samples_leaf=2000, l2_regularization=10, early_stopping=False)
    e, m1, m0 = (np.empty(len(t)) for _ in range(3))
    for k in range(5):
        out, s = fold == k, time.time()
        for target, rows, into in ((t, ~out, e), (y, ~out & (t == 1), m1), (y, ~out & (t == 0), m0)):
            m = new().fit(X[rows], target[rows]); into[out] = m.predict_proba(X[out])[:, 1]
            if kind == "logit" and m.n_iter_[0] >= 400: print("  NOT CONVERGED")
        print(f"  fold {k}: {time.time() - s:.0f}s", flush=True)
    c = np.clip(e, 0.01, 0.99)
    adj = m1 - m0 + np.where(t == 1, (y - m1) / c, -(y - m0) / (1 - c))
    np.save(f"{d}/{kind}.npy", adj)
    print(f"{kind}: treatment prob {e.min():.3f} to {e.max():.3f}, clipped {((e < .01) | (e > .99)).sum()}, AUC {roc_auc_score(t, e):.4f}, "
          f"log loss {log_loss(t, e):.5f} (constant {log_loss(t, np.full(len(t), t.mean())):.5f}); visit AUC treated "
          f"{roc_auc_score(y[t == 1], m1[t == 1]):.4f}, control {roc_auc_score(y[t == 0], m0[t == 0]):.4f}; mean effect {adj.mean() * 1000:.3f} per 1,000")

def load(d):
    p = pd.read_parquet("data/test_predictions.parquet", columns=SCORES + ["adj_visit", "group"])
    v = np.column_stack([p.adj_visit] + [np.load(f"{d}/{k}.npy") for k in VALUES[1:]])
    g = p.group.to_numpy(); G["ng"] = g.max() + 1; G["v"] = v; G["r"] = []
    for s in SCORES:
        o = np.argsort(-p[s].to_numpy(), kind="stable"); q = p[s].to_numpy()[o]
        end = np.r_[np.flatnonzero(q[1:] != q[:-1]) + 1, len(q)]
        keep = int(np.searchsorted(end, 0.36 * len(q))) + 1        # enough rows for the top 30% of any resample
        n = end[keep - 1]; G["r"].append((g[o][:n], v[o][:n], end[:keep]))
    G["size"] = np.bincount(g)

def gains(w):
    N = int((w * G["size"]).sum()); out = np.empty((len(SCORES), len(FR), len(VALUES)))
    for i, (g, v, end) in enumerate(G["r"]):
        ww = w[g].astype(float); cw = np.cumsum(ww)[end - 1]
        ca = np.column_stack([np.cumsum(ww * v[:, j])[end - 1] for j in range(v.shape[1])])
        for q, f in enumerate(FR):
            k = round(f * N); assert cw[-1] >= k
            b = np.searchsorted(cw, k); pw, pa = (cw[b - 1], ca[b - 1]) if b else (0.0, 0.0)
            out[i, q] = (pa + (k - pw) / (cw[b] - pw) * (ca[b] - pa)) / k * 1000
    return out

def one(b):
    return gains(np.bincount(np.random.default_rng([2026, b]).integers(0, G["ng"], G["ng"]), minlength=G["ng"]))

def compare(d):
    load(d); pt = gains(np.ones(G["ng"], int))
    print("correlation of the adjusted values:\n", np.corrcoef(G["v"].T).round(3), "\nmean per 1,000:", (G["v"].mean(0) * 1000).round(3))
    with ProcessPoolExecutor(4, initializer=load, initargs=(d,)) as ex:
        B = np.array(list(ex.map(one, range(1000), chunksize=10)))
    rows = []
    for q, f in enumerate(FR):
        for i, s in enumerate(("T-learner", "DR-learner")):
            D = B[:, i, q] - B[:, 2, q]; D0 = pt[i, q] - pt[2, q]
            for j, v in enumerate(VALUES):
                lo, hi = np.percentile(D[:, j], [2.5, 97.5]); sl, sh = np.percentile(D[:, j] - D[:, 0], [2.5, 97.5])
                rows.append((f, s, v, pt[i, q, j], pt[2, q, j], D0[j], lo, hi, (D[:, j] > 0).mean(), D0[j] - D0[0], sl, sh))
    r = pd.DataFrame(rows, columns=["fraction", "ranking", "values", "gain", "likelihood gain", "difference", "low", "high",
                                    "resamples above 0", "shift from saved", "shift low", "shift high"])
    r.to_csv("review/aipw_check.csv", index=False); print(r.round(3).to_string())

if __name__ == "__main__":
    {"prep": prep, "fit": fit, "compare": compare}[sys.argv[1]](*sys.argv[2:])
