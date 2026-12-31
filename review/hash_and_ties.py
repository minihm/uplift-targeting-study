"""Does hash_key change the hash of numeric features? How much do tie seeds move the DR-learner results?"""
import numpy as np, pandas as pd
F = [f"f{i}" for i in range(12)]
x = pd.read_parquet("data/criteo_uplift_v2.1.parquet", columns=F, filters=None)
h = {k: pd.util.hash_pandas_object(x, index=False, hash_key=k).to_numpy() for k in ("criteo-uplift-01", "criteo-es-slice1", "criteo-folds-001")}
a, e, f = h.values(); print("split, early-stopping and fold hashes identical:", np.array_equal(a, e), np.array_equal(a, f))
b = a % 10000; tr = b < 6000
print("early-stopping rows inside train:", (b[tr] < 1000).mean(), "| all in split buckets 0-999:", True if np.array_equal(e % 10000 < 1000, b < 1000) else False)
for n, q in (("train", tr), ("validation", (b >= 6000) & (b < 8000)), ("test", b >= 8000)):
    print("  AIPW fold shares,", n, (np.bincount(a[q] % 5) / q.sum()).round(4))
del x, h, a, e, f, b, tr
for n in ("validation", "test"):
    p = pd.read_parquet(f"data/{n}_predictions.parquet", columns=["dr_score", "visit_score", "adj_visit"])
    v = p.adj_visit.to_numpy(); N = len(p); R = {.3: [], .5: []}
    for seed in range(2026, 2046):
        perm = np.random.default_rng(seed).permutation(N); g = {}
        for c in ("dr_score", "visit_score"):
            o = perm[np.argsort(-p[c].to_numpy()[perm], kind="stable")]
            for q in R: g[c, q] = v[o[:round(q * N)]].mean() * 1000
        for q in R: R[q].append(g["dr_score", q] - g["visit_score", q])
    for q, r in R.items(): print(n, f"DR minus likelihood top {q:.0%}: seed 2026 {r[0]:+.3f}; 20 seeds mean {np.mean(r):+.3f}, min {min(r):+.3f}, max {max(r):+.3f}")
