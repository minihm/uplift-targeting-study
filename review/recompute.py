"""Independent recomputation of the result tables from the saved predictions (numpy/pandas only).

Uses nothing from src/. For each set:
 A. every cell of the results table with the plan's seeds (tie seed 2026, resample seed [2026, b]);
 B. the visit comparisons with a different method: fresh seeds, group weights on one fixed sort
    and tied scores at the cut-off shared fractionally, so no tie seed is involved.
Usage (repo root): .venv/bin/python -B review/recompute.py validation|test
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

SCORES = {"uplift_score": "T-learner", "dr_score": "DR-learner", "visit_score": "likelihood to visit", "random_score": "random order"}
FR = [0.1, 0.3, 0.5]
OUT = ["visit", "conversion"]
B = 1000
G = {}

def load(name):
    d = pd.read_parquet(f"data/{name}_predictions.parquet")
    G["c"] = {k: d[k].to_numpy() for k in d.columns}
    G["g"], G["ng"], G["n"] = d.group.to_numpy(), int(d.group.max()) + 1, len(d)
    # method B: sort each ranking once, remember blocks of tied scores
    G["s"] = {}
    for s in list(SCORES)[:3]:
        o = np.argsort(-G["c"][s], kind="stable")
        v = G["c"][s][o]
        end = np.r_[np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
        G["s"][s] = (G["g"][o], G["c"]["adj_visit"][o], end)

def gains(rows):
    c, m = G["c"], len(rows)
    perm = np.random.default_rng(2026).permutation(m)
    sh = rows[perm]
    t = c["treatment"][sh]
    vals = {o: (c[f"adj_{o}"][sh], c[o][sh]) for o in OUT}
    res = []
    for s in SCORES:
        order = np.argsort(-c[s][sh], kind="stable")[: round(max(FR) * m)]
        tt = t[order]
        for o in OUT:
            a, y = vals[o][0][order], vals[o][1][order]
            for f in FR:
                k = round(f * m)
                w = tt[:k] == 1
                res += [a[:k].sum() / k * 1000, (y[:k][w].mean() - y[:k][~w].mean()) * 1000]
    res.append(c["adj_visit"][rows].mean() * 1000)
    return np.array(res + [m])

def seeded(b):
    times = np.bincount(np.random.default_rng([2026, b]).integers(0, G["ng"], G["ng"]), minlength=G["ng"])
    return gains(np.repeat(np.arange(G["n"]), times[G["g"]]))

def weighted_gain(s, w):
    grp, adj, end = G["s"][s]
    ww = w[grp].astype(float)
    cw, ca = np.cumsum(ww)[end - 1], np.cumsum(ww * adj)[end - 1]
    out = []
    for f in FR:
        k = round(f * cw[-1])
        i = np.searchsorted(cw, k)
        pw, pa = (cw[i - 1], ca[i - 1]) if i else (0.0, 0.0)
        out.append((pa + (k - pw) / (cw[i] - pw) * (ca[i] - pa)) / k * 1000)
    return out

def fresh(b):
    w = np.bincount(np.random.default_rng([987654, b]).integers(0, G["ng"], G["ng"]), minlength=G["ng"])
    return [weighted_gain(s, w) for s in list(SCORES)[:3]]

def main(name):
    load(name)
    keys = [(m, o, s, f) for s in SCORES for o in OUT for f in FR for m in ("adjusted", "simple")] + ["all", "n"]
    p = dict(zip(keys, gains(np.arange(G["n"]))))
    with ProcessPoolExecutor(5, initializer=load, initargs=(name,)) as ex:
        A = np.array(list(ex.map(seeded, range(B), chunksize=10)))
        F = np.array(list(ex.map(fresh, range(B), chunksize=10)))
    b = {k: A[:, i] for i, k in enumerate(keys)}
    rows = []
    def add(kind, m, o, s, f, est, bs):
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append((kind, m, o, SCORES[s], f, est, lo, hi, (bs > 0).mean() if kind == "minus likelihood" else np.nan))
    share = lambda q, s, f: np.round(f * q["n"]) / q["n"] * q["adjusted", "visit", s, f] / q["all"]
    for m in ("adjusted", "simple"):
        for o in OUT:
            for f in FR:
                for s in SCORES:
                    add("gain per 1,000", m, o, s, f, p[m, o, s, f], b[m, o, s, f])
                for s in ("uplift_score", "dr_score"):
                    L = (m, o, "visit_score", f)
                    add("minus likelihood", m, o, s, f, p[m, o, s, f] - p[L], b[m, o, s, f] - b[L])
    for f in FR:
        for s in SCORES:
            add("share of all extra visits", "adjusted", "visit", s, f, share(p, s, f), share(b, s, f))
    key = ["kind", "measure", "outcome", "ranking", "fraction"]
    num = ["estimate", "low", "high", "resamples above 0"]
    mine = pd.DataFrame(rows, columns=key + num)
    mine.to_csv(f"review/recomputed_{name}.csv", index=False)
    theirs = pd.read_csv(f"results/{name}_results.csv")
    j = theirs.merge(mine, on=key, suffixes=("", "_mine"), how="outer", indicator=True)
    print(f"== {name}: rows theirs {len(theirs)}, mine {len(mine)}, matched {(j._merge == 'both').sum()}")
    for c in num:
        print(f"   largest absolute difference, {c}: {np.nanmax(np.abs(j[c] - j[c + '_mine'])):.2e}")
    print("   average adjusted visit effect per 1,000:", round(p["all"], 3))
    print("-- method B: fresh seeds, ties shared fractionally")
    pt = np.array([weighted_gain(s, np.ones(G["ng"], int)) for s in list(SCORES)[:3]])
    for i, s in enumerate(("T-learner", "DR-learner")):
        for q, f in enumerate(FR):
            d = F[:, i, q] - F[:, 2, q]
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"   {s} minus likelihood, top {f:.0%}: {pt[i, q] - pt[2, q]:+.3f} ({lo:+.3f} to {hi:+.3f}); above 0: {(d > 0).mean():.3f}")
    d = F[:, 1, 0] - F[:, 0, 0]
    print("   DR-learner minus T-learner, top 10%:", round(pt[1, 0] - pt[0, 0], 3), np.percentile(d, [2.5, 97.5]).round(3))

if __name__ == "__main__":
    main(sys.argv[1])
