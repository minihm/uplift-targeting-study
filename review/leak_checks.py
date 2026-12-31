"""Leak and provenance checks. Loads frozen model files to predict only; trains nothing.
Usage (repo root): .venv/bin/python -B review/leak_checks.py"""
import hashlib, json
import lightgbm as lgb
import numpy as np
import pandas as pd

F = [f"f{i}" for i in range(12)]
df = pd.read_parquet("data/criteo_uplift_v2.1.parquet")
h = lambda key: pd.util.hash_pandas_object(df[F], index=False, hash_key=key).to_numpy()
b = h("criteo-uplift-01") % 10_000
part = np.where(b < 6000, 0, np.where(b < 8000, 1, 2))
print("rows train/validation/test:", np.bincount(part))
# exact feature groups, by value and not by hash
gid = df.groupby(F, sort=False).ngroup().to_numpy()
lo = pd.Series(part).groupby(gid).min(); hi = pd.Series(part).groupby(gid).max()
print("feature groups:", len(lo), "| groups in more than one part:", int((lo != hi).sum()))
rounded = df[F].round(3).groupby(F, sort=False).ngroup().to_numpy()
tr = np.zeros(rounded.max() + 1, bool); tr[rounded[part == 0]] = True
for k, n in ((1, "validation"), (2, "test")):
    print(f"near duplicates (features equal to 3 decimals) of a train row in {n}: {tr[rounded[part == k]].mean():.4%}")
fold = h("criteo-folds-001") % 5
x = pd.Series(fold).groupby(gid)
print("feature groups split across AIPW folds:", int((x.min() != x.max()).sum()))
es = h("criteo-es-slice1") % 10_000 < 1000
print("early-stopping share of train:", es[part == 0].mean())
print("visit rate and treated share by part:", df.groupby(part)[["visit", "treatment"]].mean().round(5).values.tolist())
files = {"uplift_t": "visit_treated.txt", "uplift_c": "visit_control.txt", "visit_score": "visit_likelihood.txt", "dr_score": "visit_dr.txt"}
rec = json.load(open("results/model_checksums.json"))
for f in files.values():
    print("checksum matches record:", f, hashlib.sha256(open(f"data/models/{f}", "rb").read()).hexdigest() == rec[f])
m = {k: lgb.Booster(model_file=f"data/models/{f}") for k, f in files.items()}
for k, f in files.items():
    print(" ", f, "features:", m[k].feature_name(), "trees:", m[k].num_trees(), "rows at root of tree 0:", m[k].dump_model(num_iteration=1)["tree_info"][0]["tree_structure"]["internal_count"])
for t in (0, 1):
    print("  train fit rows, treatment", t, int(((part == 0) & ~es & (df.treatment.to_numpy() == t)).sum()))
for k, n in ((1, "validation"), (2, "test")):
    p = pd.read_parquet(f"data/{n}_predictions.parquet"); d = df[part == k]
    ok = {c: bool((d[c].to_numpy() == p[c].to_numpy()).all()) for c in ("treatment", "visit", "conversion")}
    s = {c: v.predict(d[F]) for c, v in m.items()}
    err = {"uplift_score": np.abs(s["uplift_t"] - s["uplift_c"] - p.uplift_score).max(),
           "visit_score": np.abs(s["visit_score"] - p.visit_score).max(), "dr_score": np.abs(s["dr_score"] - p.dr_score).max()}
    g = gid[part == k]
    same = pd.DataFrame({"a": g, "b": p.group}).drop_duplicates()
    print(n, "labels aligned with raw:", ok, "| max score difference:", err, "| groups equal:", len(same) == same.a.nunique() == same.b.nunique())
    print("   random order reproduces:", np.array_equal(np.random.default_rng(2026).random(len(p)), p.random_score))
    # model claims: ties, negative scores, bottom tenth
    N = len(p); r = lambda c: p[c].rank(ascending=False, method="first").to_numpy()
    srt = np.sort(p.dr_score.to_numpy())[::-1]
    for f in (.1, .3, .5):
        kk = round(f * N); print(f"   DR-learner rows tied at the top {f:.0%} cut-off: {(srt == srt[kk - 1]).sum()}")
    neg = (p.uplift_score < 0).to_numpy(); top3 = r("visit_score") <= .3 * N; bot = r("uplift_score") > .9 * N
    for nm, q in (("T-learner score < 0", neg), ("score < 0 and in likelihood top 30%", neg & top3), ("T-learner bottom tenth", bot)):
        a = p.adj_visit.to_numpy()[q]
        print(f"   {nm}: {q.mean():.1%} of people, visit rate {p.visit[q].mean():.2%} (all {p.visit.mean():.2%}), adjusted uplift {a.mean()*1000:.2f} +/- {1960*a.std()/np.sqrt(len(a)):.2f}, share of extra visits {a.sum()/p.adj_visit.sum():.1%}, in likelihood top 30%: {top3[q].mean():.1%}")
    e = p.propensity; print("   propensity range", e.min(), e.max(), "clipped", int(((e < .01) | (e > .99)).sum()))
    if k == 1: print("   simple effect per 1,000:", 1000 * (d.visit[d.treatment == 1].mean() - d.visit[d.treatment == 0].mean()))
