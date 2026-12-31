"""Write the figures in figures/ from saved results. It recomputes nothing.

- figures/test_uplift_minus_likelihood.png is drawn from results/test_results.csv (the README chart).
- The other figures are copied out of the executed notebooks, exactly as they were drawn there.
Run from the repo root:  uv run python scripts/make_figures.py
"""

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent
out = root / "figures"
out.mkdir(exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e0"
STYLE = {"T-learner": ("#257de0", "o"), "DR-learner": ("#00b894", "^")}

res = pd.read_csv(root / "results" / "test_results.csv")
diff = res[(res.kind == "minus likelihood") & (res.measure == "adjusted") & (res.outcome == "visit")]
fractions = sorted(diff.fraction.unique())
x = np.arange(len(fractions))

fig, ax = plt.subplots(figsize=(7.6, 4.3))
for j, (name, (color, marker)) in enumerate(STYLE.items()):
    q = diff[diff.ranking == name].sort_values("fraction")
    d, lo, hi = q.estimate.to_numpy(), q.low.to_numpy(), q.high.to_numpy()
    xs = x + (j - 0.5) * 0.3
    ax.errorbar(xs, d, yerr=[d - lo, hi - d], color=color, marker=marker, ms=8, ls="none", capsize=3, elinewidth=1.3,
                label=f"{name} minus likelihood")
    for xi, di in zip(xs, d):
        ax.annotate(f"{di:+.2f}", (xi, di), xytext=(-8 if j == 0 else 8, 0), textcoords="offset points", fontsize=10,
                    color=INK, va="center", ha="right" if j == 0 else "left")
ax.axhline(0, color=MUTED, lw=1)
ax.text(len(fractions) - 0.42, 0.25, "above 0: uplift model is better", color=MUTED, fontsize=9, ha="right", va="bottom")
ax.set_xticks(x, [f"top {f:.0%} targeted" for f in fractions])
ax.set_xlim(-0.6, len(fractions) - 0.4)
ax.set_ylabel("adjusted extra visits per 1,000 people targeted", color=MUTED, fontsize=10)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(MUTED)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0)
ax.legend(frameon=False, fontsize=10, labelcolor=INK, loc="upper right")
ax.set_title("Uplift models minus the likelihood ranking at the top 10%, 30% and 50%\n(test set, 95% bootstrap intervals)",
             loc="left", fontsize=12, color=INK)
fig.tight_layout()
fig.savefig(out / "test_uplift_minus_likelihood.png", dpi=160)

COPIES = {"08_test_evaluation.ipynb": ["test_gains.png", "test_differences_visits_and_conversions.png"],
          "06_validation_with_challenger.ipynb": ["validation_gains.png", "validation_differences_visits_and_conversions.png"],
          "07_why_tlearner_falls_behind.ipynb": ["validation_deciles.png"]}
for notebook, names in COPIES.items():
    nb = json.loads((root / "notebooks" / notebook).read_text())
    images = [o["data"]["image/png"] for c in nb["cells"] for o in c.get("outputs", []) if "image/png" in o.get("data", {})]
    assert len(images) == len(names), notebook
    for name, image in zip(names, images):
        (out / name).write_bytes(base64.b64decode(image))
print(sorted(p.name for p in out.glob("*.png")))
