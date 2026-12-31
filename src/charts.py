"""Charts for the evaluation notebooks (the same code for validation and test)."""

import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import FRACTIONS, NAMES, OUTCOMES, RANKINGS, UPLIFT_MODELS

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e0"
COLORS = {"T-learner": "#257de0", "DR-learner": "#00b894", "likelihood to visit": "#f47230", "random order": "#8a8f87"}
MARKERS = {"T-learner": "o", "DR-learner": "^", "likelihood to visit": "s", "random order": "D"}
X = np.arange(len(FRACTIONS))


def tidy(ax, fractions=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    if fractions:
        ax.set_xticks(X, [f"top {f:.0%}" for f in FRACTIONS])


def _series(results, kind, outcome, ranking):
    q = results[(results.kind == kind) & (results.measure == "adjusted") & (results.outcome == outcome)
                & (results.ranking == ranking)].sort_values("fraction")
    return q.estimate.to_numpy(), q.low.to_numpy(), q.high.to_numpy()


def gains_chart(results, everyone: dict, set_name: str):
    """Adjusted gain in the top of each ranking, one panel per outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, o in zip(axes, OUTCOMES):
        for j, r in enumerate(RANKINGS):
            p, lo, hi = _series(results, "gain per 1,000", o, NAMES[r])
            ax.errorbar(X + (j - 1.5) * 0.1, p, yerr=[p - lo, hi - p], color=COLORS[NAMES[r]], marker=MARKERS[NAMES[r]],
                        ms=7, lw=2, capsize=3, elinewidth=1.2, label=NAMES[r])
        ax.axhline(everyone[o], color=MUTED, lw=1, ls=":", label="everyone (no ranking)")
        ax.set_title(f"Adjusted extra {o}s per 1,000 people targeted", loc="left", fontsize=11, color=INK)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        tidy(ax)
    axes[0].legend(frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle(f"Gain in the top of each ranking, with 95% bootstrap intervals ({set_name})", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def differences_chart(results, set_name: str):
    """Each uplift model minus the likelihood ranking, adjusted, one panel per outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, o in zip(axes, OUTCOMES):
        for j, r in enumerate(UPLIFT_MODELS):
            d, lo, hi = _series(results, "minus likelihood", o, NAMES[r])
            xs = X + (j - 0.5) * 0.3
            ax.errorbar(xs, d, yerr=[d - lo, hi - d], color=COLORS[NAMES[r]], marker=MARKERS[NAMES[r]], ms=7, ls="none",
                        capsize=3, elinewidth=1.2, label=f"{NAMES[r]} minus likelihood")
            for xi, di in zip(xs, d):
                ax.annotate(f"{di:+.2f}", (xi, di), xytext=(-7 if j == 0 else 7, 0), textcoords="offset points",
                            fontsize=9, color=INK, va="center", ha="right" if j == 0 else "left")
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_title(f"Adjusted extra {o}s per 1,000 people targeted", loc="left", fontsize=11, color=INK)
        tidy(ax)
        ax.set_xlim(-0.6, len(FRACTIONS) - 0.4)
    axes[0].legend(frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle(f"Uplift models minus the likelihood ranking, with 95% bootstrap intervals ({set_name})", x=0.01,
                 ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig
