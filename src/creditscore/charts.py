"""README charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, grid_axis="y"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def model_comparison(mc: pd.DataFrame, wg: pd.DataFrame, path: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})
    _style(a1, "x")
    m = mc.iloc[::-1]
    colours = [ORANGE if "challenger" in n else (MUTED if "champion" in n else BLUE) for n in m["model"]]
    a1.barh(m["model"], m["gini_test"], color=colours, height=0.6)
    for y, v in enumerate(m["gini_test"]):
        a1.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=9, color=INK)
    a1.set_xlim(0, max(m["gini_test"]) * 1.18)
    a1.set_xlabel("Gini on 2013 loans (out of time)", color=INK, fontsize=9)
    a1.set_title("Ranking power", loc="left", color=INK, fontsize=10)

    _style(a2)
    x = np.arange(len(wg))
    a2.bar(x - 0.2, wg["gini_sub_grade"], 0.38, color=MUTED, label="Sub-grade")
    a2.bar(x + 0.2, wg["gini_scorecard"], 0.38, color=BLUE, label="Scorecard")
    a2.set_xticks(x)
    a2.set_xticklabels(wg["lc_grade"])
    a2.set_xlabel("LendingClub grade", color=INK, fontsize=9)
    a2.set_ylabel("Gini within the grade", color=INK, fontsize=9)
    a2.set_title("Separating good from bad inside each grade", loc="left", color=INK, fontsize=10)
    a2.legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("The scorecard is weaker than the grade overall, but adds what the grade misses",
                 x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


LABELS = {"accepts_only": "Accepts only", "hard_cutoff": "Hard cut-off", "fuzzy_augmentation": "Fuzzy augmentation",
          "parceling": "Parceling (x2)", "full_information": "Full information\n(not available)"}


def reject_inference(ri: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    _style(ax)
    x = np.arange(len(ri))
    colours = [MUTED if m == "full_information" else BLUE for m in ri["method"]]
    ax.bar(x, 100 * ri["predicted_bad_rate_declined_region"], 0.6, color=colours)
    actual = 100 * ri["actual_bad_rate_declined_region"].iloc[0]
    ax.axhline(actual, color=ORANGE, linewidth=2)
    ax.text(len(ri) - 0.5, actual + 0.4, f"Actual: {actual:.1f}%", ha="right", color=INK, fontsize=9)
    for i, (v, g) in enumerate(zip(ri["predicted_bad_rate_declined_region"], ri["gini_test"], strict=True)):
        ax.text(i, 100 * v + 0.4, f"{100 * v:.1f}%\nGini {g:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(m, m) for m in ri["method"]], fontsize=8.5)
    ax.set_ylabel("Predicted bad rate for loans\nthe old policy declined (%)", color=INK, fontsize=9)
    ax.set_ylim(0, max(100 * ri["predicted_bad_rate_declined_region"].max(), actual) * 1.3)
    ax.set_title("Reject inference changes the level of risk, not the ranking", loc="left", color=INK,
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def profit_by_cost(pc: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    _style(ax)
    ax.axhline(0, color=MUTED, linewidth=1)
    for name, colour, label in [("champion: sub-grade PD", MUTED, "Champion: sub-grade PD"),
                                ("challenger: sub-grade + scorecard PD", BLUE, "Challenger: sub-grade + scorecard PD")]:
        d = pc[pc["policy"] == name]
        ax.plot(100 * d["cost"], d["profit_vs_approve_all"] / 1e6, color=colour, linewidth=2, marker="o",
                markersize=5, markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xlabel("Cost of funding, servicing and capital (% of amount lent, over the loan)", color=INK, fontsize=9)
    ax.set_ylabel("Profit vs approving everyone (£m)", color=INK, fontsize=9)
    ax.set_title("Declines only pay once lending costs eat the margin", loc="left", color=INK, fontsize=11,
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    fig.text(0.01, 0.01, "2013 loans (100,422), valued with what each loan actually repaid.", color=MUTED,
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)
