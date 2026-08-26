#!/usr/bin/env python3
"""
plot_fox_mpfc_accmidfrontal_by_response.py
Splits subjects by clinical response (median split on ZAN-BPD-SR change)
and plots each subgroup's MPFC-ACC/mid-frontal connectivity trajectory
separately across the 5 rest conditions. Illustrates why the group-mean
line in plot_fox_mpfc_accmidfrontal.py is flat despite the strong
r=-0.664 discovery correlation: it's an individual-differences effect
(responders and non-responders move in opposite directions), not a
uniform group-level shift, so averaging across everyone cancels it out.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "fmri" / "fox_mpfc_accmidfrontal"
CLINICAL = HERE.parent / "clinical" / "scored_wide_nf1nf2_17.csv"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["loc", "nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]

GRAY = "#898781"
BLUE = "#2a78d6"    # more-improved subgroup
ORANGE = "#d97b29"  # less-improved subgroup
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

df = pd.read_csv(DATA_DIR / "fox_mpfc_accmidfrontal_wide.csv")
clinical = pd.read_csv(CLINICAL)
clinical["subject"] = clinical["bids_id"].str.replace("sub-", "", regex=False)
clinical["ZANBPD_change"] = clinical["ZAN_BPD_SR_Post_treatment"] - clinical["ZAN_BPD_SR_Baseline"]

merged = df.merge(clinical[["subject", "ZANBPD_change"]], on="subject", how="inner")
median_change = merged["ZANBPD_change"].median()
merged["responder"] = merged["ZANBPD_change"] < median_change  # more negative = more improvement

x = np.arange(len(CONDS))
fig, ax = plt.subplots(figsize=(9, 6))

for is_responder, color, glabel in [(True, BLUE, "more improved"), (False, ORANGE, "less improved")]:
    sub = merged[merged["responder"] == is_responder]
    for _, row in sub.iterrows():
        ax.plot(x, row[CONDS].values, color=color, alpha=0.25, linewidth=1.0, zorder=2)
    means = sub[CONDS].mean().values
    sems = sub[CONDS].sem().values
    ax.plot(x, means, color=color, linewidth=2.5, marker="o", markersize=7, zorder=3,
             label=f"{glabel} (n={len(sub)}, median split on ZAN-BPD-SR change)")
    ax.fill_between(x, means - sems, means + sems, color=color, alpha=0.15, zorder=1)

ax.axhline(0, color=BASELINE, linewidth=1, zorder=0)
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=11, color=INK)
ax.set_ylabel("MPFC-ACC/mid-frontal connectivity (Fisher z)", fontsize=11, color=INK)
ax.set_title("Fox MPFC -> ACC/mid-frontal (MNI [-32,22,60]) connectivity,\n"
              "split by clinical response (median split, ZAN-BPD-SR change)",
              fontsize=12, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
ax.legend(frameon=False, fontsize=9, loc="upper right")

plt.tight_layout()
out = RESULTS_DIR / "fox_mpfc_accmidfrontal_by_response_scatter.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")
print(f"\nMedian ZAN-BPD-SR change split at {median_change:.1f}")
print(f"More improved (n={sum(merged['responder'])}): mean nf1_pre={merged[merged.responder][CONDS[1]].mean():.3f}, "
      f"mean nf2_post={merged[merged.responder][CONDS[4]].mean():.3f}")
print(f"Less improved (n={sum(~merged['responder'])}): mean nf1_pre={merged[~merged.responder][CONDS[1]].mean():.3f}, "
      f"mean nf2_post={merged[~merged.responder][CONDS[4]].mean():.3f}")
