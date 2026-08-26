#!/usr/bin/env python3
"""
plot_fox_mpfc_accmidfrontal.py
Per-subject + group-mean scatter of Fox-MPFC to ACC/mid-frontal (MNI
[-18,-72,50]) connectivity across all 5 rest conditions, n=17 trimodal
cohort, PLUS a scatter of the discovery correlation: connectivity change
(rest_nf1_pre -> rest_nf2_post) vs ZAN-BPD-SR clinical change.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as spstats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _sig_annotate import add_sig_bracket

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "fmri" / "fox_mpfc_accmidfrontal"
CLINICAL = HERE.parent / "clinical" / "scored_wide_nf1nf2_17.csv"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["loc", "nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

df = pd.read_csv(DATA_DIR / "fox_mpfc_accmidfrontal_wide.csv")
x = np.arange(len(CONDS))

# -- Panel 1: condition scatter --
fig, ax = plt.subplots(figsize=(8, 5.5))
for _, row in df.iterrows():
    ax.plot(x, row[CONDS].values, color=GRAY, alpha=0.45, linewidth=1.0,
             marker="o", markersize=4, zorder=2)

means = df[CONDS].mean().values
sems = df[CONDS].sem().values
ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7,
         zorder=3, label="group mean")
ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)

ax.axhline(0, color=BASELINE, linewidth=1, zorder=0)
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=11, color=INK)
ax.set_ylabel("MPFC-ACC/mid-frontal connectivity (Fisher z)", fontsize=11, color=INK)
ax.set_title("Fox MPFC -> ACC/mid-frontal (MNI [-32,22,60]) connectivity\n"
              "individual subjects (n=17) + group mean ± SEM",
              fontsize=12, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
ax.legend(frameon=False, fontsize=10, loc="upper right")

y0, y1 = ax.get_ylim()
ax.set_ylim(y0, y1 + (y1 - y0) * 0.12)
bracket_y = df[CONDS].to_numpy().max() + (y1 - y0) * 0.04
add_sig_bracket(ax, 1, 4, bracket_y, 0.734126)  # nf1_pre vs nf2_post, from stats_fox_mpfc_accmidfrontal.py

plt.tight_layout()
out = RESULTS_DIR / "fox_mpfc_accmidfrontal_scatter.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

# -- Panel 2: brain-behavior correlation scatter (the discovery correlation) --
clinical = pd.read_csv(CLINICAL)
clinical["subject"] = clinical["bids_id"].str.replace("sub-", "", regex=False)
clinical["ZANBPD_change"] = clinical["ZAN_BPD_SR_Post_treatment"] - clinical["ZAN_BPD_SR_Baseline"]
merged = df.merge(clinical[["subject", "ZANBPD_change"]], on="subject", how="inner")
merged["brain_change"] = merged["rest_nf2_post"] - merged["rest_nf1_pre"]

r, p = spstats.pearsonr(merged["brain_change"], merged["ZANBPD_change"])

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(merged["brain_change"], merged["ZANBPD_change"], color=BLUE, s=60, alpha=0.85, zorder=3)
m, b0 = np.polyfit(merged["brain_change"], merged["ZANBPD_change"], 1)
xs = np.linspace(merged["brain_change"].min(), merged["brain_change"].max(), 50)
ax.plot(xs, m * xs + b0, color=GRAY, linewidth=2, zorder=2)
ax.axhline(0, color=BASELINE, linewidth=1, zorder=0)
ax.axvline(0, color=BASELINE, linewidth=1, zorder=0)
ax.set_xlabel("MPFC-ACC/mid-frontal connectivity change\n(rest_nf2_post - rest_nf1_pre)", fontsize=10, color=INK)
ax.set_ylabel("ZAN-BPD-SR change (Post - Baseline)", fontsize=10, color=INK)
ax.set_title(f"MPFC-ACC/mid-frontal connectivity change vs ZAN-BPD-SR change\nr={r:.3f}, p={p:.5f} (n={len(merged)})",
              fontsize=11, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
plt.tight_layout()
out2 = RESULTS_DIR / "fox_mpfc_accmidfrontal_vs_ZANBPD_change_scatter.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out2}")
