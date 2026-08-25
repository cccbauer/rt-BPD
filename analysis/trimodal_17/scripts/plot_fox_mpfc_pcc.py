#!/usr/bin/env python3
"""
plot_fox_mpfc_pcc.py
Per-subject + group-mean scatter of Fox-MPFC to PCC (cluster004) connectivity
across all 5 rest conditions (rest_loc, rest_nf1_pre, rest_nf1_post,
rest_nf2_pre, rest_nf2_post), n=17 trimodal cohort.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "fmri" / "fox_mpfc_pcc"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["loc", "nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]

GRAY = "#898781"      # muted axis/label token
BLUE = "#2a78d6"       # sequential/highlight hue (categorical slot 1)
INK = "#0b0b0b"        # text-primary
BASELINE = "#c3c2b7"   # axis baseline

df = pd.read_csv(DATA_DIR / "fox_mpfc_pcc_wide.csv")
x = np.arange(len(CONDS))

fig, ax = plt.subplots(figsize=(8, 5.5))

# individual subjects: thin, recessive, uniform gray
for _, row in df.iterrows():
    ax.plot(x, row[CONDS].values, color=GRAY, alpha=0.45, linewidth=1.0,
             marker="o", markersize=4, zorder=2)

# group mean +/- SEM
means = df[CONDS].mean().values
sems = df[CONDS].sem().values
ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7,
         zorder=3, label="group mean")
ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)

ax.axhline(0, color=BASELINE, linewidth=1, zorder=0)
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=11, color=INK)
ax.set_ylabel("MPFC-PCC connectivity (Fisher z)", fontsize=11, color=INK)
ax.set_title("Fox MPFC → PCC (cluster004) connectivity across rest conditions\n"
              "individual subjects (n=17) + group mean ± SEM",
              fontsize=12, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
ax.legend(frameon=False, fontsize=10, loc="upper right")

plt.tight_layout()
out = RESULTS_DIR / "fox_mpfc_pcc_scatter.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
