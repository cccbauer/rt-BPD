#!/usr/bin/env python3
"""
plot_fox_mpfc_frontalpole.py
Per-subject + group-mean scatter of Fox-MPFC to frontal pole
(cluster001, MNI [2,60,24]) connectivity across all 5 rest conditions,
n=17 trimodal cohort. Same style as plot_fox_mpfc_pcc.py.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _sig_annotate import add_sig_bracket

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "fmri" / "fox_mpfc_frontalpole"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["loc", "nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

df = pd.read_csv(DATA_DIR / "fox_mpfc_frontalpole_wide.csv")
x = np.arange(len(CONDS))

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
ax.set_ylabel("MPFC-frontal pole connectivity (Fisher z)", fontsize=11, color=INK)
ax.set_title("Fox MPFC -> frontal pole (MNI [2,60,24]) connectivity\n"
              "individual subjects (n=17) + group mean ± SEM",
              fontsize=12, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
ax.legend(frameon=False, fontsize=10, loc="upper right")

# significance bracket: linear trend [2,1,0,-1,-2] across all 5 conditions
# (stats_fox_mpfc_frontalpole.py: t(16)=6.44, p=0.000008 -- the strongest
# and most relevant statistic here, matching the CONN directional t-contrast)
y0, y1 = ax.get_ylim()
ax.set_ylim(y0, y1 + (y1 - y0) * 0.12)
bracket_y = df[CONDS].to_numpy().max() + (y1 - y0) * 0.04
add_sig_bracket(ax, 0, 4, bracket_y, 0.000008)

plt.tight_layout()
out = RESULTS_DIR / "fox_mpfc_frontalpole_scatter.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
