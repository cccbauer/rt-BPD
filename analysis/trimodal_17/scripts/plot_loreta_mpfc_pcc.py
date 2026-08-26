#!/usr/bin/env python3
"""
plot_loreta_mpfc_pcc.py
Per-subject + group-mean scatter of the eLORETA source-level MPFC-PCC
connectivity (imaginary coherence, theta + alpha), across the 4 rest
conditions, n=17 -- the EEG source-space analog of the significant
fMRI Fox-MPFC->PCC seed connectivity finding.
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
EEG_DIR = HERE.parent / "eeg"
RESULTS_DIR = HERE.parent / "results"

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

# nf1_pre vs nf2_post contrast p (from lmm_loreta_mpfc_pcc.py); neither
# survives FDR (theta p_fdr=0.190, alpha p_fdr=0.100) and the alpha
# result specifically does not survive an outlier/leverage check either
# (drops from p=0.050 to p=0.60 without sub-rtbpd018/026; Wilcoxon
# p=0.33) -- shown here as "ns" rather than a nominal star.
BANDS = {
    "theta": {"label": "theta (4-8Hz)", "p": 0.190380},
    "alpha": {"label": "alpha (8-13Hz)", "p": 0.328949},  # Wilcoxon, robust to outliers
}

x = np.arange(len(CONDS))

for band, info in BANDS.items():
    path = EEG_DIR / f"eeg_loreta_mpfc_pcc_{band}_wide.csv"
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, row in df.iterrows():
        ax.plot(x, row[CONDS].values.astype(float), color=GRAY, alpha=0.45, linewidth=1.0,
                 marker="o", markersize=4, zorder=2)

    means = df[CONDS].astype(float).mean().values
    sems = df[CONDS].astype(float).sem().values
    ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7,
             zorder=3, label="group mean")
    ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11, color=INK)
    ax.set_ylabel(f"MPFC-PCC imaginary coherence ({info['label']})", fontsize=11, color=INK)
    ax.set_title(f"eLORETA source-level MPFC-PCC connectivity, {info['label']}\n"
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
    bracket_y = df[CONDS].astype(float).to_numpy().max() + (y1 - y0) * 0.04
    add_sig_bracket(ax, 0, 3, bracket_y, info["p"])

    out = RESULTS_DIR / f"loreta_mpfc_pcc_{band}_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
