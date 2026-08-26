#!/usr/bin/env python3
"""
plot_eeg.py
Per-subject + group-mean scatter for each of the 4 EEG measures across the
4 rest conditions, n=17 trimodal cohort.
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
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

MEASURES = {
    "eeg_connectivity_theta_wide.csv": ("Fz-Pz imaginary coherence (theta)", "eeg_connectivity_theta_scatter.png"),
    "eeg_connectivity_alpha_wide.csv": ("Fz-Pz imaginary coherence (alpha)", "eeg_connectivity_alpha_scatter.png"),
    "eeg_theta_power_wide.csv": ("Frontal (Fz) theta power, log10(uV^2/Hz)", "eeg_theta_power_scatter.png"),
    "eeg_alpha_asymmetry_wide.csv": ("Frontal alpha asymmetry, ln(F4)-ln(F3)", "eeg_alpha_asymmetry_scatter.png"),
}

# nf1_pre vs nf2_post contrast p-values, from lmm_eeg.py (uncorrected --
# none of these 4 survive/need FDR correction as a pre-specified set,
# see eeg/README.md)
CONTRAST_P = {
    "eeg_connectivity_theta_wide.csv": 0.773149,
    "eeg_connectivity_alpha_wide.csv": 0.145718,
    "eeg_theta_power_wide.csv": 0.050116,
    "eeg_alpha_asymmetry_wide.csv": 0.843987,
}

x = np.arange(len(CONDS))

for fname, (label, outname) in MEASURES.items():
    path = EEG_DIR / fname
    if not path.exists():
        print(f"SKIP (not found): {path}")
        continue
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, row in df.iterrows():
        vals = row[CONDS].values.astype(float)
        ax.plot(x, vals, color=GRAY, alpha=0.45, linewidth=1.0,
                 marker="o", markersize=4, zorder=2)

    means = df[CONDS].astype(float).mean().values
    sems = df[CONDS].astype(float).sem().values
    ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7,
             zorder=3, label="group mean")
    ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11, color=INK)
    ax.set_ylabel(label, fontsize=11, color=INK)
    ax.set_title(f"{label} across rest conditions\nindividual subjects (n=17) + group mean ± SEM",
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
    add_sig_bracket(ax, 0, 3, bracket_y, CONTRAST_P[fname])

    plt.tight_layout()
    out = RESULTS_DIR / outname
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
