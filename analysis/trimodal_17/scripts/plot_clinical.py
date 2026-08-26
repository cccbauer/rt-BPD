#!/usr/bin/env python3
"""
plot_clinical.py
Per-subject + group-mean Baseline -> Post-treatment scatter for each of the
5 clinical scales, n=17 trimodal cohort.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "clinical" / "scored_wide_nf1nf2_17.csv"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCALES = {
    "PAI_BOR": "PAI-BOR",
    "PANAS_NegAffect": "PANAS trait negative affect",
    "PANAS_PosAffect": "PANAS trait positive affect",
    "PHQ_9": "PHQ-9",
    "ZAN_BPD_SR": "ZAN-BPD-SR",
}
TIMEPOINTS = ["Baseline", "Post_treatment"]
LABELS = ["Baseline", "Post-treatment"]

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

wide = pd.read_csv(HERE.parent / "clinical" / "scored_wide_nf1nf2_17.csv")
x = np.arange(len(TIMEPOINTS))

for prefix, label in SCALES.items():
    cols = [f"{prefix}_{tp}" for tp in TIMEPOINTS]
    df = wide[cols]

    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    for _, row in df.iterrows():
        ax.plot(x, row.values, color=GRAY, alpha=0.45, linewidth=1.0,
                 marker="o", markersize=4, zorder=2)

    means = df.mean().values
    sems = df.sem().values
    ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7,
             zorder=3, label="group mean")
    ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11, color=INK)
    ax.set_xlim(-0.3, len(TIMEPOINTS) - 0.7)
    ax.set_ylabel(f"{label} score", fontsize=11, color=INK)
    ax.set_title(f"{label}: Baseline vs Post-treatment\nindividual subjects (n=17) + group mean ± SEM",
                  fontsize=12, fontweight="bold", color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=GRAY)
    ax.legend(frameon=False, fontsize=10, loc="upper right")

    plt.tight_layout()
    out = RESULTS_DIR / f"clinical_{prefix.lower()}_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
