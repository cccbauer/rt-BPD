#!/usr/bin/env python3
"""
plot_aperiodic.py
Per-subject + group-mean scatter of the 1/f aperiodic exponent across
the 4 rest conditions, per ROI, n=17 trimodal cohort.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

mne.set_log_level("ERROR")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _sig_annotate import add_sig_bracket

# Same ROI channel lists as extract_aperiodic.py -- redefined here (rather
# than imported) so this script doesn't need the cluster-only fooof/mne_io
# extraction dependencies, just for the locator-topomap inset.
ROI_CHANNELS = {
    "frontal":   ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8", "FC1", "FC2", "FC5", "FC6"],
    "central":   ["C3", "C4", "Cz", "T7", "T8"],
    "parietal":  ["P3", "P4", "Pz", "P7", "P8", "CP1", "CP2", "CP5", "CP6"],
    "occipital": ["O1", "O2", "Oz", "POz"],
}
ALL_CHANNELS = sorted(set().union(*ROI_CHANNELS.values()) | {"TP9", "TP10", "Cz"})
STD_MONTAGE = mne.channels.make_standard_montage("standard_1020")


def add_roi_locator(fig, rect, roi):
    """Small head-outline inset showing which electrodes make up this ROI."""
    ax = fig.add_axes(rect)
    chs = ALL_CHANNELS
    info = mne.create_info(ch_names=chs, sfreq=250.0, ch_types="eeg")
    info.set_montage(STD_MONTAGE, on_missing="ignore")
    data = np.array([1.0 if c in ROI_CHANNELS[roi] else 0.0 for c in chs])
    mask = data > 0
    mne.viz.plot_topomap(
        data, info, axes=ax, show=False, cmap="Oranges", vlim=(0, 1.4), contours=0,
        mask=mask, mask_params=dict(marker="o", markerfacecolor=INK, markeredgecolor=INK, markersize=4),
        sensors=True,
    )
    ax.set_title(f"{roi}\nchannels", fontsize=9.5, color=INK, fontweight="bold")

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]
# frontal/central/parietal excluded: all 3 FDR-significant ROIs are now
# built by plot_aperiodic_central_slope.py (real spectrum + fitted slope
# line per condition + topomaps, not an exponent-value line plot) --
# don't overwrite them here. Only occipital (n.s.) still uses this script.
ROIS = ["occipital"]

GRAY = "#898781"
HOT = "#d97b29"  # aperiodic exponent increases -> hot color for the group-mean trend
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

# nf1_pre vs nf2_post contrast, FDR-corrected p (from lmm_aperiodic.py)
CONTRAST_P_FDR = {
    "frontal": 0.000361, "central": 0.000464,
    "parietal": 0.003285, "occipital": 0.082914,
}

x = np.arange(len(CONDS))

for roi in ROIS:
    path = EEG_DIR / f"eeg_aperiodic_{roi}_wide.csv"
    if not path.exists():
        print(f"SKIP (not found): {path}")
        continue
    df = pd.read_csv(path)

    fig = plt.figure(figsize=(10, 5.5))
    ax = fig.add_axes([0.09, 0.11, 0.63, 0.78])
    add_roi_locator(fig, [0.76, 0.33, 0.22, 0.40], roi)
    for _, row in df.iterrows():
        ax.plot(x, row[CONDS].values.astype(float), color=GRAY, alpha=0.45, linewidth=1.0,
                 marker="o", markersize=4, zorder=2)

    means = df[CONDS].astype(float).mean().values
    sems = df[CONDS].astype(float).sem().values
    ax.plot(x, means, color=HOT, linewidth=2.5, marker="o", markersize=7,
             zorder=3, label="group mean")
    ax.fill_between(x, means - sems, means + sems, color=HOT, alpha=0.15, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=11, color=INK)
    ax.set_ylabel(f"{roi} 1/f aperiodic exponent", fontsize=11, color=INK)
    ax.set_title(f"{roi.capitalize()} 1/f aperiodic exponent across rest conditions\n"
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
    add_sig_bracket(ax, 0, 3, bracket_y, CONTRAST_P_FDR[roi])

    out = RESULTS_DIR / f"aperiodic_{roi}_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
