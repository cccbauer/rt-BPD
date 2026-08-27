#!/usr/bin/env python3
"""
plot_aperiodic_central_slope.py
For each ROI whose 1/f aperiodic exponent contrast survives FDR
correction (lmm_aperiodic.py: frontal p_fdr=.00036, central
p_fdr=.00046, parietal p_fdr=.0033; occipital n.s. p_fdr=.083, skipped)
-- replaces the plain exponent-vs-condition line plot with:
  - left: real group-average log-log spectrum + fitted 1/f slope line
    for each of the 4 rest conditions (nf1_pre/post, nf2_pre/post),
    n=17 (aperiodic_deck/group_spectrum_{roi}*.json, produced on the
    cluster by extract_group_spectrum_central.py /
    extract_group_spectrum_frontal_parietal.py).
  - right: whole-scalp topomap of the per-channel exponent for each
    condition (eeg/eeg_aperiodic_topo_long.csv), this ROI's channels
    circled, stacked in temporal order, with a single nf1_pre vs
    nf2_post significance bracket spanning the full stack -- that's
    the actual tested/FDR-corrected contrast (the omnibus condition
    effect from the LMM), not a per-adjacent-step test, so results/
    lmm_aperiodic_summary.csv's nf1pre_vs_nf2post_p_fdr is what's shown.

Output: results/aperiodic_{roi}_scatter.png for each ROI.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
APERIODIC_DIR = HERE.parent / "aperiodic_deck"
EEG_DIR = HERE.parent / "eeg"
RESULTS_DIR = HERE.parent / "results"

INK = "#0b0b0b"
GRAY = "#898781"
BASELINE = "#c3c2b7"

ROI_CHANNELS = {
    "frontal":  ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8", "FC1", "FC2", "FC5", "FC6"],
    "central":  ["C3", "C4", "Cz", "T7", "T8"],
    "parietal": ["P3", "P4", "Pz", "P7", "P8", "CP1", "CP2", "CP5", "CP6"],
}
# where each ROI's 4-condition group-spectrum json lives (central's predates
# the frontal/parietal extraction and kept its original filename)
SPECTRUM_JSON = {
    "frontal": "group_spectrum_frontal_4cond.json",
    "central": "group_spectrum_central.json",
    "parietal": "group_spectrum_parietal_4cond.json",
}

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]
# cool -> hot, matching the deck's convention that steeper/later = hotter
COLORS = ["#3a6fb0", "#5fa8a0", "#d97b29", "#c23b22"]


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


# whole-scalp per-channel exponent, per condition (group mean) -- shared
# across ROIs, only the highlighted-channel mask changes
long = pd.read_csv(EEG_DIR / "eeg_aperiodic_topo_long.csv")
long = long[long["exponent"] != ""].copy()
long["exponent"] = pd.to_numeric(long["exponent"])
channels = sorted(long["channel"].unique())
topo_by_cond = {
    cond: long[long["condition"] == cond].groupby("channel")["exponent"].mean().reindex(channels).values
    for cond in CONDS
}
vmin = min(v.min() for v in topo_by_cond.values())
vmax = max(v.max() for v in topo_by_cond.values())

montage = mne.channels.make_standard_montage("standard_1020")
info = mne.create_info(ch_names=channels, sfreq=250.0, ch_types="eeg")
info.set_montage(montage, on_missing="ignore")

# the tested contrast is nf1_pre vs nf2_post (LMM in lmm_aperiodic.py),
# FDR-corrected across the 4 ROIs -- not a per-adjacent-step test
lmm_summary = pd.read_csv(RESULTS_DIR / "lmm_aperiodic_summary.csv").set_index("measure")

for roi, roi_channels in ROI_CHANNELS.items():
    spectrum_path = APERIODIC_DIR / SPECTRUM_JSON[roi]
    if not spectrum_path.exists():
        print(f"SKIP {roi}: {spectrum_path} not found")
        continue
    with open(spectrum_path) as f:
        d = json.load(f)

    freqs = np.array(d["freqs"])
    fit_mask = (freqs > 0) & (freqs <= 40.0)
    ff = freqs[(freqs >= 2.0) & (freqs <= 40.0)]

    p_fdr = lmm_summary.loc[f"aperiodic_{roi}", "nf1pre_vs_nf2post_p_fdr"]

    central_mask = np.array([c in roi_channels for c in channels])

    fig = plt.figure(figsize=(13.5, 7))
    ax = fig.add_axes([0.055, 0.09, 0.46, 0.82])
    for cond, label, color in zip(CONDS, LABELS, COLORS):
        psd = np.array(d[f"{cond}_psd"])
        ax.loglog(freqs[fit_mask], psd[fit_mask], color=color, lw=1.6, alpha=0.55, zorder=2)
        offset, exponent = d[f"{cond}_aperiodic_params"]
        ap_fit = 10 ** offset / ff ** exponent
        ax.loglog(ff, ap_fit, color=color, lw=2.8, zorder=3,
                   label=f"{label}  (χ={exponent:.2f})")

    ax.set_xlim(freqs[fit_mask].min(), 45)
    ax.set_xlabel("frequency (Hz)", fontsize=12, color=INK)
    ax.set_ylabel("power (µV²/Hz)", fontsize=12, color=INK)
    ax.set_title(f"{roi.capitalize()} ROI: 1/f aperiodic slope across rest conditions\n"
                 "real group-average spectrum + fitted aperiodic line (n=17)",
                 fontsize=13, fontweight="bold", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=11, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=GRAY)

    topo_x, topo_w, topo_h = 0.60, 0.24, 0.155
    topo_ys = [0.775, 0.535, 0.295, 0.055]
    im = None
    for cond, label, color, y in zip(CONDS, LABELS, COLORS, topo_ys):
        tax = fig.add_axes([topo_x, y, topo_w, topo_h])
        im, _ = mne.viz.plot_topomap(
            topo_by_cond[cond], info, axes=tax, show=False, cmap="YlOrRd",
            vlim=(vmin, vmax), contours=4,
            mask=central_mask, mask_params=dict(marker="o", markerfacecolor="none",
                                                 markeredgecolor=INK, markersize=6, markeredgewidth=1.3),
        )
        tax.set_title(label, fontsize=11, fontweight="bold", color=color)

    # single significance bracket spanning nf1_pre (top) to nf2_post (bottom)
    # -- the actual tested/FDR-corrected LMM contrast, not a per-step test
    bracket_x = topo_x + topo_w + 0.02
    y_top, y_bot = topo_ys[0] + topo_h / 2, topo_ys[-1] + topo_h / 2
    fig.lines.append(plt.Line2D([bracket_x, bracket_x], [y_bot, y_top],
                                 transform=fig.transFigure, color=INK, linewidth=1.4))
    fig.lines.append(plt.Line2D([bracket_x - 0.01, bracket_x], [y_top, y_top],
                                 transform=fig.transFigure, color=INK, linewidth=1.4))
    fig.lines.append(plt.Line2D([bracket_x - 0.01, bracket_x], [y_bot, y_bot],
                                 transform=fig.transFigure, color=INK, linewidth=1.4))
    fig.text(bracket_x + 0.012, (y_top + y_bot) / 2, sig_stars(p_fdr),
              fontsize=18, fontweight="bold", color=INK, va="center", ha="left")
    fig.text(bracket_x + 0.012, (y_top + y_bot) / 2 - 0.05, f"p_fdr={p_fdr:.4f}",
              fontsize=9, color=GRAY, va="center", ha="left")
    fig.text(bracket_x + 0.012, (y_top + y_bot) / 2 - 0.075, "nf1_pre vs nf2_post",
              fontsize=9, color=GRAY, va="center", ha="left")

    cb_ax = fig.add_axes([0.965, 0.30, 0.015, 0.4])
    cb = plt.colorbar(im, cax=cb_ax)
    cb.set_label("1/f exponent χ", fontsize=10, color=INK)

    fig.text(topo_x, 0.965, "Whole-scalp exponent by timepoint "
              f"({roi}-ROI channels circled)",
              fontsize=11.5, fontweight="bold", color=INK)
    fig.text(topo_x, 0.005, f"Bracket: LMM nf1_pre vs nf2_post contrast, FDR-corrected across "
              f"4 ROIs ({roi} ROI, n=17)  •  *** p<.001  ** p<.01  * p<.05  n.s. not significant  "
              "•  scripts/lmm_aperiodic.py", fontsize=8.5, color=GRAY)

    out = RESULTS_DIR / f"aperiodic_{roi}_scatter.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}  (nf1_pre vs nf2_post p_fdr={p_fdr:.6f}, {sig_stars(p_fdr)})")
