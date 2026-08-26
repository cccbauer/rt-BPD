#!/usr/bin/env python3
"""
plot_aperiodic_topo.py
Topomap visualization of the 1/f aperiodic exponent nf1_pre->nf2_post
change, per channel (31-channel actiCap layout), n=17. Complements the
4-ROI bar/scatter plots in extract_aperiodic.py / plot_aperiodic.py with
a whole-scalp view of the same effect.

Two panels: (1) group-mean change (nf2_post - nf1_pre) per channel,
(2) per-channel paired t-statistic for that change, so the reader can
see both effect size and where it's actually reliable.

Reads eeg/eeg_aperiodic_topo_long.csv (pulled from the cluster after
running extract_aperiodic_topo.py there).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as spstats
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EEG_DIR = ROOT / "eeg"
RESULTS_DIR = ROOT / "results"

INK = "#0b0b0b"
GRAY = "#898781"

long = pd.read_csv(EEG_DIR / "eeg_aperiodic_topo_long.csv")
long = long[long["exponent"] != ""].copy()
long["exponent"] = pd.to_numeric(long["exponent"])

wide = long.pivot_table(index=["subject", "channel"], columns="condition", values="exponent").reset_index()
wide = wide.dropna(subset=["rest_nf1_pre", "rest_nf2_post"])
wide["change"] = wide["rest_nf2_post"] - wide["rest_nf1_pre"]

channels = sorted(wide["channel"].unique())
mean_change = wide.groupby("channel")["change"].mean().reindex(channels).values
tvals, pvals = [], []
for ch in channels:
    d = wide.loc[wide["channel"] == ch, "change"].values
    t, p = spstats.ttest_1samp(d, 0)
    tvals.append(t)
    pvals.append(p)
tvals = np.array(tvals)
pvals = np.array(pvals)

# Build montage/info matching these channel names for topomap plotting
montage = mne.channels.make_standard_montage("standard_1020")
info = mne.create_info(ch_names=channels, sfreq=250.0, ch_types="eeg")
info.set_montage(montage, on_missing="warn")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

# All 31 channels show a positive change -> sequential "hot" colormap
# (pale->red) rather than a diverging one; every channel is increasing,
# not split between increase/decrease.
HOT_CMAP = "YlOrRd"

vmax = mean_change.max()
im1, cn1 = mne.viz.plot_topomap(mean_change, info, axes=axes[0], show=False,
                                 cmap=HOT_CMAP, vlim=(0, vmax),
                                 contours=4)
axes[0].set_title("Mean change in 1/f exponent\n(nf2_post - nf1_pre)", fontsize=11,
                   fontweight="bold", color=INK)
cb1 = plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.06)
cb1.set_label("Δ exponent", fontsize=9, color=INK)

sig_mask = pvals < 0.05
tmax = tvals.max()
im2, cn2 = mne.viz.plot_topomap(tvals, info, axes=axes[1], show=False,
                                 cmap=HOT_CMAP, vlim=(0, tmax),
                                 contours=4,
                                 mask=sig_mask, mask_params=dict(marker="o", markerfacecolor="w",
                                                                  markeredgecolor="k", markersize=6))
axes[1].set_title("Paired t-statistic\n(nf1_pre vs nf2_post, per channel)", fontsize=11,
                   fontweight="bold", color=INK)
cb2 = plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.06)
cb2.set_label("t (n=17)", fontsize=9, color=INK)

fig.suptitle("1/f aperiodic exponent: whole-scalp view of the nf1_pre -> nf2_post increase\n"
             "(marked electrodes: uncorrected p<0.05; ROI-averaged frontal/central/parietal survive FDR)",
             fontsize=12, fontweight="bold", color=INK)
plt.tight_layout()
out = RESULTS_DIR / "aperiodic_topomap.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

# also dump the per-channel numbers for the record
out_csv = RESULTS_DIR / "aperiodic_topo_per_channel.csv"
pd.DataFrame({"channel": channels, "mean_change": mean_change, "t": tvals, "p": pvals}).sort_values("p").to_csv(out_csv, index=False)
print(f"Saved: {out_csv}")
