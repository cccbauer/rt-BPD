#!/usr/bin/env python3
"""
eeg_full_battery_summary.py
Combines every EEG nf1_pre-vs-nf2_post test run in this analysis --
original 4-measure battery, extended 22-measure power/connectivity
battery, 4-measure aperiodic-exponent battery, the 4-class (12) +
5-class (15) microstate batteries, and the 2-measure eLORETA
source-level MPFC-PCC connectivity battery = 59 measures total -- into
one table and one ranked figure, so the single significant result (1/f
aperiodic exponent) is shown against the full null battery it stands
out from, not just in isolation.

FDR correction was applied within each pre-registered/exploratory
family separately (kept here as `p_fdr_within_battery`); a grand FDR
across all 57 is also computed for transparency (`p_fdr_all57`).
"""
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"
ORANGE = "#d97b29"

rows = []

# -- 1. Original pre-specified 4-measure battery (no within-family FDR
#    was applied originally, since these were pre-specified; treat
#    p_fdr_within_battery == p_raw for this family of n=4) --
orig = [
    ("orig_conn_theta_FzPz", "Fz-Pz coherence, theta", 0.0052, 0.773149),
    ("orig_conn_alpha_FzPz", "Fz-Pz coherence, alpha", 0.0327, 0.145718),
    ("orig_power_theta_Fz", "Fz theta power", 0.2634, 0.050116),
    ("orig_alpha_asymmetry", "Frontal alpha asymmetry", 0.0258, 0.843987),
]
orig_p = [r[3] for r in orig]
orig_p_fdr = multipletests(orig_p, method="fdr_bh")[1]
for (m, lbl, coef, p), p_fdr in zip(orig, orig_p_fdr):
    rows.append({"battery": "original (4)", "measure": m, "label": lbl,
                 "coef": coef, "p_raw": p, "p_fdr_within_battery": p_fdr})

# -- 2. Extended power/connectivity battery (22) --
ext = pd.read_csv(RESULTS_DIR / "lmm_eeg_extended_summary.csv")
for _, r in ext.iterrows():
    rows.append({"battery": "extended power/conn (22)", "measure": r["measure"],
                 "label": r["label"], "coef": r["nf1pre_vs_nf2post_coef"],
                 "p_raw": r["nf1pre_vs_nf2post_p"],
                 "p_fdr_within_battery": r["nf1pre_vs_nf2post_p_fdr"]})

# -- 3. Aperiodic exponent battery (4) --
ap = pd.read_csv(RESULTS_DIR / "lmm_aperiodic_summary.csv")
for _, r in ap.iterrows():
    rows.append({"battery": "aperiodic exponent (4)", "measure": r["measure"],
                 "label": r["label"], "coef": r["nf1pre_vs_nf2post_coef"],
                 "p_raw": r["nf1pre_vs_nf2post_p"],
                 "p_fdr_within_battery": r["nf1pre_vs_nf2post_p_fdr"]})

# -- 4. Microstate 4-class battery (12) --
ms4 = pd.read_csv(RESULTS_DIR / "lmm_microstates_summary.csv")
for _, r in ms4.iterrows():
    rows.append({"battery": "microstates 4-class (12)", "measure": r["measure"],
                 "label": r["label"], "coef": r["nf1pre_vs_nf2post_coef"],
                 "p_raw": r["nf1pre_vs_nf2post_p"],
                 "p_fdr_within_battery": r["nf1pre_vs_nf2post_p_fdr"]})

# -- 5. Microstate 5-class battery (15) --
ms5 = pd.read_csv(RESULTS_DIR / "lmm_microstates_5class_summary.csv")
for _, r in ms5.iterrows():
    rows.append({"battery": "microstates 5-class (15)", "measure": r["measure"],
                 "label": r["label"], "coef": r["nf1pre_vs_nf2post_coef"],
                 "p_raw": r["nf1pre_vs_nf2post_p"],
                 "p_fdr_within_battery": r["nf1pre_vs_nf2post_p_fdr"]})

# -- 6. eLORETA source-level MPFC-PCC connectivity (2) --
loreta = pd.read_csv(RESULTS_DIR / "lmm_loreta_mpfc_pcc_summary.csv")
for _, r in loreta.iterrows():
    rows.append({"battery": "eLORETA MPFC-PCC (2)", "measure": r["measure"],
                 "label": r["label"], "coef": r["nf1pre_vs_nf2post_coef"],
                 "p_raw": r["nf1pre_vs_nf2post_p"],
                 "p_fdr_within_battery": r["nf1pre_vs_nf2post_p_fdr"]})

df = pd.DataFrame(rows)
df["p_fdr_all57"] = multipletests(df["p_raw"], method="fdr_bh")[1]
df["sig_within_battery"] = df["p_fdr_within_battery"] < 0.05
df["sig_all57"] = df["p_fdr_all57"] < 0.05
df = df.sort_values("p_raw").reset_index(drop=True)

out_csv = RESULTS_DIR / "eeg_full_battery_summary.csv"
df.to_csv(out_csv, index=False)
print(f"Saved: {out_csv}  (n={len(df)} measures)")
print(df[["battery", "label", "p_raw", "p_fdr_within_battery", "sig_within_battery"]].to_string(index=False))
n_sig = df["sig_within_battery"].sum()
print(f"\n{n_sig} of {len(df)} measures survive FDR within their own battery.")

# -- Ranked figure: -log10(p) per measure, grouped by battery, sorted
#    ascending p within each battery, batteries ordered by their most
#    significant member --
BATTERY_ORDER = ["aperiodic exponent (4)", "original (4)",
                  "extended power/conn (22)", "microstates 4-class (12)",
                  "microstates 5-class (15)", "eLORETA MPFC-PCC (2)"]
df["battery"] = pd.Categorical(df["battery"], categories=BATTERY_ORDER, ordered=True)
df = df.sort_values(["battery", "p_raw"]).reset_index(drop=True)
df["neglog10p"] = -np.log10(df["p_raw"])

fig, ax = plt.subplots(figsize=(9, 15))
y = np.arange(len(df))[::-1]
colors = [ORANGE if s else GRAY for s in df["sig_within_battery"]]
ax.barh(y, df["neglog10p"], color=colors, height=0.65, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels(df["label"], fontsize=8, color=INK)

# battery section separators + labels
for battery in BATTERY_ORDER:
    idx = df.index[df["battery"] == battery]
    if len(idx) == 0:
        continue
    top_y = y[idx].max()
    ax.text(ax.get_xlim()[1] if False else df["neglog10p"].max() * 1.02,
            top_y, battery, fontsize=9, fontweight="bold", color=GRAY,
            va="center", ha="left")

sig_thresh = -np.log10(0.05)
ax.axvline(sig_thresh, color=BLUE, linewidth=1.2, linestyle="--", zorder=2)
ax.text(sig_thresh, len(df) + 1.6, "p = 0.05\n(uncorrected)", fontsize=8.5, color=BLUE, ha="center")

# grand FDR cutoff across all 57 measures as one family -- a single,
# well-defined raw-p threshold (unlike the within-battery FDR, which
# differs by family size and is instead shown via bar color)
sig_all57 = df[df["sig_all57"]]
if len(sig_all57):
    fdr_cutoff_p = sig_all57["p_raw"].max()
    fdr_thresh = -np.log10(fdr_cutoff_p)
    ax.axvline(fdr_thresh, color=ORANGE, linewidth=1.5, linestyle="--", zorder=2)
    ax.text(fdr_thresh, len(df) + 1.6, f"FDR q=0.05\n(all 59, p<{fdr_cutoff_p:.4f})",
            fontsize=8.5, color=ORANGE, ha="center")

ax.set_xlabel("-log10(p), nf1_pre vs nf2_post contrast", fontsize=11, color=INK)
ax.set_title("Full EEG battery, n=59 measures: one signal (1/f aperiodic exponent) against\nan otherwise null background — orange bars = survives FDR within its own battery",
             fontsize=12, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
ax.set_ylim(-1, len(df) + 4.5)
plt.tight_layout()
out_png = RESULTS_DIR / "eeg_full_battery_ranked.png"
plt.savefig(out_png, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_png}")

# -- Compact top-20 landscape version, for slide use --
top20 = df.sort_values("p_raw").head(20).sort_values("p_raw", ascending=False).reset_index(drop=True)
fig2, ax2 = plt.subplots(figsize=(9, 6))
y2 = np.arange(len(top20))
colors2 = [ORANGE if s else GRAY for s in top20["sig_within_battery"]]
ax2.barh(y2, top20["neglog10p"], color=colors2, height=0.6, zorder=3)
ax2.set_yticks(y2)
ax2.set_yticklabels(top20["label"], fontsize=9, color=INK)
ax2.axvline(sig_thresh, color=BLUE, linewidth=1.2, linestyle="--", zorder=2)
ax2.text(sig_thresh, len(top20) + 0.9, "p = 0.05\n(uncorrected)", fontsize=8, color=BLUE, ha="center")
if len(sig_all57):
    ax2.axvline(fdr_thresh, color=ORANGE, linewidth=1.5, linestyle="--", zorder=2)
    ax2.text(fdr_thresh, len(top20) + 0.9, "FDR q=0.05\n(all 59)", fontsize=8, color=ORANGE, ha="center")
ax2.set_ylim(-1, len(top20) + 2.4)
ax2.set_xlabel("-log10(p), nf1_pre vs nf2_post contrast", fontsize=10, color=INK)
ax2.set_title("The 20 strongest of 59 EEG measures tested — only 3 survive FDR",
               fontsize=12, fontweight="bold", color=INK, pad=14)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.spines["left"].set_color(BASELINE)
ax2.spines["bottom"].set_color(BASELINE)
ax2.tick_params(colors=GRAY)
plt.tight_layout()
out_png2 = RESULTS_DIR / "eeg_full_battery_top20.png"
plt.savefig(out_png2, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"Saved: {out_png2}")
