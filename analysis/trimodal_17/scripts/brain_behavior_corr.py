#!/usr/bin/env python3
"""
brain_behavior_corr.py
Correlates nf1_pre -> nf2_post brain/EEG change scores with
Baseline -> Post-treatment clinical change scores, n=17 trimodal cohort.
Pearson + Spearman for every brain-measure x clinical-scale pair, with
Benjamini-Hochberg FDR correction across the full test family (small n,
multiple comparisons).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as spstats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

# -- Brain/EEG change scores: rest_nf2_post - rest_nf1_pre --
BRAIN_SOURCES = {
    "fmri_mpfc_pcc": (ROOT / "fmri" / "fox_mpfc_pcc" / "fox_mpfc_pcc_wide.csv",
                       "subject", "rest_nf1_pre", "rest_nf2_post"),
    "eeg_conn_theta": (ROOT / "eeg" / "eeg_connectivity_theta_wide.csv",
                        "subject", "rest_nf1_pre", "rest_nf2_post"),
    "eeg_conn_alpha": (ROOT / "eeg" / "eeg_connectivity_alpha_wide.csv",
                        "subject", "rest_nf1_pre", "rest_nf2_post"),
    "eeg_theta_power": (ROOT / "eeg" / "eeg_theta_power_wide.csv",
                         "subject", "rest_nf1_pre", "rest_nf2_post"),
    "eeg_alpha_asymmetry": (ROOT / "eeg" / "eeg_alpha_asymmetry_wide.csv",
                             "subject", "rest_nf1_pre", "rest_nf2_post"),
}
# Extended battery (2026-08-26): regional band power, extra connectivity
# pairs, aperiodic exponent, microstate parameters -- added automatically
# if their extraction has completed (file exists).
for roi in ["frontal", "central", "parietal", "occipital"]:
    for band in ["delta", "theta", "alpha", "beta"]:
        BRAIN_SOURCES[f"power_{roi}_{band}"] = (
            ROOT / "eeg" / f"eeg_power_{roi}_{band}_wide.csv", "subject", "rest_nf1_pre", "rest_nf2_post")
    BRAIN_SOURCES[f"aperiodic_{roi}"] = (
        ROOT / "eeg" / f"eeg_aperiodic_{roi}_wide.csv", "subject", "rest_nf1_pre", "rest_nf2_post")
for pair in ["F3F4", "P3P4", "FzOz"]:
    for band in ["theta", "alpha"]:
        BRAIN_SOURCES[f"conn_{pair}_{band}"] = (
            ROOT / "eeg" / f"eeg_conn_{pair}_{band}_wide.csv", "subject", "rest_nf1_pre", "rest_nf2_post")
for lbl in "ABCD":
    for p in ["timecov", "meandurs", "occurrences"]:
        BRAIN_SOURCES[f"ms_{lbl}_{p}"] = (
            ROOT / "eeg" / f"eeg_ms_{lbl}_{p}_wide.csv", "subject", "rest_nf1_pre", "rest_nf2_post")

brain_change = pd.DataFrame({"subject": []})
for name, (path, idcol, pre, post) in BRAIN_SOURCES.items():
    if not path.exists():
        print(f"SKIP (not found): {path}")
        continue
    df = pd.read_csv(path)
    df["subject"] = df[idcol].astype(str).str.replace("sub-", "", regex=False)
    df[name] = pd.to_numeric(df[post], errors="coerce") - pd.to_numeric(df[pre], errors="coerce")
    brain_change = brain_change.merge(df[["subject", name]], on="subject", how="outer")

# -- Clinical change scores: Post_treatment - Baseline --
clinical = pd.read_csv(ROOT / "clinical" / "scored_wide_nf1nf2_17.csv")
clinical["subject"] = clinical["bids_id"].str.replace("sub-", "", regex=False)

SCALES = ["PAI_BOR", "PANAS_NegAffect", "PANAS_PosAffect", "PHQ_9", "ZAN_BPD_SR"]
for s in SCALES:
    clinical[f"{s}_change"] = clinical[f"{s}_Post_treatment"] - clinical[f"{s}_Baseline"]

merged = brain_change.merge(
    clinical[["subject"] + [f"{s}_change" for s in SCALES]], on="subject", how="inner"
)

brain_cols = [c for c in BRAIN_SOURCES if c in merged.columns]
clin_cols = [f"{s}_change" for s in SCALES]

results = []
for b in brain_cols:
    for c in clin_cols:
        sub = merged[[b, c]].dropna()
        if len(sub) < 4:
            continue
        r_p, p_p = spstats.pearsonr(sub[b], sub[c])
        r_s, p_s = spstats.spearmanr(sub[b], sub[c])
        results.append({"brain_measure": b, "clinical_scale": c, "n": len(sub),
                         "pearson_r": r_p, "pearson_p": p_p,
                         "spearman_r": r_s, "spearman_p": p_s})

res_df = pd.DataFrame(results)
res_df["pearson_p_fdr"] = multipletests(res_df["pearson_p"], method="fdr_bh")[1]
res_df["spearman_p_fdr"] = multipletests(res_df["spearman_p"], method="fdr_bh")[1]
res_df = res_df.sort_values("pearson_p")

out_csv = RESULTS_DIR / "brain_behavior_corr.csv"
res_df.to_csv(out_csv, index=False)
print(res_df.to_string(index=False))
print(f"\nSaved: {out_csv}")

# -- Scatterplots for FDR-significant pairs (either test) --
sig = res_df[(res_df["pearson_p_fdr"] < 0.05) | (res_df["spearman_p_fdr"] < 0.05)]
for _, row in sig.iterrows():
    b, c = row["brain_measure"], row["clinical_scale"]
    sub = merged[[b, c]].dropna()
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(sub[b], sub[c], color=BLUE, s=50, alpha=0.8, zorder=3)
    m, b0 = np.polyfit(sub[b], sub[c], 1)
    xs = np.linspace(sub[b].min(), sub[b].max(), 50)
    ax.plot(xs, m * xs + b0, color=GRAY, linewidth=2, zorder=2)
    ax.axhline(0, color=BASELINE, linewidth=1, zorder=0)
    ax.axvline(0, color=BASELINE, linewidth=1, zorder=0)
    ax.set_xlabel(f"{b} change (nf2_post - nf1_pre)", fontsize=10, color=INK)
    ax.set_ylabel(f"{c} (Post - Baseline)", fontsize=10, color=INK)
    ax.set_title(f"r={row['pearson_r']:.2f}, p_fdr={row['pearson_p_fdr']:.3f}",
                  fontsize=11, fontweight="bold", color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fname = RESULTS_DIR / f"brain_behavior_{b}_vs_{c}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {fname}")

if sig.empty:
    print("\nNo brain-behavior pairs survived FDR correction (p_fdr < 0.05).")
