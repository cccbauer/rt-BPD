#!/usr/bin/env python3
"""
analyze_motion_qc.py
Motion QC for the trimodal_17 fMRI findings:
  1. Mean framewise displacement (FD) across the 5 rest conditions --
     does motion itself vary systematically with condition/session?
  2. Does motion (mean FD, or its pre/post change) confound the
     headline connectivity findings (MPFC-PCC, MPFC-lDLPFC,
     MPFC-ACC/mid-frontal, MPFC-precuneus)? Tests both:
     (a) raw connectivity vs raw mean FD, per condition
     (b) connectivity CHANGE vs FD CHANGE (same contrasts already used
         for each cluster's headline result)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as spstats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["loc", "nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]

fd = pd.read_csv(ROOT / "fmri" / "motion_qc" / "mean_fd_wide.csv")

lines = ["=" * 70, "Motion QC: mean framewise displacement (FD), n=17", "=" * 70]

# -- 1. Does FD itself change across conditions? --
long = fd.melt(id_vars="subject", value_vars=CONDS, var_name="condition", value_name="fd")
long["condition"] = pd.Categorical(long["condition"], categories=CONDS, ordered=True)
full_reml = smf.mixedlm('fd ~ C(condition, Treatment(reference="rest_nf1_pre"))',
                          data=long, groups=long["subject"]).fit(reml=True)
full_ml = smf.mixedlm('fd ~ C(condition, Treatment(reference="rest_nf1_pre"))',
                        data=long, groups=long["subject"]).fit(reml=False)
null_ml = smf.mixedlm("fd ~ 1", data=long, groups=long["subject"]).fit(reml=False)
lr = 2 * (full_ml.llf - null_ml.llf)
dfdiff = full_ml.df_modelwc - null_ml.df_modelwc
lr_p = spstats.chi2.sf(lr, dfdiff)
row = [i for i in full_reml.params.index if "rest_nf2_post" in i][0]
lines.append(f"\n1. Omnibus LR chi2({dfdiff:.0f})={lr:.4f}, p={lr_p:.4f}")
lines.append(f"   nf1_pre vs nf2_post: coef={full_reml.params[row]:.4f}  p={full_reml.pvalues[row]:.4f}")
main_p = lr_p
contrast_p = full_reml.pvalues[row]

# -- plot: FD across conditions --
x = np.arange(len(CONDS))
fig, ax = plt.subplots(figsize=(8, 5.5))
for _, r in fd.iterrows():
    ax.plot(x, r[CONDS].values, color=GRAY, alpha=0.4, linewidth=1.0, marker="o", markersize=4, zorder=2)
means = fd[CONDS].mean().values
sems = fd[CONDS].sem().values
ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7, zorder=3, label="group mean")
ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)
ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=11, color=INK)
ax.set_ylabel("Mean framewise displacement (mm)", fontsize=11, color=INK)
ax.set_title(f"Mean FD across rest conditions (n=17)\nomnibus p={main_p:.3f}, nf1_pre vs nf2_post p={contrast_p:.3f}",
              fontsize=12, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE); ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
ax.legend(frameon=False, fontsize=10, loc="upper right")
plt.tight_layout()
out = RESULTS_DIR / "motion_fd_by_condition.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out}")

# -- 2. Does motion confound the headline clusters? --
CLUSTERS = {
    "fmri_mpfc_pcc": (ROOT / "fmri" / "fox_mpfc_pcc" / "fox_mpfc_pcc_wide.csv", "rest_nf1_pre", "rest_nf2_post"),
    "fox_mpfc_ldlpfc": (ROOT / "fmri" / "fox_mpfc_ldlpfc" / "fox_mpfc_ldlpfc_wide.csv", "rest_loc", "rest_nf2_post"),
    "fox_mpfc_precuneus": (ROOT / "fmri" / "fox_mpfc_precuneus" / "fox_mpfc_precuneus_wide.csv", "rest_nf1_pre", "rest_nf2_post"),
    "fox_mpfc_accmidfrontal": (ROOT / "fmri" / "fox_mpfc_accmidfrontal" / "fox_mpfc_accmidfrontal_wide.csv", "rest_nf1_pre", "rest_nf2_post"),
}

lines.append("\n" + "-" * 70)
lines.append("2. Motion confound check per cluster")
lines.append("-" * 70)

fig2, axes = plt.subplots(1, len(CLUSTERS), figsize=(20, 4.5))
for ax2, (name, (path, pre, post)) in zip(axes, CLUSTERS.items()):
    df = pd.read_csv(path)
    df["subject"] = df["subject"].astype(str)
    merged = df.merge(fd, on="subject", suffixes=("_conn", "_fd"))
    merged["conn_change"] = merged[f"{post}_conn"] - merged[f"{pre}_conn"]
    merged["fd_change"] = merged[f"{post}_fd"] - merged[f"{pre}_fd"]

    # raw connectivity vs raw FD, pooled across both timepoints
    conn_raw = pd.concat([merged[f"{pre}_conn"], merged[f"{post}_conn"]])
    fd_raw = pd.concat([merged[f"{pre}_fd"], merged[f"{post}_fd"]])
    r_raw, p_raw = spstats.pearsonr(conn_raw, fd_raw)

    # change vs change (the actual confound test for each headline result)
    r_chg, p_chg = spstats.pearsonr(merged["conn_change"], merged["fd_change"])

    lines.append(f"{name}: raw connectivity vs raw FD  r={r_raw:.3f} p={p_raw:.4f}  (n={len(conn_raw)})")
    lines.append(f"{name}: connectivity CHANGE vs FD CHANGE  r={r_chg:.3f} p={p_chg:.4f}  (n={len(merged)})")

    ax2.scatter(merged["fd_change"], merged["conn_change"], color=BLUE, s=40, alpha=0.8)
    m, b0 = np.polyfit(merged["fd_change"], merged["conn_change"], 1)
    xs = np.linspace(merged["fd_change"].min(), merged["fd_change"].max(), 50)
    ax2.plot(xs, m * xs + b0, color=GRAY, linewidth=1.5)
    ax2.axhline(0, color=BASELINE, linewidth=0.8)
    ax2.axvline(0, color=BASELINE, linewidth=0.8)
    ax2.set_title(f"{name}\nr={r_chg:.2f}, p={p_chg:.3f}", fontsize=10, fontweight="bold", color=INK)
    ax2.set_xlabel("FD change", fontsize=9, color=INK)
    ax2.set_ylabel("Connectivity change", fontsize=9, color=INK)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.tick_params(colors=GRAY, labelsize=8)

fig2.suptitle("Motion confound check: connectivity change vs FD change (same contrast as each cluster's headline result)",
              fontsize=12, fontweight="bold", color=INK)
plt.tight_layout()
out2 = RESULTS_DIR / "motion_confound_check.png"
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"Saved: {out2}")

lines.append("")
print("\n".join(lines))
out_txt = RESULTS_DIR / "motion_qc_summary.txt"
with open(out_txt, "w") as f:
    f.write("\n".join(lines))
print(f"Saved: {out_txt}")
