#!/usr/bin/env python3
"""
stats_fox_mpfc_accmidfrontal.py
Fox-MPFC to ACC/mid-frontal (MNI [-32,22,60]; from the "rest_nf1_pre(-1)+
rest_nf2_post(1) correlated with ZAN-BPD-SR change" REX extraction --
5 clusters total, this is cluster004) connectivity across the 5 rest
conditions, n=17 trimodal cohort.

  1. LMM (same design as the other fox_mpfc_* clusters).
  2. Direct replication of the discovery correlation: does the
     rest_nf1_pre -> rest_nf2_post connectivity CHANGE correlate with
     ZAN-BPD-SR change (the exact contrast/covariate this cluster was
     found with in CONN)?
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as spstats

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "fmri" / "fox_mpfc_accmidfrontal"
CLINICAL = HERE.parent / "clinical" / "scored_wide_nf1nf2_17.csv"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]

wide = pd.read_csv(DATA_DIR / "fox_mpfc_accmidfrontal_wide.csv")
long = pd.read_csv(DATA_DIR / "fox_mpfc_accmidfrontal_long.csv")
long["condition"] = pd.Categorical(long["condition"], categories=CONDS, ordered=True)

lines = []
lines.append("=" * 70)
lines.append("Fox-MPFC to ACC/mid-frontal (MNI [-32,22,60])")
lines.append(f"n={len(wide)} trimodal cohort")
lines.append("=" * 70)

# -- 1. LMM --
full_reml = smf.mixedlm(
    'connectivity ~ C(condition, Treatment(reference="rest_nf1_pre"))',
    data=long, groups=long["subject"],
).fit(reml=True)
full_ml = smf.mixedlm(
    'connectivity ~ C(condition, Treatment(reference="rest_nf1_pre"))',
    data=long, groups=long["subject"],
).fit(reml=False)
null_ml = smf.mixedlm("connectivity ~ 1", data=long, groups=long["subject"]).fit(reml=False)
lr_stat = 2 * (full_ml.llf - null_ml.llf)
df_diff = full_ml.df_modelwc - null_ml.df_modelwc
lr_p = spstats.chi2.sf(lr_stat, df_diff)

lines.append("")
lines.append("-" * 70)
lines.append("1. LMM: connectivity ~ condition (Treatment, ref=rest_nf1_pre) + (1|subject)")
lines.append("-" * 70)
lines.append(str(full_reml.summary()))
lines.append(f"\nOmnibus LR chi2({df_diff:.0f}) = {lr_stat:.4f}, p = {lr_p:.6f}")
row = [i for i in full_reml.params.index if "rest_nf2_post" in i]
nf2post_p = None
for r in row:
    nf2post_p = full_reml.pvalues[r]
    lines.append(f"rest_nf1_pre vs rest_nf2_post: coef={full_reml.params[r]:.4f}  "
                  f"se={full_reml.bse[r]:.4f}  p={full_reml.pvalues[r]:.6f}")

# -- 2. Replicate the discovery correlation: nf1_pre->nf2_post change vs ZANBPD change --
clinical = pd.read_csv(CLINICAL)
clinical["subject"] = clinical["bids_id"].str.replace("sub-", "", regex=False)
clinical["ZANBPD_change"] = clinical["ZAN_BPD_SR_Post_treatment"] - clinical["ZAN_BPD_SR_Baseline"]

merged = wide.merge(clinical[["subject", "ZANBPD_change"]], on="subject", how="inner")
merged["brain_change"] = merged["rest_nf2_post"] - merged["rest_nf1_pre"]

r, p = spstats.pearsonr(merged["brain_change"], merged["ZANBPD_change"])
rs, ps = spstats.spearmanr(merged["brain_change"], merged["ZANBPD_change"])

lines.append("")
lines.append("-" * 70)
lines.append("2. Discovery correlation: (rest_nf2_post - rest_nf1_pre) connectivity")
lines.append("   change vs ZAN-BPD-SR change")
lines.append("-" * 70)
lines.append(f"Pearson:  r={r:.4f}, p={p:.6f}  (n={len(merged)})")
lines.append(f"Spearman: r={rs:.4f}, p={ps:.6f}  (n={len(merged)})")
lines.append("")

print("\n".join(lines))
out = RESULTS_DIR / "stats_fox_mpfc_accmidfrontal_summary.txt"
with open(out, "w") as f:
    f.write("\n".join(lines))
print(f"\nSaved: {out}")
