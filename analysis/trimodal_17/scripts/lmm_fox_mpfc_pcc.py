#!/usr/bin/env python3
"""
lmm_fox_mpfc_pcc.py
Linear mixed model (random intercept per subject) testing whether Fox-MPFC to
PCC (cluster004) connectivity differs across the 5 rest conditions, n=17
trimodal cohort. Reference level = rest_nf1_pre so the nf2_post coefficient
directly gives the nf1_pre vs nf2_post contrast requested.
"""
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "fmri" / "fox_mpfc_pcc" / "fox_mpfc_pcc_long.csv"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
df["condition"] = pd.Categorical(df["condition"], categories=CONDS, ordered=True)

# -- Full model: connectivity ~ condition (Treatment-coded, ref=nf1_pre), random intercept per subject
full_ml = smf.mixedlm(
    'connectivity ~ C(condition, Treatment(reference="rest_nf1_pre"))',
    data=df, groups=df["subject"],
).fit(reml=False)

full_reml = smf.mixedlm(
    'connectivity ~ C(condition, Treatment(reference="rest_nf1_pre"))',
    data=df, groups=df["subject"],
).fit(reml=True)

# -- Null model (intercept + random effect only) for the omnibus LR test
null_ml = smf.mixedlm("connectivity ~ 1", data=df, groups=df["subject"]).fit(reml=False)

lr_stat = 2 * (full_ml.llf - null_ml.llf)
df_diff = full_ml.df_modelwc - null_ml.df_modelwc
lr_p = sm.stats.stattools.stats.chi2.sf(lr_stat, df_diff) if hasattr(sm.stats.stattools, "stats") else None
from scipy import stats as spstats
lr_p = spstats.chi2.sf(lr_stat, df_diff)

with open(RESULTS_DIR / "lmm_fox_mpfc_pcc_summary.txt", "w") as f:
    f.write("=" * 70 + "\n")
    f.write("LMM: connectivity ~ condition (Treatment, ref=rest_nf1_pre) + (1|subject)\n")
    f.write("=" * 70 + "\n\n")
    f.write(str(full_reml.summary()))
    f.write("\n\n")
    f.write("-" * 70 + "\n")
    f.write("Omnibus likelihood-ratio test (condition effect overall)\n")
    f.write("-" * 70 + "\n")
    f.write(f"LR chi2({df_diff:.0f}) = {lr_stat:.4f}, p = {lr_p:.6f}\n\n")
    f.write("-" * 70 + "\n")
    f.write("Specific contrast of interest: rest_nf1_pre vs rest_nf2_post\n")
    f.write("(this is the coefficient for C(...)[T.rest_nf2_post] above,\n")
    f.write(" since rest_nf1_pre is the reference level)\n")
    f.write("-" * 70 + "\n")
    row = full_reml.params.index[["rest_nf2_post" in i for i in full_reml.params.index]]
    for r in row:
        f.write(f"{r}: coef={full_reml.params[r]:.4f}  "
                 f"se={full_reml.bse[r]:.4f}  "
                 f"p={full_reml.pvalues[r]:.6f}\n")

print(open(RESULTS_DIR / "lmm_fox_mpfc_pcc_summary.txt").read())
