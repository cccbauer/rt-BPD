#!/usr/bin/env python3
"""
lmm_fox_mpfc_putamen.py
Linear mixed model (random intercept per subject) testing whether Fox-MPFC
to putamen connectivity (2 clusters from the PAIBOR/ZANBPD correlation
contrast) differs across the 5 rest conditions, n=17 trimodal cohort.
Same design as lmm_fox_mpfc_pcc.py: reference level = rest_nf1_pre so the
nf2_post coefficient gives the nf1_pre vs nf2_post contrast directly.
"""
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy import stats as spstats

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "fmri" / "fox_mpfc_putamen"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
# cluster002 = putamen (confirmed); cluster001 = other cluster from the same
# PAIBOR/ZANBPD correlation contrast, identity unconfirmed (its centroid,
# MNI ~[31, 13, -46], is too inferior for putamen -- possibly cerebellum).
CLUSTER_LABELS = {"cluster001": "cluster001 (unconfirmed region)", "cluster002": "Putamen"}
CLUSTERS = list(CLUSTER_LABELS)

all_lines = []

for cl in CLUSTERS:
    label = CLUSTER_LABELS[cl]
    df = pd.read_csv(DATA_DIR / f"fox_mpfc_putamen_{cl}_long.csv")
    df["condition"] = pd.Categorical(df["condition"], categories=CONDS, ordered=True)

    full_ml = smf.mixedlm(
        'connectivity ~ C(condition, Treatment(reference="rest_nf1_pre"))',
        data=df, groups=df["subject"],
    ).fit(reml=False)
    full_reml = smf.mixedlm(
        'connectivity ~ C(condition, Treatment(reference="rest_nf1_pre"))',
        data=df, groups=df["subject"],
    ).fit(reml=True)
    null_ml = smf.mixedlm("connectivity ~ 1", data=df, groups=df["subject"]).fit(reml=False)

    lr_stat = 2 * (full_ml.llf - null_ml.llf)
    df_diff = full_ml.df_modelwc - null_ml.df_modelwc
    lr_p = spstats.chi2.sf(lr_stat, df_diff)

    lines = []
    lines.append("=" * 70)
    lines.append(f"LMM: Fox-MPFC to {label} ({cl}) connectivity ~ condition")
    lines.append("(Treatment, ref=rest_nf1_pre) + (1|subject)")
    lines.append("=" * 70)
    lines.append(str(full_reml.summary()))
    lines.append("")
    lines.append("-" * 70)
    lines.append("Omnibus likelihood-ratio test (condition effect overall)")
    lines.append("-" * 70)
    lines.append(f"LR chi2({df_diff:.0f}) = {lr_stat:.4f}, p = {lr_p:.6f}")
    lines.append("")
    lines.append("-" * 70)
    lines.append("Specific contrast of interest: rest_nf1_pre vs rest_nf2_post")
    lines.append("-" * 70)
    row = full_reml.params.index[["rest_nf2_post" in i for i in full_reml.params.index]]
    for r in row:
        lines.append(f"{r}: coef={full_reml.params[r]:.4f}  "
                      f"se={full_reml.bse[r]:.4f}  "
                      f"p={full_reml.pvalues[r]:.6f}")
    lines.append("")

    print("\n".join(lines))
    all_lines.extend(lines)

out = RESULTS_DIR / "lmm_fox_mpfc_putamen_summary.txt"
with open(out, "w") as f:
    f.write("\n".join(all_lines))
print(f"Saved: {out}")
