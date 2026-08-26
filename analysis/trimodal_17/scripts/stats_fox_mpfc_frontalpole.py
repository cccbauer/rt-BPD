#!/usr/bin/env python3
"""
stats_fox_mpfc_frontalpole.py
Fox-MPFC to frontal pole (cluster001, MNI [2,60,24]; from the same REX
extraction as fox_mpfc_pcc/cluster004, MNI [-20,-32,36]) connectivity
across the 5 rest conditions, n=17 trimodal cohort.

Replicates two contrasts already run in CONN on this cluster, in
addition to the same LMM used for fox_mpfc_pcc:

  1. Omnibus LMM (as in lmm_fox_mpfc_pcc.py) -- for consistency with the
     rest of this analysis.
  2. F-test on the sequential-adjacent-difference contrast matrix
     [[1,-1,0,0,0],[0,1,-1,0,0],[0,0,1,-1,0],[0,0,0,1,-1]] -- tests
     whether there's any change across the condition sequence, jointly
     across all 4 adjacent transitions. Implemented as a one-sample
     Hotelling's T^2 test on the per-subject contrast scores (the
     standard way to run a within-subject multi-contrast F-test; this
     is what CONN's repeated-measures GLM does under the hood for a
     within-subject contrast matrix).
  3. Directional linear-trend t-contrast [2,1,0,-1,-2] -- tests whether
     connectivity decreases (or increases) monotonically across
     loc->nf1_pre->nf1_post->nf2_pre->nf2_post, weighted toward the
     endpoints. One-sample t-test on the per-subject weighted sum.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from scipy import stats as spstats

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "fmri" / "fox_mpfc_frontalpole"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_loc", "rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]

wide = pd.read_csv(DATA_DIR / "fox_mpfc_frontalpole_wide.csv")
X = wide[CONDS].to_numpy()  # n_subjects x 5
n = X.shape[0]

lines = []
lines.append("=" * 70)
lines.append("Fox-MPFC to frontal pole (cluster001, MNI [2,60,24])")
lines.append(f"n={n} trimodal cohort")
lines.append("=" * 70)

# -- 1. LMM (same design as lmm_fox_mpfc_pcc.py) --
long = pd.read_csv(DATA_DIR / "fox_mpfc_frontalpole_long.csv")
long["condition"] = pd.Categorical(long["condition"], categories=CONDS, ordered=True)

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
for r in row:
    lines.append(f"rest_nf1_pre vs rest_nf2_post: coef={full_reml.params[r]:.4f}  "
                  f"se={full_reml.bse[r]:.4f}  p={full_reml.pvalues[r]:.6f}")

# -- 2. F-test on sequential-adjacent-difference contrast matrix (Hotelling's T^2) --
C = np.array([
    [1, -1, 0, 0, 0],
    [0, 1, -1, 0, 0],
    [0, 0, 1, -1, 0],
    [0, 0, 0, 1, -1],
], dtype=float)
scores = X @ C.T  # n x 4
p = C.shape[0]
mean_vec = scores.mean(axis=0)
cov = np.cov(scores, rowvar=False)
T2 = n * mean_vec @ np.linalg.solve(cov, mean_vec)
F_stat = ((n - p) / (p * (n - 1))) * T2
df1, df2 = p, n - p
F_p = spstats.f.sf(F_stat, df1, df2)

lines.append("")
lines.append("-" * 70)
lines.append("2. F-test: sequential adjacent-difference contrast matrix")
lines.append("   C = [[1,-1,0,0,0],[0,1,-1,0,0],[0,0,1,-1,0],[0,0,0,1,-1]]")
lines.append("   (Hotelling's T^2 on per-subject contrast scores, matching CONN's")
lines.append("   within-subject repeated-measures GLM for this contrast matrix)")
lines.append("-" * 70)
lines.append(f"Per-contrast mean scores (loc-nf1pre, nf1pre-nf1post, nf1post-nf2pre, nf2pre-nf2post):")
lines.append(f"  {mean_vec.round(4)}")
lines.append(f"Hotelling's T^2 = {T2:.4f}")
lines.append(f"F({df1},{df2}) = {F_stat:.4f}, p = {F_p:.6f}")

# -- 3. Directional linear-trend t-contrast [2,1,0,-1,-2] --
w = np.array([2, 1, 0, -1, -2], dtype=float)
trend_scores = X @ w
t_stat, t_p = spstats.ttest_1samp(trend_scores, popmean=0)

lines.append("")
lines.append("-" * 70)
lines.append("3. Directional t-contrast: linear trend [2, 1, 0, -1, -2]")
lines.append("   (one-sample t-test on per-subject weighted sum; positive t means")
lines.append("   connectivity decreases monotonically loc -> nf2_post)")
lines.append("-" * 70)
lines.append(f"Mean trend score = {trend_scores.mean():.4f} (SD={trend_scores.std(ddof=1):.4f})")
lines.append(f"t({n-1}) = {t_stat:.4f}, p = {t_p:.6f}")
lines.append("")

print("\n".join(lines))
out = RESULTS_DIR / "stats_fox_mpfc_frontalpole_summary.txt"
with open(out, "w") as f:
    f.write("\n".join(lines))
print(f"\nSaved: {out}")
