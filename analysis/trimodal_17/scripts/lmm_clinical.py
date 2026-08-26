#!/usr/bin/env python3
"""
lmm_clinical.py
Linear mixed model (random intercept per subject) testing Baseline vs
Post-treatment change for each of the 5 clinical scales, n=17 trimodal
cohort. Reference level = Baseline so the Post_treatment coefficient
directly gives the pre/post contrast.
"""
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as spstats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "clinical" / "scored_wide_nf1nf2_17.csv"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCALES = {
    "PAI_BOR": "PAI-BOR",
    "PANAS_NegAffect": "PANAS trait negative affect",
    "PANAS_PosAffect": "PANAS trait positive affect",
    "PHQ_9": "PHQ-9",
    "ZAN_BPD_SR": "ZAN-BPD-SR",
}
TIMEPOINTS = ["Baseline", "Post_treatment"]

wide = pd.read_csv(DATA)

lines = []
lines.append("=" * 70)
lines.append("LMM: score ~ timepoint (Treatment, ref=Baseline) + (1|subject)")
lines.append("Baseline vs Post-treatment, n=17 trimodal cohort")
lines.append("=" * 70)

for prefix, label in SCALES.items():
    cols = [f"{prefix}_{tp}" for tp in TIMEPOINTS]
    long = wide[["bids_id"] + cols].melt(
        id_vars="bids_id", value_vars=cols, var_name="timepoint", value_name="score"
    )
    long["timepoint"] = long["timepoint"].str.replace(f"{prefix}_", "", regex=False)
    long["timepoint"] = pd.Categorical(long["timepoint"], categories=TIMEPOINTS, ordered=True)

    model = smf.mixedlm(
        'score ~ C(timepoint, Treatment(reference="Baseline"))',
        data=long, groups=long["bids_id"],
    ).fit(reml=True)

    coef_row = [i for i in model.params.index if "Post_treatment" in i][0]
    coef = model.params[coef_row]
    se = model.bse[coef_row]
    p = model.pvalues[coef_row]

    n_obs = model.nobs
    lines.append("")
    lines.append("-" * 70)
    lines.append(f"{label} ({prefix})  n_obs={int(n_obs)} (expect 34 = 17 x 2)")
    lines.append("-" * 70)
    lines.append(str(model.summary()))
    lines.append(f"\nBaseline -> Post-treatment: coef={coef:.4f}  se={se:.4f}  p={p:.6f}")

out = RESULTS_DIR / "lmm_clinical_summary.txt"
with open(out, "w") as f:
    f.write("\n".join(lines))

print("\n".join(lines))
print(f"\nSaved: {out}")
