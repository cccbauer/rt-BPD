#!/usr/bin/env python3
"""
lmm_eeg.py
Linear mixed model (random intercept per subject) for each of the 4 EEG
measures across the 4 rest conditions (rest_nf1_pre, rest_nf1_post,
rest_nf2_pre, rest_nf2_post), n=17 trimodal cohort. Reference level =
rest_nf1_pre so the rest_nf2_post coefficient gives the same pre/post
contrast used in the fMRI analysis.
"""
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as spstats

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]

MEASURES = {
    "eeg_connectivity_theta_wide.csv": "Fz-Pz imaginary coherence, theta (4-8Hz)",
    "eeg_connectivity_alpha_wide.csv": "Fz-Pz imaginary coherence, alpha (8-13Hz)",
    "eeg_theta_power_wide.csv": "Frontal midline (Fz) theta power, log10",
    "eeg_alpha_asymmetry_wide.csv": "Frontal alpha asymmetry, ln(F4)-ln(F3)",
}

all_lines = []

for fname, label in MEASURES.items():
    path = EEG_DIR / fname
    if not path.exists():
        print(f"SKIP (not found): {path}")
        continue

    wide = pd.read_csv(path)
    long = wide.melt(id_vars="subject", value_vars=CONDS,
                      var_name="condition", value_name="value").dropna(subset=["value"])
    long["condition"] = pd.Categorical(long["condition"], categories=CONDS, ordered=True)

    n_subj = long["subject"].nunique()
    lines = ["=" * 70, f"LMM: {label}", f"value ~ condition (Treatment, ref=rest_nf1_pre) + (1|subject)  [n={n_subj}]", "=" * 70]

    full_ml = smf.mixedlm(
        'value ~ C(condition, Treatment(reference="rest_nf1_pre"))',
        data=long, groups=long["subject"],
    ).fit(reml=False)
    full_reml = smf.mixedlm(
        'value ~ C(condition, Treatment(reference="rest_nf1_pre"))',
        data=long, groups=long["subject"],
    ).fit(reml=True)
    null_ml = smf.mixedlm("value ~ 1", data=long, groups=long["subject"]).fit(reml=False)

    lr_stat = 2 * (full_ml.llf - null_ml.llf)
    df_diff = full_ml.df_modelwc - null_ml.df_modelwc
    lr_p = spstats.chi2.sf(lr_stat, df_diff)

    lines.append(str(full_reml.summary()))
    lines.append("")
    lines.append(f"Omnibus LR chi2({df_diff:.0f}) = {lr_stat:.4f}, p = {lr_p:.6f}")
    lines.append("")
    lines.append("Contrast of interest: rest_nf1_pre vs rest_nf2_post")
    row = [i for i in full_reml.params.index if "rest_nf2_post" in i]
    for r in row:
        lines.append(f"{r}: coef={full_reml.params[r]:.4f}  se={full_reml.bse[r]:.4f}  p={full_reml.pvalues[r]:.6f}")
    lines.append("")

    print("\n".join(lines))
    all_lines.extend(lines)

out = RESULTS_DIR / "lmm_eeg_summary.txt"
with open(out, "w") as f:
    f.write("\n".join(all_lines))
print(f"\nSaved: {out}")
