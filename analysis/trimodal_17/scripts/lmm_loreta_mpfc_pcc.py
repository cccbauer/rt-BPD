#!/usr/bin/env python3
"""
lmm_loreta_mpfc_pcc.py
LMM (random intercept per subject) for the eLORETA source-level
MPFC-PCC connectivity (imaginary coherence, theta + alpha), across the
4 rest conditions, n=17 trimodal cohort. Same design as lmm_eeg.py:
reference=rest_nf1_pre, so the rest_nf2_post coefficient is the same
pre/post contrast used throughout. This is the EEG source-space
analog of the significant fMRI Fox-MPFC->PCC seed connectivity finding
(scripts/lmm_fox_mpfc_pcc.py). BH-FDR applied across the 2 measures as
one family.
"""
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as spstats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
MEASURES = {
    "eeg_loreta_mpfc_pcc_theta_wide.csv": "eLORETA MPFC-PCC imaginary coherence, theta (4-8Hz)",
    "eeg_loreta_mpfc_pcc_alpha_wide.csv": "eLORETA MPFC-PCC imaginary coherence, alpha (8-13Hz)",
}

all_lines = []
summary_rows = []

for fname, label in MEASURES.items():
    path = EEG_DIR / fname
    wide = pd.read_csv(path)
    long = wide.melt(id_vars="subject", value_vars=CONDS, var_name="condition", value_name="value")
    long["condition"] = pd.Categorical(long["condition"], categories=CONDS, ordered=True)
    n_subj = long["subject"].nunique()

    lines = ["=" * 70, f"LMM: {label}",
              f"value ~ condition (Treatment, ref=rest_nf1_pre) + (1|subject)  [n={n_subj}]",
              "=" * 70]

    full_reml = smf.mixedlm(
        'value ~ C(condition, Treatment(reference="rest_nf1_pre"))',
        data=long, groups=long["subject"],
    ).fit(reml=True)
    full_ml = smf.mixedlm(
        'value ~ C(condition, Treatment(reference="rest_nf1_pre"))',
        data=long, groups=long["subject"],
    ).fit(reml=False)
    null_ml = smf.mixedlm("value ~ 1", data=long, groups=long["subject"]).fit(reml=False)

    lr_stat = 2 * (full_ml.llf - null_ml.llf)
    df_diff = full_ml.df_modelwc - null_ml.df_modelwc
    lr_p = spstats.chi2.sf(lr_stat, df_diff)

    lines.append(str(full_reml.summary()))
    lines.append("")
    lines.append(f"Omnibus LR chi2({df_diff:.0f}) = {lr_stat:.4f}, p = {lr_p:.6f}")

    row = [i for i in full_reml.params.index if "rest_nf2_post" in i][0]
    coef, se, p = full_reml.params[row], full_reml.bse[row], full_reml.pvalues[row]
    lines.append(f"nf1_pre vs nf2_post: coef={coef:.4f}  se={se:.4f}  p={p:.6f}")
    lines.append("")

    print("\n".join(lines))
    all_lines.extend(lines)

    summary_rows.append({
        "measure": fname.replace("_wide.csv", ""), "label": label, "n": n_subj,
        "omnibus_p": lr_p, "nf1pre_vs_nf2post_coef": coef, "nf1pre_vs_nf2post_p": p,
    })

summary = pd.DataFrame(summary_rows)
summary["omnibus_p_fdr"] = multipletests(summary["omnibus_p"], method="fdr_bh")[1]
summary["nf1pre_vs_nf2post_p_fdr"] = multipletests(summary["nf1pre_vs_nf2post_p"], method="fdr_bh")[1]

out_txt = RESULTS_DIR / "lmm_loreta_mpfc_pcc_summary.txt"
with open(out_txt, "w") as f:
    f.write("\n".join(all_lines))
out_csv = RESULTS_DIR / "lmm_loreta_mpfc_pcc_summary.csv"
summary.to_csv(out_csv, index=False)

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(summary.to_string(index=False))
print(f"\nSaved: {out_txt}")
print(f"Saved: {out_csv}")
