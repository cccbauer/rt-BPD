#!/usr/bin/env python3
"""
lmm_microstates_5class.py
LMM (random intercept per subject) for the 5-class microstate parameters
(A-E x time coverage, mean duration, occurrence rate = 15 measures)
across the 4 rest conditions, n=17 trimodal cohort. Same design as
lmm_microstates.py (4-class). BH-FDR correction applied across all 15
measures as one family, separate from the 4-class family since they're
complementary analyses answering slightly different questions (the
5-class solution specifically to test the Deiber et al. 2023 MS-C/MS-E
BPD signature -- see extract_microstates_5class.py docstring).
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
CLASSES = ["A", "B", "C", "D", "E"]
PARAMS = {
    "timecov": "time coverage (fraction)",
    "meandurs": "mean segment duration (s)",
    "occurrences": "occurrence rate (segments/s)",
}

summary_rows = []
all_lines = []

for lbl in CLASSES:
    for p, p_label in PARAMS.items():
        fname = f"eeg_ms5_{lbl}_{p}_wide.csv"
        path = EEG_DIR / fname
        if not path.exists():
            print(f"SKIP (not found): {path}")
            continue
        label = f"Microstate {lbl} (5-class): {p_label}"

        wide = pd.read_csv(path)
        long = wide.melt(id_vars="subject", value_vars=CONDS,
                          var_name="condition", value_name="value").dropna(subset=["value"])
        long = long[long["value"] != ""]
        long["value"] = pd.to_numeric(long["value"])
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

        row = [i for i in full_reml.params.index if "rest_nf2_post" in i]
        coef, se, p_val = None, None, None
        for r in row:
            coef, se, p_val = full_reml.params[r], full_reml.bse[r], full_reml.pvalues[r]
            lines.append(f"nf1_pre vs nf2_post: coef={coef:.4f}  se={se:.4f}  p={p_val:.6f}")
        lines.append("")

        print("\n".join(lines))
        all_lines.extend(lines)

        summary_rows.append({
            "measure": f"ms5_{lbl}_{p}", "label": label, "n": n_subj,
            "omnibus_p": lr_p, "nf1pre_vs_nf2post_coef": coef,
            "nf1pre_vs_nf2post_p": p_val,
        })

summary = pd.DataFrame(summary_rows)
summary["omnibus_p_fdr"] = multipletests(summary["omnibus_p"], method="fdr_bh")[1]
summary["nf1pre_vs_nf2post_p_fdr"] = multipletests(summary["nf1pre_vs_nf2post_p"], method="fdr_bh")[1]
summary = summary.sort_values("nf1pre_vs_nf2post_p")

out_txt = RESULTS_DIR / "lmm_microstates_5class_summary.txt"
with open(out_txt, "w") as f:
    f.write("\n".join(all_lines))
out_csv = RESULTS_DIR / "lmm_microstates_5class_summary.csv"
summary.to_csv(out_csv, index=False)

print("\n" + "=" * 70)
print("SUMMARY (sorted by nf1_pre vs nf2_post p-value, FDR across all 15 measures)")
print("=" * 70)
print(summary.to_string(index=False))
print(f"\nSaved: {out_txt}")
print(f"Saved: {out_csv}")

sig = summary[summary["nf1pre_vs_nf2post_p_fdr"] < 0.05]
if sig.empty:
    print("\nNo measure's nf1_pre vs nf2_post contrast survived FDR correction (p_fdr < 0.05).")
else:
    print(f"\n{len(sig)} measure(s) survived FDR correction:")
    print(sig[["measure", "nf1pre_vs_nf2post_coef", "nf1pre_vs_nf2post_p", "nf1pre_vs_nf2post_p_fdr"]].to_string(index=False))
