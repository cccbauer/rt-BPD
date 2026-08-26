#!/usr/bin/env python3
"""
lmm_eeg_extended.py
LMM (random intercept per subject) for the extended EEG battery -- 4
regional band powers x 4 bands (16 measures) + 3 electrode-pair
connectivity x 2 bands (6 measures) -- across the 4 rest conditions,
n=17 trimodal cohort. Same design as lmm_eeg.py: reference=rest_nf1_pre,
so the rest_nf2_post coefficient is the pre/post contrast.

Unlike lmm_eeg.py (4 pre-specified measures), this is a 22-measure
battery -- Benjamini-Hochberg FDR correction is applied across all 22
nf1_pre-vs-nf2_post contrast p-values as one family, since these were
not each individually pre-registered.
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

ROIS = ["frontal", "central", "parietal", "occipital"]
BANDS = ["delta", "theta", "alpha", "beta"]
PAIRS = ["F3F4", "P3P4", "FzOz"]
CONN_BANDS = ["theta", "alpha"]

MEASURES = {}
for roi in ROIS:
    for band in BANDS:
        MEASURES[f"eeg_power_{roi}_{band}_wide.csv"] = f"{roi} {band} power (log10 uV^2/Hz)"
for pair in PAIRS:
    for band in CONN_BANDS:
        MEASURES[f"eeg_conn_{pair}_{band}_wide.csv"] = f"{pair} imaginary coherence ({band})"

summary_rows = []
all_lines = []

for fname, label in MEASURES.items():
    path = EEG_DIR / fname
    if not path.exists():
        print(f"SKIP (not found): {path}")
        continue

    wide = pd.read_csv(path)
    long = wide.melt(id_vars="subject", value_vars=CONDS,
                      var_name="condition", value_name="value").dropna(subset=["value"])
    long = long[long["value"] != ""]
    long["value"] = pd.to_numeric(long["value"])
    long["condition"] = pd.Categorical(long["condition"], categories=CONDS, ordered=True)

    n_subj = long["subject"].nunique()
    lines = ["=" * 70, f"LMM: {label}", f"value ~ condition (Treatment, ref=rest_nf1_pre) + (1|subject)  [n={n_subj}]", "=" * 70]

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
    coef, se, p = None, None, None
    for r in row:
        coef, se, p = full_reml.params[r], full_reml.bse[r], full_reml.pvalues[r]
        lines.append(f"nf1_pre vs nf2_post: coef={coef:.4f}  se={se:.4f}  p={p:.6f}")
    lines.append("")

    print("\n".join(lines))
    all_lines.extend(lines)

    summary_rows.append({
        "measure": fname.replace("_wide.csv", ""), "label": label,
        "n": n_subj, "omnibus_p": lr_p, "nf1pre_vs_nf2post_coef": coef,
        "nf1pre_vs_nf2post_p": p,
    })

summary = pd.DataFrame(summary_rows)
summary["omnibus_p_fdr"] = multipletests(summary["omnibus_p"], method="fdr_bh")[1]
summary["nf1pre_vs_nf2post_p_fdr"] = multipletests(summary["nf1pre_vs_nf2post_p"], method="fdr_bh")[1]
summary = summary.sort_values("nf1pre_vs_nf2post_p")

out_txt = RESULTS_DIR / "lmm_eeg_extended_summary.txt"
with open(out_txt, "w") as f:
    f.write("\n".join(all_lines))
out_csv = RESULTS_DIR / "lmm_eeg_extended_summary.csv"
summary.to_csv(out_csv, index=False)

print("\n" + "=" * 70)
print("SUMMARY (sorted by nf1_pre vs nf2_post p-value, FDR across all 22 measures)")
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
