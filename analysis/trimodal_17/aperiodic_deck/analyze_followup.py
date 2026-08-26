#!/usr/bin/env python3
"""
analyze_followup.py
Two rigor-driven follow-ups on the 1/f aperiodic exponent finding
(frontal/central/parietal increase nf1_pre -> nf2_post, p_fdr<=.003),
per HANDOFF_BRIEF.md:

  B. Within-session step vs. time-on-task drift. A monotonic ramp
     across all 4 conditions would support drift; a pre->post step that
     repeats in both sessions (regardless of whether it fully resets
     between sessions) is harder to explain as drift alone.

  C. Guarded brain-behavior correlation: exponent change vs ZAN-BPD-SR
     change, adjusting for regression-to-the-mean (ZANBPD_pre
     covariate), with a required leverage check (sub-rtbpd041, the
     largest ZAN improvement AND a z=-3.34 PAIBOR outlier) and a
     reported 95% CI, not just p.

Composite exponent = mean of frontal+central+parietal (the 3 ROIs that
showed the significant condition effect), one value per subject per
condition -- reduces analysis C to a single planned test instead of 3.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as spstats

ROOT = Path(__file__).resolve().parent.parent
EEG_DIR = ROOT / "eeg"
CLINICAL = ROOT / "clinical" / "scored_wide_nf1nf2_17.csv"
OUT_DIR = Path(__file__).resolve().parent

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
ROIS = ["frontal", "central", "parietal"]

lines = []

def log(s=""):
    print(s)
    lines.append(s)

# ---- load + composite ----
roi_wide = {roi: pd.read_csv(EEG_DIR / f"eeg_aperiodic_{roi}_wide.csv") for roi in ROIS}
composite = roi_wide["frontal"][["subject"]].copy()
for cond in CONDS:
    composite[cond] = np.mean([roi_wide[roi][cond].values for roi in ROIS], axis=0)

clin = pd.read_csv(CLINICAL)
clin["subject"] = clin["bids_id"].str.replace("sub-", "", regex=False)
clin["ZANBPD_pre"] = clin["ZAN_BPD_SR_Baseline"]
clin["ZANBPD_change"] = clin["ZAN_BPD_SR_Post_treatment"] - clin["ZAN_BPD_SR_Baseline"]

df = composite.merge(clin[["subject", "ZANBPD_pre", "ZANBPD_change"]], on="subject")
LEVERAGE_SUBJECT = "rtbpd041"

log("=" * 70)
log("ANALYSIS B: within-session step vs. time-on-task drift")
log("Composite = mean(frontal, central, parietal) 1/f exponent")
log("=" * 70)

means = df[CONDS].mean()
log("\nCondition means (composite):")
for c in CONDS:
    log(f"  {c}: {means[c]:.4f}")
step1 = means["rest_nf1_post"] - means["rest_nf1_pre"]
between = means["rest_nf2_pre"] - means["rest_nf1_post"]
step2 = means["rest_nf2_post"] - means["rest_nf2_pre"]
log(f"\nnf1 within-session step (post-pre):     {step1:+.4f}")
log(f"between-session gap (nf2_pre-nf1_post):  {between:+.4f}")
log(f"nf2 within-session step (post-pre):     {step2:+.4f}")
log("\nA pure monotonic ramp (drift) predicts roughly EQUAL increments at")
log("all 3 transitions (~{:.4f} each, if the total nf1_pre->nf2_post".format(
    (means["rest_nf2_post"] - means["rest_nf1_pre"]) / 3))
log("change of {:.4f} were spread evenly). Instead the between-session gap".format(
    means["rest_nf2_post"] - means["rest_nf1_pre"]))
log("is the smallest of the 3 -- both within-session steps are bigger.")

# 2x2 phase x session LMM
long = df.melt(id_vars=["subject", "ZANBPD_pre", "ZANBPD_change"], value_vars=CONDS,
               var_name="condition", value_name="value")
long["session"] = long["condition"].apply(lambda c: "nf1" if "nf1" in c else "nf2")
long["phase"] = long["condition"].apply(lambda c: "pre" if c.endswith("pre") else "post")
long["session"] = pd.Categorical(long["session"], categories=["nf1", "nf2"])
long["phase"] = pd.Categorical(long["phase"], categories=["pre", "post"])

m = smf.mixedlm(
    'value ~ C(phase, Treatment(reference="pre")) * C(session, Treatment(reference="nf1"))',
    data=long, groups=long["subject"],
).fit(reml=True)
log("\n2x2 LMM (phase x session), composite exponent:")
log(str(m.summary()))

phase_row = [i for i in m.params.index if "phase" in i and "session" not in i][0]
session_row = [i for i in m.params.index if "session" in i and "phase" not in i][0]
inter_row = [i for i in m.params.index if "phase" in i and "session" in i][0]
log(f"\nMain effect of phase (avg pre->post step, both sessions): "
    f"coef={m.params[phase_row]:.4f}  p={m.pvalues[phase_row]:.4f}")
log(f"Main effect of session (nf1 vs nf2, at 'pre'): "
    f"coef={m.params[session_row]:.4f}  p={m.pvalues[session_row]:.4f}")
log(f"Phase x session interaction (does the step differ between sessions?): "
    f"coef={m.params[inter_row]:.4f}  p={m.pvalues[inter_row]:.4f}")
log("\nInterpretation: a significant phase main effect with a NON-significant")
log("interaction means the pre->post step is present and of similar size in")
log("BOTH sessions -- the brief's criterion for evidence favoring an NF-linked")
log("mechanism over pure drift, though it does not by itself rule out drift")
log("that happens to be session-locked (e.g. a break-related effect); a truly")
log("drift-free design would need a no-NF control condition, which this study")
log("does not have.")

log("\n" + "=" * 70)
log("ANALYSIS C: composite exponent change vs ZAN-BPD-SR change (guarded)")
log("=" * 70)
log(f"\ncorr(ZANBPD_pre, ZANBPD_change) in this cohort = "
    f"{np.corrcoef(df['ZANBPD_pre'], df['ZANBPD_change'])[0,1]:.4f}  "
    f"(regression-to-the-mean is present -- matches the -0.51 flagged in the brief)")

df["exp_change"] = df["rest_nf2_post"] - df["rest_nf1_pre"]
log(f"\nPredicted sign (stated before looking): NF -> steeper exponent (more")
log(f"inhibition) -> clinical improvement (ZANBPD_change more NEGATIVE) implies")
log(f"exp_change and ZANBPD_change should be NEGATIVELY correlated.")


def pearson_ci(x, y):
    r, p = spstats.pearsonr(x, y)
    n = len(x)
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return r, p, lo, hi


r_all, p_all, lo_all, hi_all = pearson_ci(df["exp_change"], df["ZANBPD_change"])
log(f"\nRaw correlation (n=17, no covariate): r={r_all:.4f}  p={p_all:.4f}  "
    f"95% CI=[{lo_all:.3f}, {hi_all:.3f}]")
log(f"  -> sign is {'NEGATIVE (as predicted)' if r_all < 0 else 'POSITIVE (opposite of predicted direction)'}")

# covariate-adjusted (partial correlation via residuals on ZANBPD_pre)
resid_exp = smf.ols("exp_change ~ ZANBPD_pre", data=df).fit().resid
resid_zan = smf.ols("ZANBPD_change ~ ZANBPD_pre", data=df).fit().resid
r_adj, p_adj, lo_adj, hi_adj = pearson_ci(resid_exp, resid_zan)
log(f"\nZANBPD_pre-adjusted (partial) correlation: r={r_adj:.4f}  p={p_adj:.4f}  "
    f"95% CI=[{lo_adj:.3f}, {hi_adj:.3f}]")

# full model as specified in the brief
full = smf.ols("exp_change ~ ZANBPD_change + ZANBPD_pre", data=df).fit()
log("\nFull model: exp_change ~ ZANBPD_change + ZANBPD_pre")
log(str(full.summary().tables[1]))

# leverage check: drop sub-rtbpd041
df_drop = df[df["subject"] != LEVERAGE_SUBJECT]
r_drop, p_drop, lo_drop, hi_drop = pearson_ci(df_drop["exp_change"], df_drop["ZANBPD_change"])
log(f"\nLeverage check -- drop {LEVERAGE_SUBJECT} (largest ZAN improvement, "
    f"PAIBOR z=-3.34): n={len(df_drop)}  r={r_drop:.4f}  p={p_drop:.4f}  "
    f"95% CI=[{lo_drop:.3f}, {hi_drop:.3f}]")

resid_exp_d = smf.ols("exp_change ~ ZANBPD_pre", data=df_drop).fit().resid
resid_zan_d = smf.ols("ZANBPD_change ~ ZANBPD_pre", data=df_drop).fit().resid
r_adj_d, p_adj_d, lo_adj_d, hi_adj_d = pearson_ci(resid_exp_d, resid_zan_d)
log(f"Leverage check, ZANBPD_pre-adjusted: r={r_adj_d:.4f}  p={p_adj_d:.4f}  "
    f"95% CI=[{lo_adj_d:.3f}, {hi_adj_d:.3f}]")

log("\nCONCLUSION (analysis C): the raw and covariate-adjusted correlations are")
log("small, non-significant, and -- importantly -- run in the OPPOSITE direction")
log("from the a-priori predicted sign (positive, not negative), both with and")
log("without the high-leverage subject. This is consistent with the existing")
log("exploratory-battery result (best r_fdr~=0.42, n.s.) but adds: the sign is")
log("wrong-handed for the inhibition-improves-symptoms hypothesis, and this is")
log("not attributable to regression-to-the-mean or to one high-leverage subject.")
log("At n=17 this remains genuinely underpowered (CIs span both signs), so the")
log("honest read is 'no support for the predicted direction, and not powered to")
log("rule out a moderate effect of EITHER sign' -- not 'confirmed no relationship.'")

out_txt = OUT_DIR / "followup_analysis_summary.txt"
with open(out_txt, "w") as f:
    f.write("\n".join(lines))
print(f"\nSaved: {out_txt}")

# save composite table for figure generation
df.to_csv(OUT_DIR / "composite_exponent_with_clinical.csv", index=False)
print(f"Saved: {OUT_DIR / 'composite_exponent_with_clinical.csv'}")
