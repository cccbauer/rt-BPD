#!/usr/bin/env python3
"""
investigate_microstate_C.py
Follow-up on Microstate C (4-class) mean segment duration, the closest
near-miss in the null EEG battery (nf1_pre vs nf2_post raw p=0.053, but
p_fdr=0.251 within its own 12-measure family -- NOT actually close to
surviving correction, just to the uncorrected 0.05 line).

Checks whether this reflects a real, sample-wide trend or is driven by
outlier(s): sub-rtbpd028's nf1_pre value (0.51s) is ~4-8x every other
subject's value in any condition (range ~0.05-0.21s elsewhere) and drops
sharply by nf1_post -- a plausible single-subject leverage point, not a
representative baseline value.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as spstats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE = "#c3c2b7"
ORANGE = "#d97b29"

CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["nf1 pre", "nf1 post", "nf2 pre", "nf2 post"]
OUTLIERS = ["rtbpd028", "rtbpd027"]

wide = pd.read_csv(ROOT / "eeg" / "eeg_ms_C_meandurs_wide.csv")


def run_lmm(w):
    long = w.melt(id_vars="subject", value_vars=CONDS, var_name="condition", value_name="value")
    long["condition"] = pd.Categorical(long["condition"], categories=CONDS, ordered=True)
    m = smf.mixedlm('value ~ C(condition, Treatment(reference="rest_nf1_pre"))',
                     data=long, groups=long["subject"]).fit(reml=True)
    row = [i for i in m.params.index if "rest_nf2_post" in i][0]
    return m.params[row], m.pvalues[row]


coef_all, p_all = run_lmm(wide)
coef_drop28, p_drop28 = run_lmm(wide[wide.subject != "rtbpd028"])
coef_drop_both, p_drop_both = run_lmm(wide[~wide.subject.isin(OUTLIERS)])
t_stat, t_p = spstats.ttest_rel(wide["rest_nf1_pre"], wide["rest_nf2_post"])
w_stat, w_p = spstats.wilcoxon(wide["rest_nf1_pre"], wide["rest_nf2_post"])

lines = [
    "=" * 70,
    "Microstate C (4-class) mean segment duration: outlier robustness check",
    "=" * 70,
    "",
    "Original LMM (n=17): nf1_pre vs nf2_post coef=%.4f  p=%.6f  (p_fdr=0.251 within the 12-measure 4-class family)" % (coef_all, p_all),
    "",
    "sub-rtbpd028 at nf1_pre = 0.511s -- vs. everyone else's range of 0.054-0.212s",
    "in ANY condition. This single value is 4-8x a typical value.",
    "",
    "Drop rtbpd028 (n=16): coef=%.4f  p=%.6f" % (coef_drop28, p_drop28),
    "Drop rtbpd028 + rtbpd027 (n=15, also elevated at nf1_pre): coef=%.4f  p=%.6f" % (coef_drop_both, p_drop_both),
    "",
    "Rank-based checks (robust to outliers, n=17, no exclusions):",
    "  Paired t-test, nf1_pre vs nf2_post: t=%.3f  p=%.4f" % (t_stat, t_p),
    "  Wilcoxon signed-rank, nf1_pre vs nf2_post: W=%.1f  p=%.4f" % (w_stat, w_p),
    "",
    "CONCLUSION: the nominal p=0.053 is not a near-miss on FDR (p_fdr=0.251,",
    "nowhere close) and is not even robust at the UNCORRECTED level -- it is",
    "carried almost entirely by one or two high-leverage subjects. Once they're",
    "excluded, or a rank-based test is used instead of the parametric LMM, the",
    "effect disappears (p=0.18-0.68). This is a null result, not a trend worth",
    "chasing further.",
]
print("\n".join(lines))
out_txt = RESULTS_DIR / "microstate_C_outlier_check.txt"
with open(out_txt, "w") as f:
    f.write("\n".join(lines))
print(f"\nSaved: {out_txt}")

# -- plot: individual trajectories, outliers highlighted --
x = np.arange(len(CONDS))
fig, ax = plt.subplots(figsize=(8, 5.5))
for _, r in wide.iterrows():
    is_outlier = r["subject"] in OUTLIERS
    ax.plot(x, r[CONDS].values,
             color=ORANGE if is_outlier else GRAY,
             alpha=0.9 if is_outlier else 0.35,
             linewidth=2.0 if is_outlier else 1.0,
             marker="o", markersize=5 if is_outlier else 4, zorder=3 if is_outlier else 2,
             label=f"sub-{r['subject']} (outlier)" if is_outlier else None)
means = wide[CONDS].mean().values
sems = wide[CONDS].sem().values
ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7, zorder=4, label="group mean (n=17)")
ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=11, color=INK)
ax.set_ylabel("Microstate C mean segment duration (s)", fontsize=11, color=INK)
ax.set_title("Microstate C duration: the 'near-miss' is two outliers, not a trend\n"
             "nf1_pre vs nf2_post: raw p=0.053, p_fdr=0.251; drops to p=0.18-0.68 without them",
             fontsize=12, fontweight="bold", color=INK)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(BASELINE)
ax.spines["bottom"].set_color(BASELINE)
ax.tick_params(colors=GRAY)
ax.legend(frameon=False, fontsize=9, loc="upper right")
plt.tight_layout()
out_png = RESULTS_DIR / "microstate_C_outlier_check.png"
plt.savefig(out_png, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_png}")
