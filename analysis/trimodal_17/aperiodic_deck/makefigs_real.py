#!/usr/bin/env python3
"""
makefigs_real.py
Real-data figures for the aperiodic exponent deck, replacing the
synthetic placeholders per HANDOFF_BRIEF.md section 3, using the
deck's own palette. Produces:
  fig6_drift.png  -- real composite (frontal+central+parietal) exponent
                      across all 4 conditions, individual subjects +
                      group mean, per analyze_followup.py's analysis B.
  fig7_topo.png   -- real per-channel topomap of the mean exponent
                      change (nf1_pre->nf2_post), single clean panel.
  fig8_scatter.png -- guarded brain-behavior scatter (analysis C):
                      composite exponent change vs ZAN-BPD-SR change,
                      regression line + 95% CI band, leverage subject
                      (sub-rtbpd041) marked, with/without-it lines shown.
fig4_prepost.png is produced separately by build_fig4.py once the
cluster-side group-average spectrum extraction finishes.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as spstats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGS = HERE / "figs"
FIGS.mkdir(exist_ok=True)

INDIGO = "#26215C"; PURPLE = "#534AB7"; PURPLE_L = "#7F77DD"
TEAL = "#0F6E56"; TEAL_M = "#1D9E75"; AMBER = "#EF9F27"; CORAL = "#D85A30"
GRAY = "#888780"; GRAYL = "#B4B2A9"; INK = "#2C2C2A"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRAY,
    "axes.linewidth": 1.0, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.titlecolor": INK,
    "figure.dpi": 200, "savefig.dpi": 200,
})


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]
LABELS = ["nf1_pre", "nf1_post", "nf2_pre", "nf2_post"]
LEVERAGE_SUBJECT = "rtbpd041"

df = pd.read_csv(HERE / "composite_exponent_with_clinical.csv")

# ---------- fig6: real drift-vs-NF trajectory ----------
fig, ax = plt.subplots(figsize=(6.6, 4.0))
x = np.arange(4)
for _, r in df.iterrows():
    ax.plot(x, r[CONDS].values, color=GRAYL, alpha=0.55, lw=1.1, marker="o", ms=3.5, zorder=2)
means = df[CONDS].mean().values
sems = df[CONDS].sem().values
ax.plot(x, means, "-o", color=CORAL, lw=2.6, ms=8, zorder=4, label="group mean (n=17)")
ax.fill_between(x, means - sems, means + sems, color=CORAL, alpha=0.15, zorder=1)
ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylabel("aperiodic exponent χ (composite F/C/P)")
ax.set_title("Real data: two similarly-sized within-session steps,\na smaller between-session gap", fontweight="bold", loc="left", fontsize=13)
ax.legend(frameon=False, fontsize=10.5, loc="upper left")
step1 = means[1] - means[0]
gap = means[2] - means[1]
step2 = means[3] - means[2]
ax.text(0.02, 0.03, f"steps: {step1:+.3f} / gap: {gap:+.3f} / {step2:+.3f}",
        transform=ax.transAxes, fontsize=10, color=GRAY)
clean(ax)
fig.tight_layout()
fig.savefig(FIGS / "fig6_drift.png")
plt.close(fig)
print("Saved fig6_drift.png")

# ---------- fig7: real topomap, single clean panel ----------
long = pd.read_csv(ROOT / "eeg" / "eeg_aperiodic_topo_long.csv")
long = long[long["exponent"] != ""].copy()
long["exponent"] = pd.to_numeric(long["exponent"])
wide = long.pivot_table(index=["subject", "channel"], columns="condition", values="exponent").reset_index()
wide = wide.dropna(subset=["rest_nf1_pre", "rest_nf2_post"])
wide["change"] = wide["rest_nf2_post"] - wide["rest_nf1_pre"]
channels = sorted(wide["channel"].unique())
mean_change = wide.groupby("channel")["change"].mean().reindex(channels).values

montage = mne.channels.make_standard_montage("standard_1020")
info = mne.create_info(ch_names=channels, sfreq=250.0, ch_types="eeg")
info.set_montage(montage, on_missing="warn")

from matplotlib.colors import LinearSegmentedColormap
# All channels increase -- a sequential "hot" ramp (pale -> amber -> coral),
# not a diverging one, since there's no decrease to contrast against.
cmap = LinearSegmentedColormap.from_list("deck_hot", ["#FFFFFF", AMBER, CORAL])

fig, ax = plt.subplots(figsize=(4.6, 4.6))
vmax = mean_change.max()
im, cn = mne.viz.plot_topomap(mean_change, info, axes=ax, show=False, cmap=cmap,
                               vlim=(0, vmax), contours=3)
ax.set_title("Where the exponent increased\n(real per-channel data)", fontweight="bold", fontsize=13, color=INK)
cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.06, shrink=0.85)
cb.set_label("Δ exponent (nf2_post − nf1_pre)", fontsize=9.5, color=INK)
fig.tight_layout()
fig.savefig(FIGS / "fig7_topo.png")
plt.close(fig)
print("Saved fig7_topo.png")

# ---------- fig8: guarded brain-behavior scatter ----------
fig, ax = plt.subplots(figsize=(6.6, 4.6))
x = df["ZANBPD_change"].values
y = df["exp_change"].values
is_lev = df["subject"] == LEVERAGE_SUBJECT

ax.scatter(x[~is_lev], y[~is_lev], color=PURPLE, s=55, zorder=3, label="subjects (n=16)")
ax.scatter(x[is_lev], y[is_lev], color=CORAL, s=90, zorder=4, marker="D",
           label="sub-rtbpd041 (high leverage)")

def fit_line_ci(xx, yy):
    slope, intercept, r, p, se = spstats.linregress(xx, yy)
    xs = np.linspace(xx.min(), xx.max(), 100)
    pred = intercept + slope * xs
    n = len(xx)
    resid = yy - (intercept + slope * xx)
    s_err = np.sqrt(np.sum(resid**2) / (n - 2))
    x_mean = xx.mean()
    conf = spstats.t.ppf(0.975, n - 2) * s_err * np.sqrt(1/n + (xs - x_mean)**2 / np.sum((xx - x_mean)**2))
    return xs, pred, pred - conf, pred + conf, r, p

xs, pred, lo, hi, r_all, p_all = fit_line_ci(x, y)
ax.plot(xs, pred, color=TEAL, lw=2.2, zorder=2, label=f"all n=17 (r={r_all:.2f}, p={p_all:.2f})")
ax.fill_between(xs, lo, hi, color=TEAL, alpha=0.12, zorder=1)

xs2, pred2, _, _, r_drop, p_drop = fit_line_ci(x[~is_lev], y[~is_lev])
ax.plot(xs2, pred2, color=GRAY, lw=1.8, ls="--", zorder=2,
        label=f"drop rtbpd041 (r={r_drop:.2f}, p={p_drop:.2f})")

ax.axhline(0, color=GRAYL, lw=0.8)
ax.axvline(0, color=GRAYL, lw=0.8)
ax.set_xlabel("ZAN-BPD-SR change (post − pre; negative = improved)")
ax.set_ylabel("composite exponent change (nf2_post − nf1_pre)")
ax.set_title("Predicted NEGATIVE association not observed\n(trend runs positive, n.s., robust to leverage)",
             fontweight="bold", loc="left", fontsize=13)
ax.legend(frameon=False, fontsize=9.5, loc="upper left")
clean(ax)
fig.tight_layout()
fig.savefig(FIGS / "fig8_scatter.png")
plt.close(fig)
print("Saved fig8_scatter.png")
