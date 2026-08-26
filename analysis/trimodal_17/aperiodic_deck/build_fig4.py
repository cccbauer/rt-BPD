#!/usr/bin/env python3
"""
build_fig4.py
Real group-average frontal-ROI log-log spectrum, nf1_pre vs nf2_post,
with the fitted aperiodic (1/f) line for each -- replaces the synthetic
fig4_prepost.png with actual data (group_spectrum_frontal.json, from
extract_group_spectrum.py run on the cluster).
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"

PURPLE_L = "#7F77DD"; CORAL = "#D85A30"; GRAY = "#888780"; INK = "#2C2C2A"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRAY,
    "axes.linewidth": 1.0, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.titlecolor": INK,
    "figure.dpi": 200, "savefig.dpi": 200,
})

with open(HERE / "group_spectrum_frontal.json") as f:
    d = json.load(f)

freqs = np.array(d["freqs"])
fit_mask = (freqs >= 2.0) & (freqs <= 40.0)
ff = freqs[fit_mask]

fig, ax = plt.subplots(figsize=(6.2, 4.0))
for cond, color, label in [("rest_nf1_pre", PURPLE_L, "pre  (nf1_pre)"),
                             ("rest_nf2_post", CORAL, "post (nf2_post)")]:
    psd = np.array(d[f"{cond}_psd"])
    ax.loglog(freqs[freqs > 0], psd[freqs > 0], color=color, lw=2.4, label=label, zorder=3)
    offset, exponent = d[f"{cond}_aperiodic_params"]
    ap_fit = 10 ** offset / ff ** exponent
    ax.loglog(ff, ap_fit, color=color, lw=1.4, ls="--", alpha=0.8, zorder=2)

exp_pre = d["rest_nf1_pre_exponent"]
exp_post = d["rest_nf2_post_exponent"]
ax.text(3.2, np.array(d["rest_nf2_post_psd"])[np.argmin(abs(freqs - 3.2))] * 0.35,
        f"χ: {exp_pre:.2f} → {exp_post:.2f}", color=CORAL, fontsize=12, rotation=-30)
ax.set_xlim(freqs[freqs > 0].min(), 45)
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("power (µV²/Hz)")
ax.set_title("Aperiodic slope steepens pre → post\n(real group-average frontal-ROI spectrum, n=17)",
             fontweight="bold", loc="left", fontsize=12.5)
ax.legend(frameon=False, fontsize=11, loc="lower left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(FIGS / "fig4_prepost.png")
plt.close(fig)
print("Saved fig4_prepost.png")
