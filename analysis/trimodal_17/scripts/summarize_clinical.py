#!/usr/bin/env python3
"""
summarize_clinical.py
Combined pre/post summary table + single multi-panel figure for all 5
clinical scales, n=17 trimodal cohort. Reuses the same LMM as
lmm_clinical.py (score ~ timepoint, ref=Baseline) so the coef/se/p here
are identical to that script's -- this just adds descriptive stats and a
compact table/figure on top.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "clinical" / "scored_wide_nf1nf2_17.csv"
RESULTS_DIR = HERE.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SCALES = {
    "PAI_BOR": "PAI-BOR",
    "PANAS_NegAffect": "PANAS neg. affect",
    "PANAS_PosAffect": "PANAS pos. affect",
    "PHQ_9": "PHQ-9",
    "ZAN_BPD_SR": "ZAN-BPD-SR",
}
TIMEPOINTS = ["Baseline", "Post_treatment"]

GRAY = "#898781"
BLUE = "#2a78d6"
INK = "#0b0b0b"
BASELINE_COLOR = "#c3c2b7"

wide = pd.read_csv(DATA)

rows = []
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
    coef, se, p = model.params[coef_row], model.bse[coef_row], model.pvalues[coef_row]

    base = wide[f"{prefix}_Baseline"]
    post = wide[f"{prefix}_Post_treatment"]
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

    rows.append({
        "Scale": label,
        "n": wide[f"{prefix}_Baseline"].notna().sum(),
        "Baseline_mean": base.mean(), "Baseline_sd": base.std(),
        "Post_mean": post.mean(), "Post_sd": post.std(),
        "Change_coef": coef, "Change_se": se, "p_value": p, "sig": stars,
    })

table = pd.DataFrame(rows)
out_csv = RESULTS_DIR / "clinical_prepost_table.csv"
table.to_csv(out_csv, index=False)

# -- printed / markdown-style table --
print(f"{'Scale':<20}{'Baseline':>16}{'Post-tx':>16}{'Change':>18}{'p':>10}  sig")
print("-" * 84)
for r in rows:
    base_str = f"{r['Baseline_mean']:.1f} ({r['Baseline_sd']:.1f})"
    post_str = f"{r['Post_mean']:.1f} ({r['Post_sd']:.1f})"
    change_str = f"{r['Change_coef']:+.2f} ({r['Change_se']:.2f})"
    print(f"{r['Scale']:<20}{base_str:>16}{post_str:>16}{change_str:>18}{r['p_value']:>10.4f}  {r['sig']}")
print(f"\n(mean (SD) at each timepoint; Change = Post-treatment - Baseline, coef (SE) from the LMM; n=17 for all scales)")
print(f"\nSaved: {out_csv}")

# -- markdown table (for pasting into README/docs) --
md_lines = ["| Scale | Baseline | Post-treatment | Change | p | |",
            "|---|---|---|---|---|---|"]
for r in rows:
    md_lines.append(
        f"| {r['Scale']} | {r['Baseline_mean']:.1f} ({r['Baseline_sd']:.1f}) "
        f"| {r['Post_mean']:.1f} ({r['Post_sd']:.1f}) "
        f"| {r['Change_coef']:+.2f} ({r['Change_se']:.2f}) "
        f"| {r['p_value']:.4f} | {r['sig']} |"
    )
out_md = RESULTS_DIR / "clinical_prepost_table.md"
with open(out_md, "w") as f:
    f.write("\n".join(md_lines))
print(f"Saved: {out_md}")

# -- combined figure: 5 panels, one per scale --
fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
x = np.arange(2)
for ax, (prefix, label) in zip(axes, SCALES.items()):
    cols = [f"{prefix}_{tp}" for tp in TIMEPOINTS]
    df = wide[cols]
    for _, row in df.iterrows():
        ax.plot(x, row.values, color=GRAY, alpha=0.45, linewidth=1.0,
                 marker="o", markersize=4, zorder=2)
    means = df.mean().values
    sems = df.sem().values
    ax.plot(x, means, color=BLUE, linewidth=2.5, marker="o", markersize=7, zorder=3)
    ax.fill_between(x, means - sems, means + sems, color=BLUE, alpha=0.15, zorder=1)

    r = next(rr for rr in rows if rr["Scale"] == label)
    ax.set_xticks(x)
    ax.set_xticklabels(["Baseline", "Post-tx"], fontsize=10, color=INK)
    ax.set_title(f"{label}\np={r['p_value']:.4f} {r['sig']}", fontsize=11,
                  fontweight="bold", color=INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE_COLOR)
    ax.spines["bottom"].set_color(BASELINE_COLOR)
    ax.tick_params(colors=GRAY)
    ax.set_xlim(-0.3, 1.3)

axes[0].set_ylabel("Score", fontsize=11, color=INK)
fig.suptitle("Clinical scales: Baseline vs Post-treatment (n=17)\nindividual subjects (gray) + group mean ± SEM (blue)",
             fontsize=13, fontweight="bold", color=INK, y=1.05)
plt.tight_layout()
out_fig = RESULTS_DIR / "clinical_prepost_combined.png"
plt.savefig(out_fig, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {out_fig}")
