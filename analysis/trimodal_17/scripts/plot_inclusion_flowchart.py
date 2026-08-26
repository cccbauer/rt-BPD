#!/usr/bin/env python3
"""
plot_inclusion_flowchart.py
CONSORT-style inclusion/exclusion flowchart for the trimodal_17 cohort.
Counts sourced from analysis/master_prepost_availability.csv (46 subjects)
and the exclusion reasoning in trimodal_17/README.md.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

INK = "#0B0B0B"
GRAY = "#898781"
BLUE = "#2A78D6"
LIGHTBG = "#F5F5F3"

STAGES = [
    ("46 subjects enrolled\nwith baseline clinical assessment", False),
    ("19 with complete clinical\nscores (baseline + post-treatment)", False),
    ("18 with complete clinical +\nresting-state fMRI + EEG (nf1 and nf2)", False),
    ("17 subjects: final trimodal cohort", True),
]

EXCLUSIONS = [
    "27 excluded:\nno post-treatment\nclinical score",
    "1 excluded (rtbpd032):\nincomplete resting-state\nfMRI (nf1 or nf2)",
    "1 excluded (rtbpd013):\nnf2 resting fMRI incomplete\n(only run-04 present;\nruns 01-03 missing)",
]

fig, ax = plt.subplots(figsize=(6.4, 9.2), dpi=200)
ax.set_xlim(0, 10)
ax.set_ylim(0, 15)
ax.axis("off")

box_w, box_h = 5.6, 1.6
cx = 3.4
ys = [13.0, 9.5, 6.0, 2.5]

for (label, is_final), y in zip(STAGES, ys):
    face = BLUE if is_final else LIGHTBG
    text_color = "white" if is_final else INK
    box = FancyBboxPatch(
        (cx - box_w / 2, y - box_h / 2), box_w, box_h,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        linewidth=1.4, edgecolor=BLUE if not is_final else BLUE,
        facecolor=face, zorder=2,
    )
    ax.add_patch(box)
    ax.text(cx, y, label, ha="center", va="center", fontsize=12.5,
             color=text_color, fontweight="bold" if is_final else "normal",
             zorder=3)

for i in range(len(ys) - 1):
    y0, y1 = ys[i] - box_h / 2, ys[i + 1] + box_h / 2
    arrow = FancyArrowPatch(
        (cx, y0), (cx, y1), arrowstyle="-|>", mutation_scale=18,
        linewidth=1.6, color=GRAY, zorder=1,
    )
    ax.add_patch(arrow)
    y_mid = (y0 + y1) / 2
    ex_box = FancyBboxPatch(
        (6.7, y_mid - 0.75), 3.0, 1.5,
        boxstyle="round,pad=0.06,rounding_size=0.1",
        linewidth=1.0, edgecolor=GRAY, facecolor="white", zorder=2,
    )
    ax.add_patch(ex_box)
    ax.text(8.2, y_mid, EXCLUSIONS[i], ha="center", va="center",
             fontsize=10, color=INK, zorder=3)
    side_arrow = FancyArrowPatch(
        (cx + box_w / 2 - 0.3, y_mid), (6.7, y_mid),
        arrowstyle="-|>", mutation_scale=14, linewidth=1.2,
        color=GRAY, zorder=1, connectionstyle="arc3,rad=0",
    )
    ax.add_patch(side_arrow)

plt.tight_layout()
out = RESULTS / "inclusion_exclusion_flowchart.png"
fig.savefig(out, facecolor="white", bbox_inches="tight")
print(f"Saved: {out}")
