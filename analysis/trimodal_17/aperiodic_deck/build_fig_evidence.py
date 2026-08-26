#!/usr/bin/env python3
"""Evidence-strength bar chart (literature judgment calls, unchanged from
the original brief -- not tied to our own data, ratings are qualitative)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
TEAL = "#0F6E56"; GRAY = "#888780"; INK = "#2C2C2A"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRAY,
    "axes.linewidth": 1.0, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": GRAY, "ytick.color": GRAY, "figure.dpi": 200, "savefig.dpi": 200,
})

labels = ["Slope indexes E/I\n(Donoghue 2020; Stanyard 2024)",
          "Interventions shift 1/f\n(Dziego 2024; Satzer 2025)",
          "E/I mapping not 1:1\n(Salvatore 2024)",
          "BPD NF benefit\n(Zopfs 2023; Paret 2025)"]
values = [7, 6, 5, 4]

fig, ax = plt.subplots(figsize=(7.0, 4.6))
y = range(len(labels))[::-1]
ax.barh(y, values, color=TEAL, height=0.55)
for yi, v in zip(y, values):
    ax.text(v + 0.15, yi, str(v), va="center", fontsize=12, fontweight="bold", color=INK)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=11)
ax.set_xlim(0, 10)
ax.set_xlabel("evidence strength (/10)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.tick_params(left=False)
fig.tight_layout()
fig.savefig(FIGS / "fig_evidence.png")
plt.close(fig)
print("Saved fig_evidence.png")
