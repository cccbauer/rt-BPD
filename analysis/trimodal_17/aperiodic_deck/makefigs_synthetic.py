"""
makefigs_synthetic.py
The conceptual/schematic figures from the original makefigs.py that the
handoff brief says to KEEP synthetic (fig1, fig2, fig3, fig5) -- fig4,
fig6, fig7 are superseded by real-data versions (build_fig4.py,
makefigs_real.py). Re-typed here to fix character-encoding corruption
(mojibake: e.g. "ÂµVÂ²/Hz" -> "µV²/Hz", "â" -> "→"/"−") that was present
in the pasted original file; content/design unchanged otherwise.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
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


def spectrum(f, offset=1.6, chi=1.4, peaks=((10, 0.55, 1.6), (20, 0.28, 2.2))):
    ap = 10 ** offset / f ** chi
    per = np.zeros_like(f)
    for (cf, amp, w) in peaks:
        per += amp * ap * np.exp(-(f - cf) ** 2 / (2 * w ** 2)) * 3
    return ap, ap + per


f = np.linspace(1, 45, 600)
ap, obs = spectrum(f)


def clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------- Fig 1: linear ----------
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.plot(f, obs, color=PURPLE, lw=2.4)
ax.annotate("alpha peak —\nbarely visible", xy=(10, obs[np.argmin(abs(f - 10))]),
            xytext=(18, obs.max() * 0.42), fontsize=11, color=GRAY,
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.2))
ax.text(20, obs.max() * 0.72, "steep 1/f falloff\ndominates the plot", fontsize=12, color=INK)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("power (µV²/Hz)")
ax.set_title("Raw spectrum — linear axes", fontweight="bold", loc="left")
clean(ax); fig.tight_layout(); fig.savefig(FIGS / "fig1_linear.png"); plt.close()

# ---------- Fig 2: log-log with aperiodic fit + peaks ----------
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.loglog(f, obs, color=PURPLE, lw=2.4, label="observed spectrum", zorder=3)
ax.loglog(f, ap, color=GRAY, lw=1.8, ls="--", label="aperiodic fit (1/f)", zorder=2)
ax.annotate("alpha", xy=(10, obs[np.argmin(abs(f - 10))]), xytext=(6, obs[np.argmin(abs(f - 10))] * 1.8),
            fontsize=11, color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1))
ax.annotate("beta", xy=(20, obs[np.argmin(abs(f - 20))]), xytext=(26, obs[np.argmin(abs(f - 20))] * 1.9),
            fontsize=11, color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1))
ax.text(2.2, ap[np.argmin(abs(f - 2.2))] * 0.28, "slope = −exponent (−χ)", color=GRAY, fontsize=11, rotation=-30)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("power (µV²/Hz)")
ax.set_title("Same spectrum — log-log axes", fontweight="bold", loc="left")
ax.legend(frameon=False, fontsize=11, loc="upper right")
clean(ax); fig.tight_layout(); fig.savefig(FIGS / "fig2_loglog.png"); plt.close()

# ---------- Fig 3: specparam decomposition (3 panels) ----------
fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.5))
per = obs - ap
for a in axs: clean(a)
axs[0].loglog(f, obs, color=PURPLE, lw=2.2); axs[0].set_title("full spectrum", loc="left", fontsize=13, fontweight="bold")
axs[1].loglog(f, ap, color=GRAY, lw=2.2, ls="--"); axs[1].set_title("aperiodic component", loc="left", fontsize=13, fontweight="bold")
axs[1].text(2, ap.min() * 1.4, "offset + exponent χ", color=GRAY, fontsize=11)
axs[2].semilogx(f, per, color=AMBER, lw=2.2); axs[2].axhline(0, color=GRAYL, lw=0.8)
axs[2].set_title("periodic component", loc="left", fontsize=13, fontweight="bold")
axs[2].text(11, per.max() * 0.85, "alpha", fontsize=10, color=INK); axs[2].text(21, per.max() * 0.4, "beta", fontsize=10, color=INK)
for a in axs: a.set_xlabel("frequency (Hz)")
axs[0].set_ylabel("power")
fig.suptitle("specparam / FOOOF splits the spectrum into two parts", x=0.02, ha="left", fontweight="bold", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.93]); fig.savefig(FIGS / "fig3_specparam.png"); plt.close()

# ---------- Fig 5: E/I grounding schematic ----------
fig, ax = plt.subplots(figsize=(6.2, 4.0))
anchor = 2.4
lf = np.log10(f)
steep = anchor - 1.8 * (lf - lf[0]); flat = anchor - 0.7 * (lf - lf[0])
ax.plot(f, steep, color=TEAL, lw=2.8, label="steeper slope → relatively more inhibition")
ax.plot(f, flat, color=CORAL, lw=2.8, label="flatter slope → relatively more excitation")
ax.set_xscale("log")
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("log power")
ax.set_yticks([])
ax.set_title("Interpretive frame: slope → E/I balance", fontweight="bold", loc="left")
ax.legend(frameon=False, fontsize=10.8, loc="upper right")
clean(ax)
fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.text(0.08, 0.01, "schematic after Donoghue et al. 2020; Gao et al. 2017", color=GRAYL,
         fontsize=9.5, style="italic", ha="left")
fig.savefig(FIGS / "fig5_ei.png"); plt.close()

print("done: fig1, fig2, fig3, fig5 (synthetic, kept per brief)")
