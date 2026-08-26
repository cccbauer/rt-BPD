"""
_sig_annotate.py
Shared helper for adding a significance bracket + asterisks between two
x-positions on a plot, using the already-computed LMM p-value for that
contrast (never recomputed here -- just annotates).
"""


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def add_sig_bracket(ax, x1, x2, y, p, height=0.03, color="#0b0b0b", fontsize=11):
    """Draw a bracket from x1 to x2 at height y (axis data coords), with
    stars (or 'ns') label centered above it. height is the bracket's
    vertical tick size, in axis-fraction units of the current y-range."""
    y0, y1 = ax.get_ylim()
    tick = (y1 - y0) * height
    ax.plot([x1, x1, x2, x2], [y, y + tick, y + tick, y], color=color, linewidth=1.2, clip_on=False)
    ax.text((x1 + x2) / 2, y + tick * 1.3, stars(p), ha="center", va="bottom",
             fontsize=fontsize, color=color, fontweight="bold")
