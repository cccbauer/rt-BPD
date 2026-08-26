#!/usr/bin/env python3
"""
build_deck.py
python-pptx port of build_deck.js (no Node.js/pptxgenjs available in
this environment). Same palette, layout, and slide content, with:
  - fig4, fig6, fig7 swapped for the REAL versions (was synthetic)
  - a new slide (7b) for the guarded brain-behavior scatter (fig8)
  - slide 8 caveat #2 and slide 9/10 text updated with the REAL
    within-session (analysis B) and brain-behavior (analysis C) numbers
    from analyze_followup.py, instead of the predicted/schematic text.
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).resolve().parent
FIGS = HERE / "figs"
OUT = HERE / "aperiodic_exponent_deck.pptx"

INDIGO = RGBColor(0x26, 0x21, 0x5C)
PURPLE = RGBColor(0x53, 0x4A, 0xB7)
TEAL = RGBColor(0x0F, 0x6E, 0x56)
TEALM = RGBColor(0x1D, 0x9E, 0x75)
AMBER = RGBColor(0xEF, 0x9F, 0x27)
CORAL = RGBColor(0xD8, 0x5A, 0x30)
INK = RGBColor(0x2C, 0x2C, 0x2A)
GRAY = RGBColor(0x6B, 0x6A, 0x64)
GRAYL = RGBColor(0xB4, 0xB2, 0xA9)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)
LAV = RGBColor(0xF3, 0xF2, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD = "Century Schoolbook"
BODY = "Calibri"

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_slide(bg=PAPER):
    s = prs.slides.add_slide(BLANK)
    rect = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.fill.background()
    rect.shadow.inherit = False
    s.shapes._spTree.remove(rect._element)
    s.shapes._spTree.insert(2, rect._element)
    return s


def add_title(s, text, color=INK, size=31, top=Inches(0.42), left=Inches(0.6), width=Inches(12.1)):
    box = s.shapes.add_textbox(left, top, width, Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color
    r.font.name = HEAD
    return box


def add_body(s, lines, left, top, width, height=Inches(5.0), size=16, color=INK, valign_top=True):
    box = s.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(line, tuple):
            text, kwargs = line
        else:
            text, kwargs = line, {}
        p.space_after = Pt(4) if text == "" else Pt(kwargs.get("space_after", 8))
        r = p.add_run()
        r.text = text
        r.font.size = Pt(kwargs.get("size", size))
        r.font.bold = kwargs.get("bold", False)
        r.font.italic = kwargs.get("italic", False)
        r.font.color.rgb = kwargs.get("color", color)
        r.font.name = BODY
    return box


def add_image(s, path, left, top, width=None, height=None):
    if Path(path).exists():
        return s.shapes.add_picture(str(path), left, top, width=width, height=height)
    return None


def add_caption(s, text, left, top, width):
    box = s.shapes.add_textbox(left, top, width, Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(11)
    r.font.italic = True
    r.font.color.rgb = GRAY
    r.font.name = BODY


def add_footer(s, text, color=GRAY):
    box = s.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.1), Inches(0.35))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(10)
    r.font.color.rgb = color
    r.font.name = BODY


# ================= Slide 1: title =================
s = add_slide(bg=INDIGO)
box = s.shapes.add_textbox(Inches(0.8), Inches(2.1), Inches(11.7), Inches(1.0))
p = box.text_frame.paragraphs[0]
r = p.add_run(); r.text = "The aperiodic exponent"
r.font.size = Pt(46); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = HEAD

box = s.shapes.add_textbox(Inches(0.8), Inches(3.15), Inches(11.0), Inches(0.8))
p = box.text_frame.paragraphs[0]
r = p.add_run(); r.text = "A candidate EEG marker of neurofeedback response in borderline personality disorder"
r.font.size = Pt(20); r.font.color.rgb = RGBColor(0xC9, 0xC6, 0xEE); r.font.name = BODY

box = s.shapes.add_textbox(Inches(0.8), Inches(4.35), Inches(11.0), Inches(0.9))
tf = box.text_frame
p = tf.paragraphs[0]; r = p.add_run(); r.text = "Simultaneous EEG–fMRI neurofeedback study"
r.font.size = Pt(14); r.font.color.rgb = RGBColor(0x9C, 0x97, 0xCF); r.font.name = BODY
p2 = tf.add_paragraph(); r2 = p2.add_run(); r2.text = "swglab  ·  n = 17"
r2.font.size = Pt(14); r2.font.color.rgb = RGBColor(0x9C, 0x97, 0xCF); r2.font.name = BODY

from pptx.enum.shapes import MSO_CONNECTOR
def add_line(s, x1, y1, x2, y2, color, width_pt=3):
    conn = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)

add_line(s, 0.85, 5.7, 3.05, 4.8, PURPLE)
add_line(s, 3.2, 5.7, 5.4, 4.3, TEALM)
add_line(s, 5.55, 5.7, 7.75, 3.8, AMBER)
box = s.shapes.add_textbox(Inches(0.85), Inches(5.85), Inches(7), Inches(0.4))
p = box.text_frame.paragraphs[0]; r = p.add_run(); r.text = "flatter → steeper"
r.font.size = Pt(12); r.font.color.rgb = RGBColor(0x9C, 0x97, 0xCF); r.font.name = BODY

# ================= Slide 2: what is it =================
s = add_slide()
add_title(s, "What is the aperiodic exponent?")
add_body(s, [
    ("Every EEG power spectrum has two parts.", {"bold": True, "space_after": 10}),
    ("A broadband aperiodic background — power falling off with frequency as roughly "
     "1/fʳ — plus narrowband periodic oscillations (alpha, beta) riding on top.",
     {"space_after": 10}),
    ("The exponent χ describes how steeply that background falls. On linear axes it is "
     "invisible: low frequencies swamp the plot and the oscillations barely register.",
     {}),
], Inches(0.6), Inches(1.7), Inches(5.9), Inches(3.6))
add_image(s, FIGS / "fig1_linear.png", Inches(6.85), Inches(1.55), width=Inches(6.0))
add_caption(s, "Fig 1. Raw resting EEG spectrum on linear axes. The 1/f falloff dominates; "
               "the alpha peak is only a faint ripple — which is why the spectrum is "
               "analysed in log-log space.", Inches(6.85), Inches(5.55), Inches(6.0))

# ================= Slide 3: log-log reveal =================
s = add_slide()
add_title(s, "Take the log of both axes")
add_image(s, FIGS / "fig2_loglog.png", Inches(0.55), Inches(1.55), width=Inches(6.0))
add_caption(s, "Fig 2. The same spectrum, log-log. A power law becomes a straight line "
               "whose slope is −χ; oscillations sit above it as clean bumps.",
            Inches(0.55), Inches(5.55), Inches(6.0))
add_body(s, [
    ("log P(f) = offset − χ · log f", {"bold": True, "color": PURPLE, "size": 18, "space_after": 12}),
    ("The aperiodic background is now a ruler-straight line.", {"space_after": 8}),
    ("•  Its slope is the negative exponent (−χ)", {"space_after": 6}),
    ("•  Its height is the offset", {"space_after": 6}),
    ("•  Oscillations become bumps above the line", {"space_after": 12}),
    ("Fitting slope and bumps jointly stops an alpha-power change from masquerading as a slope change.",
     {"italic": True, "color": GRAY}),
], Inches(6.95), Inches(1.75), Inches(5.9), Inches(3.6))

# ================= Slide 4: specparam =================
s = add_slide()
add_title(s, "How it is measured: specparam / FOOOF")
add_image(s, FIGS / "fig3_specparam.png", Inches(0.7), Inches(1.6), width=Inches(11.9))
add_caption(s, "Fig 3. specparam (Donoghue et al. 2020) models the log-spectrum as an "
               "aperiodic component (offset + exponent, optional knee) plus a Gaussian per "
               "oscillatory peak. The exponent χ is the single parameter carried into statistics.",
            Inches(0.7), Inches(5.35), Inches(11.9))
box = s.shapes.add_textbox(Inches(0.7), Inches(6.15), Inches(11.9), Inches(0.6))
box.fill.solid(); box.fill.fore_color.rgb = LAV
tf = box.text_frame; tf.word_wrap = True; tf.margin_left = Pt(8); tf.margin_top = Pt(6)
p = tf.paragraphs[0]
r = p.add_run(); r.text = "Reporting checklist:  "; r.font.bold = True; r.font.size = Pt(13); r.font.name = BODY; r.font.color.rgb = INK
r2 = p.add_run()
r2.text = ("fit range 2–40 Hz (this analysis)  ·  aperiodic mode: fixed (no knee)  ·  "
           "average reference  ·  Welch PSD, nperseg=1024  ·  per-channel fit (no R²/error "
           "filtering applied yet — see note)")
r2.font.size = Pt(13); r2.font.name = BODY; r2.font.color.rgb = INK

# ================= Slide 5: E/I grounding =================
s = add_slide()
add_title(s, "Why we expected a change: the slope–E/I link")
add_image(s, FIGS / "fig5_ei.png", Inches(6.85), Inches(1.6), width=Inches(6.0))
add_caption(s, "Fig 4. Interpretive frame grounding the hypothesis. Schematic after "
               "Donoghue et al. 2020; Duma et al. 2024.", Inches(6.85), Inches(5.55), Inches(6.0))
add_body(s, [
    ("The grounding claim.", {"bold": True, "space_after": 8}),
    ("A steeper slope (larger χ) is read as a shift toward relatively more cortical "
     "inhibition; a flatter slope toward relative excitation.", {"space_after": 10}),
    ("If neurofeedback nudges cortical E/I toward inhibition, it should show up as a "
     "steeper 1/f slope — a concrete, testable prediction.", {"space_after": 10}),
    ("Supported by:  Donoghue et al. 2020; Stanyard et al. 2024; Duma et al. 2024; Chien et al. 2026.",
     {"italic": True, "color": GRAY, "size": 12}),
], Inches(0.6), Inches(1.8), Inches(5.9), Inches(3.7))

# ================= Slide 6: evidence strength =================
s = add_slide()
add_title(s, "What the literature supports — and how strongly")
add_image(s, FIGS / "fig_evidence.png", Inches(0.5), Inches(1.55), width=Inches(7.3))
add_body(s, [
    ("Reading the graded evidence", {"bold": True, "size": 17, "space_after": 10}),
    ("The interpretive chain is well supported at its base (slope ~ E/I) and gets "
     "progressively more tentative toward the clinical end.", {"space_after": 10}),
    ("BPD neurofeedback evidence remains preliminary — mostly single-arm or case work, "
     "with learned signal modulation not yet reliably tied to clinical benefit.",
     {"space_after": 10}),
    ("So our result should be framed as a treatment-sensitive state marker, not a "
     "validated biomarker.", {"bold": True, "color": CORAL}),
], Inches(8.0), Inches(1.8), Inches(4.85), Inches(4.8), size=15)
add_caption(s, "Evidence-strength ratings summarised from the provided Consensus literature review.",
            Inches(0.5), Inches(6.75), Inches(7.3))

# ================= Slide 7: our result (REAL) =================
s = add_slide()
add_title(s, "Our result: the exponent steepens after training")
add_image(s, FIGS / "fig4_prepost.png", Inches(0.4), Inches(1.35), width=Inches(6.1))
add_image(s, FIGS / "fig7_topo.png", Inches(6.75), Inches(1.4), width=Inches(3.65))
add_body(s, [
    ("Frontal, central, parietal", {"bold": True, "size": 15, "space_after": 4}),
    ("exponents all increase", {"bold": True, "size": 15, "space_after": 8}),
    ("nf1_pre → nf2_post", {"color": TEAL, "bold": True, "size": 14, "space_after": 8}),
    ("p_fdr = .0004 / .0005 / .003", {"size": 13, "space_after": 6}),
    ("Occipital: n.s. (p_fdr=.083)", {"color": GRAY, "size": 13}),
], Inches(10.55), Inches(1.7), Inches(2.55), Inches(2.6), size=13)
box = s.shapes.add_textbox(Inches(0.4), Inches(5.15), Inches(12.5), Inches(1.6))
box.fill.solid(); box.fill.fore_color.rgb = LAV
tf = box.text_frame; tf.word_wrap = True; tf.margin_left = Pt(10); tf.margin_top = Pt(8)
p = tf.paragraphs[0]
r = p.add_run()
r.text = ("Both figures are real data (not schematics): left is the actual group-average "
          "frontal-ROI spectrum (n=17) with its own specparam fit; right is the real "
          "per-channel topomap of the mean change. The fronto-central-parietal pattern "
          "with occipital sparing argues against a purely global arousal or drift "
          "explanation — some regional specificity is present.")
r.font.size = Pt(13); r.font.name = BODY; r.font.color.rgb = INK
add_footer(s, "results/aperiodic_topomap.png, group_spectrum_frontal.json  ·  scripts/lmm_aperiodic.py")

# ================= Slide 7b (NEW): guarded brain-behavior scatter =================
s = add_slide()
add_title(s, "Exponent change vs ZAN-BPD-SR change — a guarded test", size=27)
add_image(s, FIGS / "fig8_scatter.png", Inches(0.4), Inches(1.5), width=Inches(7.3))
add_body(s, [
    ("Predicted sign, stated before looking:", {"bold": True, "size": 15, "space_after": 4}),
    ("steeper exponent (more inhibition) should track WITH improvement "
     "(more negative ZAN change) → a NEGATIVE correlation.", {"size": 14, "space_after": 12}),
    ("Guardrails applied:", {"bold": True, "size": 15, "space_after": 4}),
    ("• composite of the 3 significant ROIs, one planned test (not 3)", {"size": 13, "space_after": 4}),
    ("• ZANBPD_pre covariate (regression-to-mean, r=−0.51 in this cohort)", {"size": 13, "space_after": 4}),
    ("• leverage check: sub-rtbpd041 removed (largest ZAN change, PAIBOR z=−3.34)", {"size": 13, "space_after": 4}),
    ("• 95% CI reported, not just p", {"size": 13, "space_after": 12}),
    ("Result: r=0.28, p=0.27, 95% CI [−0.23, 0.67] (n=17); adjusted for ZANBPD_pre: "
     "r=0.20, p=0.45; drop leverage subject: r=0.23, p=0.40.", {"size": 13, "space_after": 8}),
    ("The trend runs POSITIVE — opposite the predicted direction — and is robust "
     "to the covariate and the leverage subject. Underpowered to detect a moderate "
     "effect either way; not evidence of no relationship, but no support for the "
     "hypothesized direction either.", {"bold": True, "color": CORAL, "size": 13}),
], Inches(8.0), Inches(1.55), Inches(4.85), Inches(5.3), size=13)
add_footer(s, "aperiodic_deck/analyze_followup.py, followup_analysis_summary.txt  ·  guarded per HANDOFF_BRIEF.md §2C")

# ================= Slide 8: caveats =================
s = add_slide()
add_title(s, "Reading it honestly: four caveats")
cav = [
    ("Exponent ≠ direct inhibition readout",
     "GABAergic drugs steepen the slope as predicted, but ketamine, GABA antagonists "
     "and interneuron suppression break the simple E/I rule (Salvatore et al. 2024). "
     "Say “consistent with”, not “measures”.", CORAL),
    ("The clinical link trend runs the WRONG way, and remains underpowered",
     "Guarded composite test: r=0.28 (95% CI [−0.23, 0.67], n=17) — positive, not the "
     "predicted negative sign, robust to a regression-to-the-mean covariate and to "
     "removing the highest-leverage subject. A moderate effect of either sign cannot "
     "be excluded at this n.", AMBER),
    ("Pre→post spans the whole session — partially, not fully, addressed",
     "The 2×2 phase×session test shows a similarly-sized step in both sessions "
     "(interaction p=0.66, favors a repeatable mechanism over a smooth ramp) but ALSO "
     "a significant between-session level shift (p=0.011) that a no-NF control "
     "would be needed to rule out as added drift.", PURPLE),
    ("No R²/fit-error quality screening applied yet",
     "specparam fit quality (R², error) per channel×condition has not been used to "
     "exclude poor fits from the group analysis — a planned QC step, not yet run.", GRAY),
]
cy = 1.55
for h, b, c in cav:
    bar = s.shapes.add_shape(1, Inches(0.6), Inches(cy), Inches(0.14), Inches(1.25))
    bar.fill.solid(); bar.fill.fore_color.rgb = c; bar.line.fill.background(); bar.shadow.inherit = False
    add_body(s, [(h, {"bold": True, "size": 16, "space_after": 4}), (b, {"size": 13})],
             Inches(1.0), Inches(cy), Inches(11.6), Inches(1.3), size=13)
    cy += 1.42

# ================= Slide 9: within-session step test (REAL) =================
s = add_slide()
add_title(s, "The test that separates neurofeedback from drift")
add_image(s, FIGS / "fig6_drift.png", Inches(6.55), Inches(1.55), width=Inches(6.3))
add_caption(s, "Fig 6. Real composite (frontal+central+parietal) exponent, all 4 conditions, n=17.",
            Inches(6.55), Inches(5.5), Inches(6.3))
add_body(s, [
    ("2×2 phase (pre/post) × session (nf1/nf2) LMM, real data:", {"bold": True, "size": 15, "space_after": 8}),
    ("Phase main effect (avg. step, both sessions): coef=0.152, p=0.086", {"size": 13, "space_after": 4}),
    ("Session main effect (nf2 higher than nf1 overall): coef=0.226, p=0.011", {"size": 13, "space_after": 4}),
    ("Phase × session interaction: coef=−0.056, p=0.658", {"size": 13, "space_after": 10}),
    ("A non-significant interaction means the step is similarly sized in BOTH "
     "sessions — evidence favoring a repeatable, NF-linked step over a smooth "
     "monotonic ramp.", {"color": TEAL, "bold": True, "size": 13, "space_after": 10}),
    ("But the significant session main effect shows a real residual shift between "
     "sessions too — this design, without a no-NF control condition, cannot fully "
     "separate a cumulative NF effect from ordinary drift. Mixed evidence, not a "
     "clean verdict either way.", {"italic": True, "color": INK, "size": 13}),
], Inches(0.6), Inches(1.55), Inches(5.6), Inches(4.5), size=13)
add_footer(s, "aperiodic_deck/analyze_followup.py — analysis B  ·  followup_analysis_summary.txt")

# ================= Slide 10: summary (dark) =================
s = add_slide(bg=INDIGO)
box = s.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11), Inches(0.9))
p = box.text_frame.paragraphs[0]
r = p.add_run(); r.text = "Summary"
r.font.size = Pt(34); r.font.bold = True; r.font.color.rgb = WHITE; r.font.name = HEAD
add_body(s, [
    ("•  The aperiodic exponent is the slope of the 1/f EEG background, isolated from "
     "oscillations by specparam.", {"space_after": 12}),
    ("•  Fronto-central-parietal exponents increased pre→post (p_fdr ≤ .003; occipital "
     "n.s.), consistent with a shift toward relatively more inhibited cortical dynamics.",
     {"space_after": 12}),
    ("•  A within-session step test finds a similarly-sized step in both NF sessions "
     "(interaction p=0.66) — some support for an NF-linked mechanism — but also a "
     "significant between-session shift (p=0.011) that isn't fully explained without "
     "a no-NF control.", {"space_after": 12}),
    ("•  The guarded exponent-change vs ZAN-BPD-SR test found a small, non-significant "
     "trend running OPPOSITE the predicted direction (r=0.28, 95% CI [−0.23,0.67]), "
     "robust to regression-to-the-mean and leverage checks.", {"space_after": 12}),
    ("•  Net: a real, regionally-specific, partially session-repeatable state marker — "
     "not (yet) a validated clinical biomarker, and the clinical-link evidence so far "
     "does not point the predicted direction.", {"bold": True, "color": RGBColor(0x9F, 0xE1, 0xCB), "space_after": 0}),
], Inches(0.8), Inches(1.8), Inches(11.6), Inches(5.0), size=16, color=RGBColor(0xE8, 0xE6, 0xF5))

prs.save(str(OUT))
print(f"Saved: {OUT}")
