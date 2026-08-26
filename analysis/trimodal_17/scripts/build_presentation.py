#!/usr/bin/env python3
"""
build_presentation.py
Builds a PowerPoint summarizing the trimodal_17 fMRI story: MPFC-PCC/ACC
as a robust group-level target-engagement signature (decreases with
neurofeedback, universally, but doesn't track who improves), vs
MPFC-lDLPFC as an individual-differences outcome marker (no group
effect, but its direction of change strongly predicts ZAN-BPD-SR
improvement) -- plus clinical benefit for context.
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
OUT = RESULTS / "rtBPD_trimodal17_fMRI_story.pptx"
APERIODIC_FIGS = HERE.parent / "aperiodic_deck" / "figs"

INK = RGBColor(0x0B, 0x0B, 0x0B)
GRAY = RGBColor(0x89, 0x87, 0x81)
BLUE = RGBColor(0x2A, 0x78, 0xD6)
BG = RGBColor(0xFF, 0xFF, 0xFF)
LIGHTBG = RGBColor(0xF5, 0xF5, 0xF3)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_slide(bg=BG):
    slide = prs.slides.add_slide(BLANK)
    rect = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.fill.background()
    rect.shadow.inherit = False
    slide.shapes._spTree.remove(rect._element)
    slide.shapes._spTree.insert(2, rect._element)
    return slide


def add_title(slide, text, top=Inches(0.4), size=28, color=INK, bold=True, left=Inches(0.6), width=Inches(12.1)):
    box = slide.shapes.add_textbox(left, top, width, Inches(0.9))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = "Calibri"
    return box


def add_body(slide, lines, left=Inches(0.6), top=Inches(1.3), width=Inches(6.0), height=Inches(5.5),
             size=15, color=INK):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(line, tuple):
            text, kwargs = line
        else:
            text, kwargs = line, {}
        p.space_after = Pt(4) if text == "" else Pt(8)
        r = p.add_run()
        r.text = text
        r.font.size = Pt(kwargs.get("size", size))
        r.font.bold = kwargs.get("bold", False)
        r.font.italic = kwargs.get("italic", False)
        r.font.color.rgb = kwargs.get("color", color)
        r.font.name = "Calibri"
    return box


def add_image(slide, path, left, top, width=None, height=None):
    return slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def add_footer(slide, text):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.0), Inches(0.35))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(10)
    r.font.color.rgb = GRAY
    r.font.name = "Calibri"


# ---------- Slide 1: Title ----------
s = add_slide(bg=LIGHTBG)
box = slide_title = s.shapes.add_textbox(Inches(0.8), Inches(2.6), Inches(11.7), Inches(1.5))
tf = box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run()
r.text = "rt-BPD Neurofeedback: fMRI Connectivity Findings"
r.font.size = Pt(40)
r.font.bold = True
r.font.color.rgb = INK
r.font.name = "Calibri"
p2 = tf.add_paragraph()
p2.space_before = Pt(14)
r2 = p2.add_run()
r2.text = "Trimodal cohort, n=17  |  MPFC seed-based resting-state connectivity"
r2.font.size = Pt(18)
r2.font.color.rgb = GRAY
r2.font.name = "Calibri"

# ---------- Slide 2: Study design ----------
s = add_slide()
add_title(s, "Study design")
add_body(s, [
    "Real-time fMRI neurofeedback targeting CEN-DMN diametric activity, aiming to reduce",
    "DMN-linked rumination in Borderline Personality Disorder.",
    "",
    ("5 resting-state conditions per subject:", {"bold": True}),
    "loc  →  nf1 pre  →  nf1 post  →  nf2 pre  →  nf2 post",
    "",
    "Two neurofeedback training sessions (nf1, nf2), each with a resting scan",
    "immediately before and after training.",
    "Seed: MPFC (medial prefrontal cortex) — the neurofeedback target region.",
    "Clinical outcome: ZAN-BPD-SR, PAI-BOR, PHQ-9, PANAS (Baseline vs Post-treatment).",
], width=Inches(11.8), size=18)
add_footer(s, "analysis/trimodal_17  •  n=17 complete trimodal cohort (clinical + fMRI + EEG)")

# ---------- Slide 2b: Inclusion / exclusion flowchart ----------
s = add_slide()
add_title(s, "Cohort selection: 46 enrolled -> 17 trimodal")
img = RESULTS / "inclusion_exclusion_flowchart.png"
if img.exists():
    add_image(s, img, Inches(4.05), Inches(0.95), height=Inches(6.35))
add_footer(s, "analysis/master_prepost_availability.csv  •  scripts/plot_inclusion_flowchart.py  •  rtbpd013 excluded per trimodal_17/README.md (nf2 fMRI runs 01-03 missing)")

# ---------- Slide 3: Clinical benefit ----------
s = add_slide()
add_title(s, "Clinical benefit: Baseline → Post-treatment")
img = RESULTS / "clinical_prepost_combined.png"
if img.exists():
    add_image(s, img, Inches(0.5), Inches(1.3), width=Inches(12.3))
add_footer(s, "4 of 5 scales improve significantly (PAI-BOR p=0.015, PANAS-neg p<0.0001, PHQ-9 p=0.009, ZAN-BPD-SR p=0.001); PANAS-pos unchanged, as expected.")

# ---------- Slide 4: PCC/ACC target engagement (brain image) ----------
s = add_slide()
add_title(s, "MPFC-PCC/ACC connectivity decreases: nf2_post < loc")
img = RESULTS / "PCC_ACC_nf2_post_gt_loc.png"
if img.exists():
    add_image(s, img, Inches(0.6), Inches(1.3), width=Inches(6.2))
add_body(s, [
    ("A robust, group-level effect.", {"bold": True, "size": 17}),
    "Two clusters (posteromedial PCC-like, anterior ACC/mid-frontal-like)",
    "show significantly reduced connectivity with the MPFC seed by nf2_post",
    "compared to the loc baseline (negative T, both clusters).",
    ("", {}),
    ("Confirms the core neurofeedback hypothesis:", {"bold": True, "size": 17}),
    "the intervention engages its intended neural target — DMN self-",
    "referential connectivity — across the sample, not just in responders.",
], left=Inches(7.1), top=Inches(1.5), width=Inches(5.8), size=15)
add_footer(s, "results/PCC_ACC_nf2_post_gt_loc.png  •  scripts/lmm_fox_mpfc_pcc.py: nf1_pre vs nf2_post coef=-0.0582, p=0.0049")

# ---------- Slide 5: PCC line plot ----------
s = add_slide()
add_title(s, "MPFC-PCC connectivity across all 5 conditions")
img = RESULTS / "fox_mpfc_pcc_scatter.png"
if img.exists():
    add_image(s, img, Inches(2.6), Inches(1.3), width=Inches(8.0))
add_footer(s, "Individual subjects (gray) + group mean ± SEM (blue). ** nf1_pre vs nf2_post, p=0.0049.")

# ---------- Slide 6: lDLPFC brain image ----------
s = add_slide()
add_title(s, "MPFC-lDLPFC: an individual-differences outcome marker")
img = RESULTS / "lDLPFC_corr_ZANBPD.png"
if img.exists():
    add_image(s, img, Inches(0.6), Inches(1.3), width=Inches(6.2))
add_body(s, [
    ("No group-level effect.", {"bold": True, "size": 17}),
    "MPFC-lDLPFC connectivity shows no significant change on average",
    "(LMM omnibus p=0.46) — unlike PCC/ACC, this is not something",
    "neurofeedback moves for everyone.",
    ("", {}),
    ("But it strongly predicts who improves.", {"bold": True, "size": 17}),
    "This cluster was found by correlating the loc→nf2_post connectivity",
    "change directly with clinical change — ZAN-BPD-SR change alone",
    "correlates with it at r=0.816, p=0.0001 (n=17).",
], left=Inches(7.1), top=Inches(1.5), width=Inches(5.8), size=15)
add_footer(s, "results/lDLPFC_corr_ZANBPD.png  •  scripts/stats_fox_mpfc_ldlpfc.py")

# ---------- Slide 7: lDLPFC correlation + response split ----------
s = add_slide()
add_title(s, "lDLPFC connectivity change tracks ZAN-BPD-SR improvement")
img1 = RESULTS / "fox_mpfc_ldlpfc_vs_ZANBPD_change_scatter.png"
img2 = RESULTS / "fox_mpfc_ldlpfc_by_response_scatter.png"
if img1.exists():
    add_image(s, img1, Inches(0.5), Inches(1.2), width=Inches(5.8))
if img2.exists():
    add_image(s, img2, Inches(6.6), Inches(1.35), width=Inches(6.3))
add_footer(s, "Left: brain-behavior correlation (r=0.816, p=0.0001). Right: median-split by ZAN-BPD-SR change — responders and non-responders move in opposite directions from loc to nf2_post.")

# ---------- Slide 8: Precuneus + ACC/mid-frontal (secondary individual-differences clusters) ----------
s = add_slide()
add_title(s, "Two more individual-differences clusters (same pattern)")
add_body(s, [
    ("MPFC-precuneus (MNI [-18,-72,50])", {"bold": True, "size": 16}),
    "No group effect (p=0.87). Connectivity change (nf1_pre→nf2_post) vs",
    "ZAN-BPD-SR change: r=-0.551, p=0.022.",
    ("", {}),
    ("MPFC-ACC/mid-frontal (MNI [-32,22,60])", {"bold": True, "size": 16}),
    "No group effect (p=0.67). Same contrast: r=-0.664, p=0.0036 — the",
    "strongest of the three change-correlation clusters.",
    "",
    "Both: increasing connectivity (nf1_pre→nf2_post) associates with more",
    "improvement — opposite sign convention from lDLPFC, but the same",
    "underlying phenomenon: individual direction of change, not group mean,",
    "is what predicts outcome.",
], left=Inches(0.6), top=Inches(1.3), width=Inches(6.0), size=15)
img = RESULTS / "fox_mpfc_accmidfrontal_by_response_scatter.png"
if img.exists():
    add_image(s, img, Inches(6.8), Inches(1.5), width=Inches(6.1))
add_footer(s, "results/fox_mpfc_precuneus_*, results/fox_mpfc_accmidfrontal_*")

# ---------- Slide 9: Motion QC (does FD confound the findings?) ----------
s = add_slide()
add_title(s, "Motion QC: is any of this driven by motion?")
img = RESULTS / "motion_confound_check.png"
if img.exists():
    add_image(s, img, Inches(0.4), Inches(1.35), width=Inches(12.5))
add_footer(s, "Connectivity CHANGE vs FD CHANGE, same contrast as each cluster's headline result. All |r|<=0.32, all p>0.21 — no significant motion confound for any of the 4 clusters.")

# ---------- Slide 10: Motion QC (FD by condition + denoising) ----------
s = add_slide()
add_title(s, "Motion QC: does motion itself track condition, and did denoising help?")
img1 = RESULTS / "motion_fd_by_condition.png"
img2 = RESULTS / "motion_denoising_qcfc.png"
if img1.exists():
    add_image(s, img1, Inches(0.4), Inches(1.3), width=Inches(6.1))
if img2.exists():
    add_image(s, img2, Inches(6.9), Inches(1.3), width=Inches(6.1))
add_footer(s, "Left: mean FD by condition (nf1_pre vs nf2_post not significant, p=0.11). Right: CONN QC-FC, whole connectome, before/after denoising (~4-7%, near the 5% chance level throughout).")

# ---------- Slide 11a: Aperiodicity intro (1/2) -- what is it, why log-log ----------
s = add_slide()
add_title(s, "A quick intro: what is the aperiodic exponent?")
add_body(s, [
    ("Every EEG power spectrum has two parts.", {"bold": True, "space_after": 10}),
    ("A broadband aperiodic background — power falling off with frequency as "
     "roughly 1/fχ — plus narrowband periodic oscillations (alpha, beta) riding on top.",
     {"space_after": 14}),
    ("The exponent χ describes how steeply that background falls. On linear axes "
     "it's invisible — low frequencies swamp the plot. Taking the log of both axes "
     "turns the 1/f falloff into a straight line: slope = −χ, height = offset, and "
     "oscillations become clean bumps above the line.", {}),
], left=Inches(0.6), top=Inches(1.5), width=Inches(5.9), size=15)
add_image(s, APERIODIC_FIGS / "fig2_loglog.png", Inches(6.85), Inches(1.35), width=Inches(6.0))
add_footer(s, "aperiodic_deck/figs/fig2_loglog.png (illustrative)  •  log P(f) = offset − χ · log f")

# ---------- Slide 11b: Aperiodicity intro (2/2) -- how measured + why it matters ----------
s = add_slide()
add_title(s, "How it's measured, and why we expected a change")
add_image(s, APERIODIC_FIGS / "fig3_specparam.png", Inches(0.5), Inches(1.35), width=Inches(6.3))
add_body(s, [
    ("specparam / FOOOF", {"bold": True, "size": 15, "space_after": 6}),
    ("(Donoghue et al. 2020) fits the log-spectrum as an aperiodic component "
     "(offset + exponent χ) plus a Gaussian per oscillatory peak — χ is the single "
     "parameter carried into statistics. Fit range 2–40Hz, fixed (no-knee) mode, "
     "average reference, Welch PSD (nperseg=1024).", {"size": 13, "space_after": 16}),
    ("The slope–E/I link", {"bold": True, "size": 15, "space_after": 6}),
    ("A steeper slope (larger χ) is read in the literature as a shift toward "
     "relatively more cortical inhibition; flatter toward relative excitation "
     "(Donoghue 2020; Gao, Peterson & Voytek 2017; Stanyard 2024; Duma 2024).",
     {"size": 13, "space_after": 10}),
    ("If neurofeedback nudges E/I toward inhibition, that's a steeper 1/f slope — "
     "a concrete, testable prediction we check next.", {"size": 13}),
], left=Inches(7.1), top=Inches(1.5), width=Inches(5.8), size=13)
add_footer(s, "aperiodic_deck/figs/fig3_specparam.png (illustrative)  •  reporting checklist matches scripts/extract_aperiodic.py")

# ---------- Slide 11: EEG topomap (is there a neurofeedback-related change?) ----------
s = add_slide()
add_title(s, "EEG: is there a neurofeedback-related change?")
add_body(s, [
    ("1/f aperiodic exponent — the one EEG signal that survives FDR", {"bold": True, "size": 16, "color": BLUE}),
    "Frontal, central, parietal exponents all increase nf1_pre→nf2_post",
    "(p_fdr = 0.0004, 0.0005, 0.003; occipital n.s.).",
    "",
    "A steeper 1/f slope is read in the literature as a shift toward relative",
    "cortical inhibition — plausible alongside clinical improvement, though it",
    "doesn't itself correlate with clinical change here (best r_fdr≈0.42, n.s.).",
], left=Inches(0.6), top=Inches(1.3), width=Inches(11.8), size=15)
img = RESULTS / "aperiodic_topomap.png"
if img.exists():
    add_image(s, img, Inches(3.55), Inches(4.0), width=Inches(6.2))
add_footer(s, "results/aperiodic_topomap.png  •  scripts/extract_aperiodic_topo.py, plot_aperiodic_topo.py")

# ---------- Slide 12: Full EEG battery (one signal against 59 nulls) ----------
s = add_slide()
add_title(s, "The full EEG battery: one signal against 59 nulls")
add_body(s, [
    "59 EEG measures tested for nf1_pre vs nf2_post: original 4-measure battery,",
    "extended 22-measure power/connectivity battery, 4 aperiodic exponents,",
    "4-class (12) and 5-class (15) microstate parameters, 2 eLORETA",
    "source-level MPFC-PCC connectivity measures.",
    "",
    "Exactly 3 survive FDR correction (within their own family) — all three are",
    "the aperiodic exponent. Everything else, including the measures directly",
    "analogous to the significant fMRI finding, came up null.",
], left=Inches(0.6), top=Inches(1.3), width=Inches(11.8), size=15)
img = RESULTS / "eeg_full_battery_top20.png"
if img.exists():
    add_image(s, img, Inches(4.15), Inches(4.05), width=Inches(4.6))
add_footer(s, "results/eeg_full_battery_summary.csv, eeg_full_battery_ranked.png (all 59)  •  scripts/eeg_full_battery_summary.py")

# ---------- Slide 12b: eLORETA source-level MPFC-PCC (does the fMRI finding replicate in EEG source space?) ----------
s = add_slide()
add_title(s, "Does the fMRI MPFC-PCC finding replicate in EEG source space?")
img1 = RESULTS / "loreta_mpfc_pcc_theta_scatter.png"
img2 = RESULTS / "loreta_mpfc_pcc_alpha_scatter.png"
if img1.exists():
    add_image(s, img1, Inches(0.3), Inches(1.3), width=Inches(6.2))
if img2.exists():
    add_image(s, img2, Inches(6.5), Inches(1.3), width=Inches(6.2))
box = s.shapes.add_textbox(Inches(0.4), Inches(5.55), Inches(12.5), Inches(1.35))
box.fill.solid(); box.fill.fore_color.rgb = LIGHTBG
tf = box.text_frame; tf.word_wrap = True; tf.margin_left = Pt(10); tf.margin_top = Pt(8)
p = tf.paragraphs[0]
r = p.add_run()
r.text = ("eLORETA-localized MPFC and PCC sources (fsaverage template, ~10mm seed labels at the "
          "same MNI coordinates as the fMRI seed/cluster), imaginary coherence. Theta: n.s. "
          "(p=0.19). Alpha: nominally p=0.050, but not robust — drops to p=0.60 once 2 "
          "high-leverage subjects are excluded, and a Wilcoxon test (no exclusions) gives "
          "p=0.33. Critically, BOTH point in the opposite direction from the fMRI result: "
          "connectivity trends UP with neurofeedback here, not down. No EEG-source-level "
          "support for the fMRI finding.")
r.font.size = Pt(13); r.font.name = "Calibri"; r.font.color.rgb = INK
add_footer(s, "scripts/extract_loreta_mpfc_pcc.py, lmm_loreta_mpfc_pcc.py  •  results/lmm_loreta_mpfc_pcc_summary.{txt,csv}")

# ---------- Slide 13: Synthesis ----------
s = add_slide(bg=LIGHTBG)
add_title(s, "Putting it together: two dissociable brain signatures")
add_body(s, [
    ("MPFC-PCC/ACC  —  target engagement", {"bold": True, "size": 18, "color": BLUE}),
    "Robust, universal, group-level decrease with neurofeedback.",
    "Does NOT predict clinical outcome (r=0.23-0.33, n.s.).",
    "→ Confirms the mechanism works as designed.",
    ("", {}),
    ("MPFC-lDLPFC / precuneus / ACC-midfrontal  —  outcome markers", {"bold": True, "size": 18, "color": BLUE}),
    "No group-level change on average.",
    "Individual DIRECTION of change strongly predicts ZAN-BPD-SR",
    "improvement (r up to 0.82).",
    "→ Explains WHO benefits, independent of whether the target was hit.",
    ("", {}),
    ("EEG converges: 1/f aperiodic exponent rises FDR-significantly (frontal/central/parietal) but, like PCC/ACC, doesn't predict clinical change — a second independent target-engagement signal.", {"italic": True, "size": 13, "color": GRAY}),
    ("", {}),
    ("Critically: PCC and lDLPFC change are statistically independent (all r<0.33,", {"bold": True, "size": 15}),
    ("n.s.) — two genuinely separate neural signatures, not two views of one effect.", {"bold": True, "size": 15}),
], width=Inches(11.8), size=15)
add_footer(s, "rt-BPD trimodal_17 analysis  •  2026-08-26")

prs.save(str(OUT))
print(f"Saved: {OUT}")
