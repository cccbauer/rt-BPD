# Handoff brief — aperiodic exponent / neurofeedback deck

You are picking up a neuroscience analysis + presentation task. Below is the current
state, the analyses to run, and how to fold the results back into an existing slide deck.
Read the whole brief before writing code. Where a choice is flagged as a **decision**,
surface it to the user rather than silently picking.

You have (or should ask the user for) three files from the prior session:
- `aperiodic_exponent_deck.pptx` — the current 10-slide deck
- `build_deck.js` — pptxgenjs generator that builds that deck (edit this, not the binary)
- `makefigs.py` — matplotlib script that generates every figure into `figs/`

If `build_deck.js` / `makefigs.py` are missing, ask the user for them or rebuild from the
figure and slide descriptions in this brief.

---

## 1. Study context

Simultaneous EEG–fMRI neurofeedback study in borderline personality disorder (BPD),
n = 17, lab "swglab". Resting-state runs, EEG conditions:
`rest_loc, rest_nf1_pre, rest_nf1_post, rest_nf2_pre, rest_nf2_post`
(a localizer baseline plus two NF sessions, each with a pre and post).

**Finding so far (EEG):** the 1/f aperiodic exponent (specparam/FOOOF) increases from
`nf1_pre` to `nf2_post` at frontal, central and parietal channels
(p_fdr = .0004, .0005, .003), occipital n.s. A steeper slope is read in the literature as
a shift toward relatively more cortical inhibition. No significant exponent–symptom
correlation was found (best r_fdr ≈ 0.42, n.s.).

**Clinical covariates** live in `conn_clinical_covariates.txt` — whitespace-delimited,
one header row, 17 data rows. Columns (pre/post/change for each scale):
PAIBOR, PANASneg, PANASpos, PHQ9, ZANBPD. `*_change` == post − pre (verified).
Primary clinical outcome for this analysis is **ZAN-BPD-SR** (`ZANBPD_change`), where
**improvement is negative** (symptoms drop). Mean change ≈−4.65; 13/17 improved.

**Known data facts to respect:**
- Regression to the mean is present: corr(ZANBPD_pre, ZANBPD_change) = −0.51.
- **Subject 14 (row 14) is high-leverage**: largest ZAN improvement (−15) and a wild
  outlier on PAIBOR (z = −3.34, ≈41 points). Leverage on the ZAN regressor ≈ 0.26
  (> 2× mean). Any brain–behavior result MUST be checked with this subject removed.

---

## 2. Analyses to run

### A. specparam extraction + QC  (foundation for everything else)
Fit specparam per subject × condition × channel on the PSDs.
- **Decision:** fit range (suggest 2–45 Hz), aperiodic mode (`fixed` vs `knee` — check
  whether spectra bend over the chosen range; use `knee` if they do), EEG reference.
  Ask the user for these; they materially change the exponent.
- Save per-fit **R² and fit error**; exclude or flag poor fits. Report median R².
- Output a tidy table: `subject, condition, channel/region, exponent, offset, r2, error`.

### B. Within-session step analysis  (THE key next test — drift vs NF)
The existing pre–post effect spans the whole session, so it is confounded with
time-on-task drift. Separate the two:
- Plot exponent across all four NF conditions (`nf1_pre, nf1_post, nf2_pre, nf2_post`)
  for the significant fronto-central-parietal channels.
- Test two contrasts: (i) averaged pre–post change `(post − pre)` collapsed across
  sessions; (ii) session × time interaction. A monotonic ramp through all four →drift.
  A within-session step that partly resets between sessions and **repeats in both** →
  NF-specific effect.
- This is the analysis that would upgrade the claim from "state change" to "NF effect".
  Report it whether or not it comes out clean.

### C. Brain–behavior: exponent change vs ZAN-BPD-SR change
Goal: does the exponent change track symptom improvement? Guardrails are essential here
because n = 17 and because the earlier cluster was selected on the condition effect.
- **Avoid double-dipping / voodoo correlations.** Do NOT correlate ZAN change with
  exponents extracted from channels/clusters that were selected *because* they showed the
  condition effect. Either (a) test the covariate association independently across all
  channels with its own multiple-comparison correction, or (b) extract the exponent from
  an **independently/anatomically defined** region, not the functionally-significant one.
- **Covariates:** mean-center ZANBPD_change; **include ZANBPD_pre as a covariate** to
  absorb the regression-to-the-mean confound (r = −0.51). Model:
  `exponent_change ~ 1 + ZANBPD_change_centered + ZANBPD_pre`.
- **Leverage check (required):** refit with **subject 14 removed** and report whether the
  association survives. Plot the scatter with subject 14 marked.
- **Report the CI, not just p.** At n = 17 even r ≈ 0.42 has a 95% CI ≈ [−0.06, 0.75];
  frame any null as "underpowered to rule out a moderate effect," not "no relationship."
- Predicted sign: if NF steepens the slope (more inhibition) and improvement is negative
  ZAN change, the hypothesized association between exponent *increase* and symptom
  *improvement* is a **negative** slope on ZANBPD_change. State the predicted sign before
  looking.
- **Optional, only if the user asks:** the file has PAIBOR, PANASpos/neg, PHQ9 too.
  Testing all five is multiple comparisons — keep ZAN-BPD as the single planned test and
  label anything else exploratory.

---

## 3. Figures — regenerate to match the deck's style

All figures are generated by `makefigs.py` into `figs/` at 200 dpi. Keep the palette and
style so new figures are visually consistent with the deck:

```
INDIGO #26215C   PURPLE #534AB7   PURPLE_L #7F77DD
TEAL  #0F6E56    TEAL_M #1D9E75   AMBER  #EF9F27   CORAL #D85A30
GRAY  #888780    GRAYL  #B4B2A9   INK    #2C2C2A
font: DejaVu Sans; hide top/right spines; left-aligned bold titles.
```

Current figure files and what they show (replace the placeholder/synthetic ones with real
data as it becomes available):
- `fig1_linear.png` — linear PSD (conceptual, keep synthetic)
- `fig2_loglog.png` — log-log PSD + aperiodic fit (conceptual, keep synthetic)
- `fig3_specparam.png` — 3-panel decomposition (conceptual, keep synthetic)
- `fig4_prepost.png` — **replace with REAL group pre vs post aperiodic fit** from analysis A
- `fig5_ei.png` — E/I schematic (keep; it's an original schematic, not real data)
- `fig6_drift.png` — **replace with REAL 4-condition trajectory** from analysis B
- `fig7_topo.png` — F/C/P significant, O n.s. schematic; **replace with a real topomap**
  if you have channel coordinates (e.g. MNE `plot_topomap` of the exponent-change t-stat),
  otherwise keep the schematic.

New figures worth adding:
- Brain–behavior scatter (analysis C): exponent change vs ZANBPD_change, regression line
  + 95% CI band, subject 14 highlighted, with/without-S14 lines. Name `fig8_scatter.png`.

---

## 4. Fold results into the deck

Edit `build_deck.js` (a pptxgenjs script), not the packed XML. Layout is `LAYOUT_WIDE`
(13.33 × 7.5"). Figure → slide mapping in the current deck:
- Slide 4 → fig3 (specparam)  ·  Slide 5 → fig5 (E/I)  ·  Slide 7 → fig4 + fig7 (result)
- Slide 8 → caveats (text)     ·  Slide 9 → fig6 (drift-vs-NF test)

Steps:
1. Regenerate figures: `python3 makefigs.py` (after wiring in real data).
2. If adding the scatter, add a slide after slide 7 titled e.g. "Exponent change vs
   symptom change (ZAN-BPD-SR)" using `fig8_scatter.png`, and update slide 8's second
   caveat with the real r and CI once known.
3. Rebuild: `node build_deck.js`.
4. Validate: `python3 <pptx-skill>/scripts/office/validate.py aperiodic_exponent_deck.pptx`
   — fix any reported faults in the generator, not by hand-editing XML.
5. Visual QA: convert to PDF via LibreOffice, `pdftoppm -jpeg`, and eyeball every slide for
   overflow/overlap before declaring done.

pptxgenjs gotchas that bite: hex colors have **no** `#` and no alpha; set `pres.layout`
before adding slides; every `addText` needs `isTextBox: true`; on stacked charts
`dataLabelPosition` must be `ctr`/`inEnd`/`inBase` (never `outEnd`); build a fresh options
object per `add*` call.

---

## 5. Framing rules to preserve (do not soften these)

These are the honesty constraints the deck was built around — keep them intact in any text
you write:
- The exponent is **consistent with** an inhibition shift; it is **not a direct readout**
  of E/I. Pharmacology breaks the simple rule (Salvatore et al. 2024).
- The clinical null is **underpowered**, not evidence of no effect. Always report CIs.
- Until the within-session step (analysis B) is shown, the effect is a **treatment-sensitive
  state marker**, not a validated clinical biomarker. Don't overclaim.
- The E/I framework's primary source is Gao, Peterson & Voytek 2017 (add to citations if
  used); on-slide schematics are attributed "after Donoghue et al. 2020; Duma et al. 2024".
- All deck figures are original; do not paste copyrighted published figures without the
  user sourcing them and checking reuse terms.

If real EEG exponent data is not yet available, do analysis C on the covariates, wire up
the pipeline for A and B against the expected table schema in §2, and leave the synthetic
figures in place with a note in the slide notes that they are illustrative.
