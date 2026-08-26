# Trimodal cohort (clinical + fMRI + EEG), n=17

Home for all analysis on the rtBPD subjects with complete clinical,
resting-state fMRI, and EEG data. Subject list: `subjects.txt`.

## Cohort

```
rtbpd002, 003, 009, 010, 011, 015, 018, 026, 027, 028, 030, 038, 039,
041, 045, 046, 048
```

This is 17 of the 18 subjects named in the cluster CONN project
`analysis/rest/18_trimodal_20260818/` (that folder name is aspirational and
will be corrected once the 18th subject is resolved — see below).

- **rtbpd013 is excluded.** Its ses-nf2 resting-state data only has run-04;
  runs 01-03 are missing, so it fails the fMRI completeness bar the other 17
  meet (confirmed via the CONN project's `logfile.txt` BIDS import records,
  2026-08-25). Pending: locating the missing nf2 runs.
- fMRI and EEG are confirmed complete for all 17 (all nf1+nf2 rest runs
  imported; raw EEG present for every subject).
- Clinical scores: `clinical/scored_wide_nf1nf2_17.csv` now covers all 17
  subjects. `rtbpd041`/`rtbpd045` were added from the repo root's
  `analysis/clinical_scored_wide.csv` (already had their Baseline/
  Post-treatment scores) — filenames renamed from the historical "15" to
  "17" accordingly.

## Layout

- `clinical/` — outcome scale scores (PAI-BOR, PANAS, PHQ-9, ZAN-BPD-SR),
  moved here from the old `analysis/clinical/`.
- `fmri/` — resting-state fMRI connectivity analysis for this cohort.
- `eeg/` — EEG analysis for this cohort.
- `scripts/` — analysis scripts.
- `results/` — outputs.

## Analysis plan (2026-08-25)

Four questions, addressed systematically:

1. **fMRI MPFC-PCC connectivity, pre vs post** — done. Fox-style seed
   connectivity decreases significantly nf1_pre -> nf2_post (coef=-0.0582,
   p=0.0049). See `scripts/lmm_fox_mpfc_pcc.py`.
   - **Follow-up (2026-08-26): MPFC-frontal pole (cluster001, MNI
     [2,60,24])** — a second cluster from the same REX extraction as the
     PCC one above (cluster004, MNI [-20,-32,36]; whole-brain thresholded
     at voxel p<0.007, cluster p<0.05 in CONN). User found this cluster
     significant in CONN on both an F-test (sequential adjacent-
     difference contrast `[1,-1,0,0,0; 0,1,-1,0,0; 0,0,1,-1,0; 0,0,0,1,-1]`)
     and a directional linear-trend t-contrast `[2,1,0,-1,-2]` across the
     5 conditions. Replicated both in Python (Hotelling's T^2 for the
     F-test, one-sample t-test for the trend) plus the same LMM used for
     PCC — **all three converge on a strong, significant monotonic
     decrease**: LMM omnibus chi2(4)=24.60, p=0.00006; F-test
     F(4,13)=8.87, p=0.0011 (matches the CONN result); linear trend
     t(16)=6.44, p=0.000008. The decrease is front-loaded (loc->nf1_pre
     is the largest step, later transitions flatten). This is the
     strongest single fMRI finding in the whole analysis. See
     `fmri/fox_mpfc_frontalpole/`, `scripts/stats_fox_mpfc_frontalpole.py`,
     `scripts/plot_fox_mpfc_frontalpole.py`,
     `results/stats_fox_mpfc_frontalpole_summary.txt`,
     `results/fox_mpfc_frontalpole_scatter.png`.
2. **EEG measure, pre vs post** — done, **n=17 fully complete** (the
   original 2-subject raw-data gap was resolved 2026-08-25/26 — see
   `eeg/README.md` for the full recovery story: 3 subject-runs recovered
   from `sourcedata/EEG` that were never BIDS-exported, 2 subject-runs
   recovered via reconstructed scanner-trigger markers after a logging
   failure, and one subject's entire nf1 session turned out to be a
   mislabeled duplicate of nf2 and was corrected). All measures computed
   from `derivatives/eeg_preprocessed` (runs 1-2 averaged = pre-feedback
   rest, runs 3-4 = post-feedback rest, resampled to a common 250Hz; no
   EEG-loc session exists, so EEG only supports the 4-condition nf1/nf2
   pre/post design, not fMRI's 5-condition one).
   - **Original 4 pre-specified measures**: Fz-Pz imaginary coherence
     (theta, alpha) as the MPFC-PCC connectivity analog, frontal (Fz)
     theta power, frontal alpha asymmetry. **No significant pre/post
     effect on any of the 4** (all omnibus LR p > 0.19). Scripts:
     `scripts/extract_eeg_features.py`, `scripts/lmm_eeg.py`,
     `scripts/plot_eeg.py`. Results: `results/lmm_eeg_summary.txt`.
   - **Extended battery (2026-08-26, added at user request)**: 4
     canonical-band (delta/theta/alpha/beta) regional powers x 4 ROIs
     (frontal/central/parietal/occipital) = 16 measures, plus 3 more
     electrode-pair connectivity measures (F3-F4, P3-P4, Fz-Oz) x 2 bands
     = 6 measures. 22 measures total, BH-FDR corrected as one family
     since none were individually pre-registered. **No measure survived
     FDR correction** (lowest p_fdr=0.32, frontal theta power — same
     direction/measure as the one nominal hit in the original 4-measure
     set). Scripts: `scripts/extract_eeg_features_extended.py`,
     `scripts/lmm_eeg_extended.py`. Results:
     `results/lmm_eeg_extended_summary.{txt,csv}`.
   - **Microstates (2026-08-26, added at user request)**: canonical
     4-class (A-D) modified-k-means via `pycrostates` (a maintained
     MNE-ecosystem package), fit on all 17 subjects x 4 conditions
     pooled, backfit per subject x condition for time coverage, mean
     duration, and occurrence rate per class (12 measures). Chosen over
     the pre-existing but never-completed 7-class Custo-network scheme
     in `analysis/MNE/microstate_pda_v3/` (had a bug that crashed every
     prior attempt; fixed as a side effect of this work, see
     `eeg/README.md`, but the 4-class canonical solution is the more
     standard/defensible choice for a pre/post comparison). Also ran a
     5-class solution (A-E) the same way, 15 measures. **Neither
     survives FDR** (4-class lowest p_fdr=0.25; 5-class lowest
     p_fdr=0.57). Scripts: `scripts/extract_microstates.py`,
     `scripts/extract_microstates_5class.py`,
     `scripts/lmm_microstates.py`, `scripts/lmm_microstates_5class.py`.
     Results: `results/lmm_microstates_summary.{txt,csv}`,
     `results/lmm_microstates_5class_summary.{txt,csv}`.
     - **Follow-up (2026-08-26): is Microstate C's near-miss (raw
       p=0.053) real?** No. p_fdr=0.251 for this measure was never close
       to surviving correction; the raw p itself turns out to be an
       artifact of two high-leverage subjects (sub-rtbpd028's nf1_pre
       value, 0.51s, is 4-8x every other subject's value in any
       condition). Dropping that one subject alone moves p from 0.053 to
       0.184; dropping it plus sub-rtbpd027 (also elevated at nf1_pre)
       moves it to 0.675. A paired t-test and Wilcoxon signed-rank on the
       full n=17 (no exclusions) give p=0.197 and p=0.431 respectively.
       Confirmed null, not a trend worth chasing. See
       `scripts/investigate_microstate_C.py`,
       `results/microstate_C_outlier_check.{txt,png}`.
   - **1/f aperiodic exponent (2026-08-26, added at user request)**: via
     `fooof`, 4 ROIs. **The one significant EEG finding.** Frontal,
     central, and parietal exponents all increase nf1_pre->nf2_post,
     surviving FDR correction (p_fdr = 0.0004, 0.0005, 0.003; occipital
     n.s.). Omnibus tests significant too. A steeper 1/f slope is read
     in the literature as a shift toward relative cortical inhibition —
     plausible alongside the clinical improvement, though this change
     doesn't itself correlate with clinical change here. Scripts:
     `scripts/extract_aperiodic.py`, `scripts/lmm_aperiodic.py`,
     `scripts/plot_aperiodic.py`. Results:
     `results/lmm_aperiodic_summary.{txt,csv}`,
     `results/aperiodic_*_scatter.png`.
   - **Bottom line on EEG**: across the full battery — 59 measures total
     spanning connectivity, spectral power, microstate dynamics, and
     source-level connectivity (original 4 + extended 22 + aperiodic 4 +
     4-class microstates 12 + 5-class microstates 15 + eLORETA MPFC-PCC
     2) — exactly 3 survive FDR correction (each within its own
     pre-specified/exploratory family), and all 3 are the aperiodic
     exponent (frontal/central/parietal). Every connectivity, standard
     power, microstate, and source-level measure, including the ones
     directly analogous to the significant fMRI finding (sensor-level
     Fz-Pz coherence AND eLORETA-localized MPFC-PCC coherence), came up
     null. This isn't
     a data-completeness artifact (cohort fully complete), and the
     aperiodic result looks genuine rather than a fishing artifact: 3
     independent ROIs, consistent direction, small p-values, standing
     out against an otherwise correction-disciplined null battery. See
     the full ranked comparison in `scripts/eeg_full_battery_summary.py`,
     `results/eeg_full_battery_summary.csv`,
     `results/eeg_full_battery_ranked.png`. A whole-scalp topomap view of
     the aperiodic effect (per-channel change + paired t-map, not just
     the 4 ROI averages) is in `scripts/extract_aperiodic_topo.py`,
     `scripts/plot_aperiodic_topo.py`, `results/aperiodic_topomap.png`.
     The 4 per-ROI scatter plots (`results/aperiodic_*_scatter.png`) now
     include a small locator topomap showing exactly which channels make
     up that ROI. All aperiodic-increase visualizations (these 4
     scatters, `aperiodic_topomap.png`, and the `aperiodic_deck/`
     figures) use a sequential warm/hot colormap rather than a diverging
     one — every channel's change is positive, so hot-for-increase is
     both the more intuitive and the more accurate encoding (a diverging
     scale implies a decrease that doesn't exist in this data).
   - **Follow-up deck + rigor checks (2026-08-26), `aperiodic_deck/`**:
     a self-contained sub-project (own HANDOFF_BRIEF.md) applying two
     guardrails to the aperiodic finding: (B) a 2x2 phase x session LMM
     to separate a within-session NF-linked step from time-on-task drift
     — mixed result: the step is similarly sized in both sessions
     (interaction p=0.66, favors a repeatable mechanism) but there's also
     a significant between-session shift (p=0.011) a no-NF control would
     be needed to rule out as added drift; (C) a guarded brain-behavior
     test (composite of the 3 significant ROIs as one planned test,
     ZANBPD_pre covariate for regression-to-the-mean, leverage check
     dropping sub-rtbpd041, 95% CI reported) — the exponent-change vs
     ZAN-BPD-SR-change trend is small, n.s., and runs OPPOSITE the
     a-priori predicted sign (r=0.28, 95% CI [-0.23,0.67]), robust to the
     covariate and the leverage subject. See
     `aperiodic_deck/analyze_followup.py`,
     `aperiodic_deck/followup_analysis_summary.txt`,
     `aperiodic_deck/aperiodic_exponent_deck.pptx` (11-slide standalone
     deck, built with python-pptx since no Node.js/pptxgenjs is available
     in this environment — same palette/layout as the provided
     `build_deck.js`, real data wired into every figure except the
     explicitly-schematic ones).
   - **eLORETA source-level MPFC-PCC connectivity (2026-08-26)**: does
     the significant fMRI Fox-MPFC->PCC decrease
     (`scripts/lmm_fox_mpfc_pcc.py`, coef=-0.0582, p=0.0049) replicate
     in EEG source space? Source-localized (MNE + fsaverage template —
     no individual MRIs/digitized electrodes available, so this is the
     standard EEG-only template-MRI approach; one shared forward model,
     one inverse operator per subject from pooled resting covariance,
     eLORETA, ~10mm seed labels grown at the same MNI coordinates as the
     fMRI seed [1,48,4] and cluster [-20,-32,36]) then imaginary
     coherence, theta (4-8Hz) and alpha (8-13Hz) — the same two bands
     used throughout the sensor-level battery; delta/beta were not
     computed at the source level. **No support for the fMRI finding,
     and what little signal there is runs the wrong way**: theta n.s.
     (p=0.19); alpha nominally p=0.050 but not robust (drops to p=0.60
     dropping 2 high-leverage subjects sub-rtbpd018/026, whose alpha
     coherence spikes only at nf2_post; Wilcoxon signed-rank, no
     exclusions, p=0.33) — and both bands' point estimates are
     *positive* (connectivity trending up with neurofeedback), opposite
     the fMRI decrease. One data quirk hit and fixed along the way:
     sub-rtbpd018's nf2 session was recorded with a different
     channel/reference configuration (missing Oz/POz, EOG/EKG named
     differently) — fixed by intersecting each subject's own 4
     conditions down to a common canonical channel list before pooling.
     Folded into the full 59-measure battery above (was 57). Scripts:
     `scripts/extract_loreta_mpfc_pcc.py`, `scripts/lmm_loreta_mpfc_pcc.py`,
     `scripts/plot_loreta_mpfc_pcc.py`. Results:
     `results/lmm_loreta_mpfc_pcc_summary.{txt,csv}`,
     `results/loreta_mpfc_pcc_{theta,alpha}_scatter.png`.
   - Deferred: porting the DMNELF EEG->fMRI-PDA decoder pipeline (near-
     chance, r~0.03, in its home dataset; never run on rt-BPD) — separate
     future effort.
3. **Clinical benefit, Baseline vs Post-treatment** — done, n=17. All 4
   BPD/depression-relevant scales improved significantly: PAI-BOR
   (p=0.015), PANAS negative affect (p<0.0001), PHQ-9 (p=0.009),
   ZAN-BPD-SR (p=0.001). PANAS positive affect was unchanged (p=0.55), as
   expected. See `scripts/lmm_clinical.py`, `results/lmm_clinical_summary.txt`.
4. **Brain-behavior correlation** — done, updated 2026-08-26 to include
   the full extended EEG battery (~39 brain/EEG measures x 5 clinical
   scales ≈ 195 tests), Pearson+Spearman with BH-FDR correction across
   the whole family. **No pair survives FDR correction** (lowest
   p_fdr≈0.64) — notably, this includes the aperiodic exponent, whose
   own pre/post change is robustly significant but doesn't detectably
   track clinical change here (plausibly underpowered at n=17 for that
   specific test, not necessarily absent). See
   `scripts/brain_behavior_corr.py`, `results/brain_behavior_corr.csv`.

5. **Exploratory follow-up: MPFC-putamen connectivity** — user-led
   extraction (REX, same CONN project) found MPFC-putamen connectivity at
   `rest_loc` correlates positively with a PAIBOR/ZANBPD composite (2
   clusters survived; cluster002 confirmed as putamen, cluster001's
   identity is unconfirmed — its centroid, MNI ~[31,13,-46], is too
   inferior for putamen, possibly cerebellum). Checked whether either
   cluster's connectivity itself changes with neurofeedback, same design
   as the MPFC-PCC analysis above. **Putamen (cluster002): no effect**
   (omnibus p=0.828; nf1_pre vs nf2_post coef=-0.014, p=0.615) — its link
   to symptom severity looks like a stable trait association, not
   something neurofeedback moves. **cluster001**: marginal omnibus
   (p=0.075) driven by a within-first-session nf1_pre->nf1_post drop
   (p=0.034) that did not persist to nf1_pre->nf2_post (coef~0, p=0.995)
   — not a sustained pre/post-treatment effect. See
   `fmri/fox_mpfc_putamen/`, `scripts/lmm_fox_mpfc_putamen.py`,
   `scripts/plot_fox_mpfc_putamen.py`, `results/lmm_fox_mpfc_putamen_summary.txt`.

6. **Follow-up (2026-08-26): MPFC-left DLPFC (MNI [-38,46,-16], confirmed
   against your CONN peak)** — a cluster from a different CONN analysis
   (REX extraction correlating the rest_loc->rest_nf2_post connectivity
   *change* with a PAIBOR+ZANBPD clinical *change* composite; 4 clusters
   total). This cluster's connectivity has **no significant main effect of
   condition** (LMM omnibus p=0.46) — expected, since it was discovered
   via a brain-behavior correlation, not a main effect. That correlation
   replicates directly in Python: **ZAN-BPD-SR change alone correlates
   with this connectivity change at r=0.816, p=0.0001** (n=17) — much
   stronger than the PAIBOR+ZANBPD composite that presumably drove the
   original CONN discovery (r=0.496, p=0.043); PAI-BOR change alone is
   not significant (r=0.224, p=0.39). The scatter is well-distributed,
   not driven by a single outlier. This is the single strongest
   brain-behavior link in the whole analysis — subjects whose MPFC-
   lDLPFC connectivity decreased from loc to nf2_post showed the most
   ZAN-BPD-SR improvement. See `fmri/fox_mpfc_ldlpfc/`,
   `scripts/stats_fox_mpfc_ldlpfc.py`, `scripts/plot_fox_mpfc_ldlpfc.py`,
   `results/stats_fox_mpfc_ldlpfc_summary.txt`,
   `results/fox_mpfc_ldlpfc_vs_ZANBPD_change_scatter.png`. Median-split
   (by ZAN-BPD-SR change) response plot confirms this visually: "more
   improved" subjects' connectivity falls from loc (+0.03) to nf2_post
   (-0.02), "less improved" subjects' rises from loc (-0.13) to nf2_post
   (+0.01) — opposite-direction trajectories that converge by nf2_post,
   exactly matching the loc->nf2_post discovery contrast. See
   `scripts/plot_fox_mpfc_ldlpfc_by_response.py`,
   `results/fox_mpfc_ldlpfc_by_response_scatter.png`.

7. **Follow-up (2026-08-26): MPFC-precuneus (MNI [-18,-72,50], confirmed
   against your CONN peak)** — a cluster from yet another CONN analysis
   (REX extraction correlating the rest_nf1_pre->rest_nf2_post
   connectivity *change* directly with ZAN-BPD-SR *change* alone, no
   composite; 5 clusters total, this is cluster001). Same pattern as
   lDLPFC: **no significant main effect of condition** (LMM omnibus
   p=0.87), but the discovery correlation replicates directly in Python:
   **r=-0.551, p=0.022** (Pearson; Spearman r=-0.545, p=0.024, consistent
   non-parametrically). Scatter is reasonably distributed, not driven by
   a single outlier, though visibly noisier than the lDLPFC relationship
   (a real but more modest effect). Sign is opposite lDLPFC: here,
   *increasing* MPFC-precuneus connectivity from nf1_pre to nf2_post
   associates with *more* ZAN-BPD-SR improvement. See
   `fmri/fox_mpfc_precuneus/`, `scripts/stats_fox_mpfc_precuneus.py`,
   `scripts/plot_fox_mpfc_precuneus.py`,
   `results/stats_fox_mpfc_precuneus_summary.txt`,
   `results/fox_mpfc_precuneus_vs_ZANBPD_change_scatter.png`. Median-split
   response plot shows the same opposite-direction pattern between
   nf1_pre and nf2_post, though noisier than lDLPFC. See
   `scripts/plot_fox_mpfc_precuneus_by_response.py`,
   `results/fox_mpfc_precuneus_by_response_scatter.png`.

8. **Follow-up (2026-08-26): MPFC-ACC/mid-frontal (MNI [-32,22,60])** —
   cluster004 from the same 5-cluster REX extraction as precuneus above
   (rest_nf1_pre->rest_nf2_post connectivity change correlated with
   ZAN-BPD-SR change). Same pattern again: **no significant main effect**
   (LMM omnibus p=0.67), but the **discovery correlation is the
   strongest of the three change-correlation clusters**: r=-0.664,
   p=0.0036 (Pearson); r=-0.674, p=0.0030 (Spearman) — consistent
   non-parametrically, well-distributed scatter, not outlier-driven.
   Same direction as precuneus: increasing MPFC connectivity from
   nf1_pre to nf2_post associates with more ZAN-BPD-SR improvement. See
   `fmri/fox_mpfc_accmidfrontal/`, `scripts/stats_fox_mpfc_accmidfrontal.py`,
   `scripts/plot_fox_mpfc_accmidfrontal.py`,
   `results/stats_fox_mpfc_accmidfrontal_summary.txt`,
   `results/fox_mpfc_accmidfrontal_vs_ZANBPD_change_scatter.png`. The
   median-split response plot is the clearest of the three: "more
   improved" connectivity rises from 0.04 (nf1_pre) to 0.13 (nf2_post),
   "less improved" falls from 0.19 to 0.09 — a clean X-crossing pattern
   that explains why the pooled group mean (in the main scatter above)
   looked flat despite the strong correlation. See
   `scripts/plot_fox_mpfc_accmidfrontal_by_response.py`,
   `results/fox_mpfc_accmidfrontal_by_response_scatter.png`.

## Motion QC (2026-08-26)

Checked whether any of the 4 headline connectivity findings could be
explained by motion, using per-subject mean framewise displacement (FD)
extracted from fMRIPrep confounds (`fmriprep_24.1.1`, falling back to
`fmriprep_25.2.5_fmap` for 5 subjects/sessions processed under that
version instead).

- **Does FD itself vary by condition?** Omnibus p=0.02 (some variation
  across the full 5-condition design), but the specific nf1_pre-vs-
  nf2_post contrast (the main hypothesis test) is not significant,
  p=0.11. See `results/motion_fd_by_condition.png`.
- **Does motion confound any of the 4 clusters?** For each cluster,
  tested both raw connectivity vs raw FD, and connectivity CHANGE vs FD
  CHANGE using the exact same contrast as that cluster's own headline
  result. **None are significant** (PCC r=-0.15/-0.15; lDLPFC
  r=-0.05/-0.30; precuneus r=-0.09/0.32; ACC/mid-frontal r=0.09/0.26; all
  p>0.21 for the change-vs-change test). See
  `results/motion_confound_check.png`, `results/motion_qc_summary.txt`.
- **CONN's own denoising QC-FC** (whole-connectome, not cluster-specific):
  % of all edges significantly associated with mean motion/invalid-scans/
  proportion-valid-scans stays small and close to the 5% chance level
  both before and after denoising (3.9-6.1% before, 5.3-7.0% after) — a
  coarser signal than the per-cluster checks above, included for
  completeness. See `results/motion_denoising_qcfc.png`.

**Bottom line: none of the 4 headline fMRI findings appear to be
motion-driven.** Scripts: `scripts/extract_motion_qc.py`,
`scripts/analyze_motion_qc.py`.

## Bottom line

Three of the four original questions now have solid support: fMRI
MPFC-PCC connectivity decreases pre->post, clinical symptoms improve
pre->post, and — updated 2026-08-26 with the complete n=17 cohort and a
much wider EEG battery — the 1/f aperiodic exponent (frontal, central,
parietal) also increases pre->post, surviving correction. Standard
connectivity and spectral-power EEG measures, and brain-behavior
correlation, remain null even with the expanded battery and full data.
The deferred PDA-decoder approach and source-space EEG measures remain
untried.
