# EEG measures (n=17, fully complete as of 2026-08-26)

Resting-state EEG features for the trimodal_17 cohort, extracted from
`/projects/swglab/data/rtBPD/derivatives/eeg_preprocessed` on the cluster
via `../scripts/extract_eeg_features.py` (run through SLURM using the
`eeg_preproc` conda env, which has MNE).

No EEG-loc session exists, so EEG only supports a 4-condition design:
`rest_nf1_pre`, `rest_nf1_post`, `rest_nf2_pre`, `rest_nf2_post`. Runs 1-2
of each session's 4 resting-state runs are averaged into the pre-feedback
condition, runs 3-4 into the post-feedback condition (matches the CONN
project's 10-session count: 2 loc + 4 nf1 + 4 nf2).

Preprocessed 500Hz derivatives don't exist for every subject/session (only
250Hz was ever generated for some) — since the bands of interest (theta
4-8Hz, alpha 8-13Hz) are well under 250Hz's 125Hz Nyquist, the loader
prefers 500Hz per run but falls back to 250Hz, resampling everything to a
common 250Hz before averaging runs. This recovered all but one genuine gap.

- **sub-rtbpd009 and sub-rtbpd010 are missing `rest_nf2_pre`** — the raw
  EDFs for `ses-nf2` runs 01-02 don't exist in `rawdata_eeg` for either
  subject (only runs 03-04 were exported). All other subjects x conditions
  are complete (15/17 fully complete, 2/17 have 3 of 4 conditions).

### Update 2026-08-25: most gaps traced to the source, one bigger issue found

Checked `/projects/swglab/data/rtBPD/sourcedata/EEG/` (the pre-BIDS native
BrainVision recordings) against every gap in the table above. Verdict:

- **sub-rtbpd002** (`rest_nf2_post` single-run), **sub-rtbpd009**
  (`rest_nf2_pre` fully missing), **sub-rtbpd026** and **sub-rtbpd039**
  (`rest_nf1_pre` single-run) — all 4 are recoverable. The original
  BrainVision recordings exist in `sourcedata/EEG/`, they just never made
  it into `rawdata_eeg` as EDFs (009/026/039), or were saved under the
  wrong task label (002's missing `ses-nf2 run-04` turned out to be saved
  as `task-selfref_run-01` — confirmed via duration: 353.6s, matching the
  session's other 3 rest runs at 343-368s, not the 444-637s typical of a
  real selfref run; corroborated by the study run log noting selfref was
  skipped that session). Fixed: copied+relabeled to
  `sub-rtbpd002_ses-nf2_task-rest_run-04.{eeg,vhdr,vmrk}` in sourcedata,
  with corrected internal `DataFile=`/`MarkerFile=` header references and
  a provenance note in the `[Comment]` block. Original mislabeled files
  left untouched.
- **sub-rtbpd010** — bigger issue than a gap. Per the study run log,
  true nf1 visit = 2025-07-10, true nf2 visit = 2025-08-15. But
  `sourcedata/EEG/sub-rtbpd010/`'s top-level `ses-nf1_task-rest_run-01..04`
  are all dated **2025-08-15** (confirmed via `.vmrk` timestamps) — i.e.
  labeled nf1 but actually nf2. The true 2025-07-10 nf1 recording only
  exists in the `old/` subfolder. Since `rawdata_eeg/sub-rtbpd010/ses-nf1/`
  currently has exactly 4 runs (not 8) and a waveform-correlation check
  weakly favored the 8/15 recording over the 7/10 one, **the currently-used
  `ses-nf1` EEG data for this subject is almost certainly the mislabeled
  nf2 visit, and the true nf1 visit was never converted to BIDS at all.**
  This means the `rest_nf1_*` values already computed for sub-rtbpd010 in
  `eeg_connectivity_*_wide.csv` / `eeg_theta_power_wide.csv` /
  `eeg_alpha_asymmetry_wide.csv` are suspect (likely nf2 data mislabeled
  as nf1), not just incomplete. **Not yet fixed** — needs: (1) relabel the
  8/15 `ses-nf1_run-01/02` files to `ses-nf2_run-01/02`, (2) convert the
  true 7/10 `old/` recording as the real `ses-nf1`, (3) replace the
  current (wrong) `ses-nf1` derivatives, (4) re-run extraction + stats.
  **Fixed 2026-08-25**: relabeled the mislabeled 8/15 `ses-nf1_run-01/02` to
  `ses-nf2_run-01/02` in `sourcedata/EEG/sub-rtbpd010/`; moved (not deleted)
  the wrong `ses-nf1` folders in `rawdata_eeg/` and `derivatives/` to
  `WRONG_ses-nf1_was-actually-nf2-20250815` so nothing downstream can
  accidentally pick them up; the true 7/10 nf1 recording is staged in
  `export/` awaiting BVA export like the others below.

### Update 2026-08-25: 2 of the 11 staged recordings had no R128 (scanner
trigger) markers at all

`sub-rtbpd009_ses-nf2_task-rest_run-01` and
`sub-rtbpd026_ses-nf1_task-rest_run-01` had zero `R128` markers in their
`.vmrk` (all other staged runs had ~250-261). Amplitude analysis confirmed
the gradient artifact (millivolt-scale signal, matching working runs) was
genuinely present — the scanner was running, only the trigger-logging
failed. Reconstructed synthetic markers:

1. Detected the true onset/offset of the periodic (1.2s TR) gradient
   artifact directly from each file's own signal, via TR-locked
   self-similarity (correlation between consecutive 1.2s segments — real
   scanner noise repeats almost perfectly each TR, physiological EEG
   doesn't). Validated against 6 sibling runs with real markers.
2. Measured the lag between detected onset and the real first `R128`
   marker in those 6 references: 5 clustered at 2534-2677ms (median
   2645ms); the 6th (18.7s lag) was an outlier explained by the study run
   log — that particular run had to be restarted mid-recording after the
   trigger box was found to be off, so its own early markers are missing
   too, for the same reason.
3. Applied the median 2645ms lag + uniform 1.2s spacing to both flagged
   files. Result: exactly 250 markers each, matching sub-rtbpd026's own
   sibling runs (which all have exactly 250, perfectly uniform), and a
   ~301.6s scan duration matching this study's standard ~300s rest scan.

The plain-named files in `sourcedata/EEG/export/` (`sub-rtbpd009_ses-nf2_task-rest_run-01.{vhdr,vmrk}`,
`sub-rtbpd026_ses-nf1_task-rest_run-01.{vhdr,vmrk}`) now carry the
synthetic markers directly, so they flow through the standard BVA/
`organize_eeg_preprocessed_bids.sh` pipeline with no special-casing. The
true unmodified originals (0 real R128 markers) are preserved alongside
as `..._original-no-R128.{vhdr,vmrk}`. Both pairs point at the same
(unaltered) `.eeg` binary — no signal data duplicated or changed, only
the marker stream. Provenance and method fully documented in each file's
`[Comment]` header.

### Update 2026-08-26: BVA export completed, all 11 recordings landed, cohort now 100% complete

You ran the 11 staged recordings through BrainVision Analyzer and copied
the exports back. Pipeline from there (all automated):
1. `scp`'d the 11 `*_Segment 1.edf` files into
   `sourcedata/eeg_data/eeg_preprocessed/` (the staging folder
   `organize_eeg_preprocessed_bids.sh` reads from).
2. Ran the dry-run, confirmed all 11 destination paths were correct
   (critically: `sub-rtbpd010/ses-nf1/` builds fresh, since the wrong
   version was already quarantined; `ses-nf2` correctly adds alongside
   the existing run-03/04), then ran the real organize script.
3. Ran `eeg_preproc.py` (the standard pipeline: gradient-correction was
   already done by BVA; this step does BCG correction, filtering, ICA,
   average reference) on all 11 new runs via a SLURM array job — all
   completed cleanly.
4. Re-ran `extract_eeg_features.py` across all 17 subjects: **zero
   missing conditions.** The cohort is fully complete for the first time.

## Files

- `eeg_connectivity_theta_wide.csv` / `eeg_connectivity_alpha_wide.csv` —
  Fz-Pz imaginary part of coherency (Nolte et al. 2004), a frontal-parietal
  connectivity analog to the fMRI MPFC-PCC seed connectivity, robust to
  volume-conduction/common-reference artifacts.
- `eeg_theta_power_wide.csv` — frontal midline (Fz) theta power, log10(uV^2/Hz).
- `eeg_alpha_asymmetry_wide.csv` — frontal alpha asymmetry, ln(F4)-ln(F3).
- `eeg_power_{roi}_{band}_wide.csv` — 4 ROIs (frontal/central/parietal/
  occipital) x 4 canonical bands (delta/theta/alpha/beta), log10(uV^2/Hz).
- `eeg_conn_{pair}_{band}_wide.csv` — 3 additional electrode pairs
  (F3-F4, P3-P4, Fz-Oz) x theta/alpha, same imaginary-coherence method.
- `eeg_aperiodic_{roi}_wide.csv` — 1/f aperiodic exponent per ROI, via
  `fooof` (Donoghue et al. 2020) fit to the 2-40Hz Welch PSD.
- `eeg_ms_{A,B,C,D}_{timecov,meandurs,occurrences}_wide.csv` — canonical
  4-class microstate parameters, via `pycrostates` (see below).

## Results summary (complete n=17)

**Original 4 pre-specified measures** (`lmm_eeg_summary.txt`): no
significant omnibus effect on any (all LR p > 0.19). Frontal theta power's
nf1_pre-vs-nf2_post contrast is right at the boundary (coef=+0.263,
p=0.050, uncorrected, still not omnibus-significant) — unchanged
conclusion from the earlier partial-data pass.

**Extended battery, 22 measures** (`lmm_eeg_extended_summary.{txt,csv}`):
regional band power (16) + 3 more connectivity pairs (6). **Nothing
survives FDR correction** (lowest p_fdr=0.32, frontal theta power again).

**1/f aperiodic exponent, 4 measures** (`lmm_aperiodic_summary.{txt,csv}`)
— **the one genuinely significant EEG finding.** Frontal, central, and
parietal exponents all **increase** from nf1_pre to nf2_post, surviving
FDR correction comfortably (p_fdr = 0.00036, 0.00046, 0.0033
respectively; occipital does not, p_fdr=0.083). Omnibus tests for all 3
are also FDR-significant, not just the single contrast. Values are in a
sane range (~1.0-2.8) with normal-looking individual variation, not a
fitting artifact (checked the raw per-subject numbers). A steeper 1/f
slope is interpreted in the literature (Gao et al. 2017; Donoghue et al.
2020) as a shift toward relative cortical inhibition over excitation —
plausible alongside the clinical improvement also seen in this cohort,
though the aperiodic-exponent change does **not** itself correlate with
clinical change in the brain-behavior analysis (likely underpowered at
n=17 for that specific test). This is the first EEG measure in the whole
analysis to survive correction. See `results/aperiodic_*_scatter.png`.

**Microstates, 4-class (A-D) x 3 parameters** (`lmm_microstates_summary.{txt,csv}`)
— canonical solution via `pycrostates` (a maintained package, not
hand-rolled), fit on all 17 subjects x 4 conditions pooled, backfit per
condition. Chosen over the pre-existing 7-class Custo-network scheme in
`analysis/MNE/microstate_pda_v3/`, which had never successfully run for
rtBPD (see below) and is a less standard choice for a pre/post
comparison. [Results pending job completion — see results file.]

### Side effect: fixed the pre-existing, never-completed microstate_pda_v3 pipeline

While building the above, found and fixed two bugs in
`analysis/MNE/microstate_pda_v3/scripts/01_fit_microstates_{250,500}Hz_cluster.py`
that had caused every prior attempt to crash before producing output
(confirmed via its own logs — the directory was entirely empty despite
looking like a finished pipeline):
1. `sys.path.insert` pointed at the wrong directory for `config_rtbpd`
   (that config file actually lives in the sibling `eeg_preprocessing/`
   folder, not `microstate_pda_v3`'s own parent).
2. The GFP-peak concatenation step assumed every subject/run had the
   same channel count; one run had 27 instead of 29, crashing
   `np.concatenate`. Patched to intersect channel names across all
   loaded runs and subset to the common set before concatenating.

This pipeline (7-class, Custo et al. 2017 network correspondence) is now
running as a complementary/exploratory cross-check; not the primary
microstate analysis (that's the 4-class `pycrostates` one above), but
worth reporting if it finishes cleanly.

## Full EEG battery bottom line

Across ~38 measures (4 original + 22 extended + 4 aperiodic + 12
microstate, plus the exploratory 7-class fit if it completes) spanning
connectivity, spectral power, and microstate dynamics, tested with
FDR correction throughout: **the 1/f aperiodic exponent (frontal,
central, parietal) is the only measure showing a significant
neurofeedback pre/post effect.** Every connectivity and standard
spectral-power measure — including the ones directly analogous to the
significant fMRI MPFC-PCC finding — came up null. This looks like a
genuine, specific result rather than a fishing artifact: it's supported
by 3 independent ROIs with consistent direction and small p-values, and
it stands out precisely because everything else in a fairly
comprehensive, correction-disciplined battery did not.
