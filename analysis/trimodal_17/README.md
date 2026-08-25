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
- Clinical scores: `clinical/scored_wide_nf1nf2_15.csv` currently only
  covers 15 of the 17 — missing `rtbpd041` and `rtbpd045`. Their fMRI/EEG are
  fine; those two subjects' scores just haven't been compiled into the CSV
  yet. Filename keeps the historical "15" until that's fixed.

## Layout

- `clinical/` — outcome scale scores (PAI-BOR, PANAS, PHQ-9, ZAN-BPD-SR),
  moved here from the old `analysis/clinical/`.
- `fmri/` — resting-state fMRI connectivity analysis for this cohort.
- `eeg/` — EEG analysis for this cohort.
- `scripts/` — analysis scripts.
- `results/` — outputs.
