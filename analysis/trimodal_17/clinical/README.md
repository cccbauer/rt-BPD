# Clinical outcome measures

De-identified clinical scale scores (n=17, full trimodal cohort) at baseline /
post-treatment / month1 / month3 / month6, keyed by `bids_id` (sub-rtbpd0XX)
and `record_id` (REDCap pseudonym, e.g. mbNF02) — no names, DOB, or other
direct identifiers.

Pulled from the cluster
(`/projects/swglab/data/rtBPD/analysis/rest/15_rtbpd_clinical_loc_nf1_nf2/clinical/`)
2026-08-25. The adjacent `data/` folder at that cluster path (~35GB of CONN
toolbox condition files) is unrelated to clinical scoring and was not copied.
`sub-rtbpd041`/`sub-rtbpd045` (mbNF41/mbNF45) were added on top of that pull
from `analysis/clinical_scored_wide.csv` and `analysis/clinical_avail.csv`
in the repo root, which already had their Baseline/Post-treatment scores —
their fMRI/EEG were already complete, they just hadn't been compiled into
this folder yet. Filenames renamed from the historical "15" to "17" now that
all 17 subjects are covered.

- `scored_wide_nf1nf2_17.csv` — all scales combined, wide format.
- `17_PAI-BOR.csv` — Personality Assessment Inventory, Borderline Features scale.
- `17_PANAS_trait_negative_affect.csv` / `17_PANAS_trait_positive_affect.csv` —
  Positive and Negative Affect Schedule, trait version.
- `17_PHQ-9.csv` — Patient Health Questionnaire-9 (depression).
- `17_ZAN-BPD-SR.csv` — Zanarini Rating Scale for BPD, self-report.
