# Clinical outcome measures

De-identified clinical scale scores (n=15) at baseline / post-treatment /
month1 / month3 / month6, keyed by `bids_id` (sub-rtbpd0XX) and `record_id`
(REDCap pseudonym, e.g. mbNF02) — no names, DOB, or other direct identifiers.

Pulled from the cluster
(`/projects/swglab/data/rtBPD/analysis/rest/15_rtbpd_clinical_loc_nf1_nf2/clinical/`)
2026-08-25. The adjacent `data/` folder at that cluster path (~35GB of CONN
toolbox condition files) is unrelated to clinical scoring and was not copied.

- `scored_wide_nf1nf2_15.csv` — all scales combined, wide format.
- `15_PAI-BOR.csv` — Personality Assessment Inventory, Borderline Features scale.
- `15_PANAS_trait_negative_affect.csv` / `15_PANAS_trait_positive_affect.csv` —
  Positive and Negative Affect Schedule, trait version.
- `15_PHQ-9.csv` — Patient Health Questionnaire-9 (depression).
- `15_ZAN-BPD-SR.csv` — Zanarini Rating Scale for BPD, self-report.
