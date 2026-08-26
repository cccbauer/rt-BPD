#!/usr/bin/env python3
"""
extract_motion_qc.py
Per-subject, per-condition mean framewise displacement (FD) from
fMRIPrep confounds (fmriprep_24.1.1), n=17 trimodal cohort. Same
run-averaging convention as the rest of this analysis: rest_loc = mean
of ses-loc runs 01-02; rest_nf{1,2}_pre = mean of ses-nf{1,2} runs 01-02;
rest_nf{1,2}_post = mean of ses-nf{1,2} runs 03-04.

Must run on the cluster (needs pandas; any env with it works, using
eeg_preproc for consistency):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_motion_qc.py
"""
import csv
from pathlib import Path
import pandas as pd
import numpy as np

FMRIPREP_ROOTS = [
    Path("/projects/swglab/data/rtBPD/derivatives/fmriprep_24.1.1"),
    Path("/projects/swglab/data/rtBPD/derivatives/fmriprep_25.2.5_fmap"),
    Path("/projects/swglab/data/rtBPD/derivatives/fmriprep_25.2.5"),
]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "fmri" / "motion_qc"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(HERE.parent / "subjects.txt") as f:
    SUBJECTS = [f"sub-{l.strip()}" if not l.strip().startswith("sub-") else l.strip()
                for l in f if l.strip()]

# (condition_name, session, [runs])
CONDITION_SPECS = [
    ("rest_loc", "ses-loc", ["run-01", "run-02"]),
    ("rest_nf1_pre", "ses-nf1", ["run-01", "run-02"]),
    ("rest_nf1_post", "ses-nf1", ["run-03", "run-04"]),
    ("rest_nf2_pre", "ses-nf2", ["run-01", "run-02"]),
    ("rest_nf2_post", "ses-nf2", ["run-03", "run-04"]),
]
CONDS = [c[0] for c in CONDITION_SPECS]


def find_confounds_file(subject, session, run):
    for root in FMRIPREP_ROOTS:
        f = (root / subject / session / "func" /
             f"{subject}_{session}_task-rest_{run}_desc-confounds_timeseries.tsv")
        if f.exists():
            return f
    return None


def mean_fd_for_runs(subject, session, runs):
    fds = []
    for run in runs:
        f = find_confounds_file(subject, session, run)
        if f is None:
            continue
        df = pd.read_csv(f, sep="\t")
        if "framewise_displacement" not in df.columns:
            continue
        fd = df["framewise_displacement"].dropna()
        if len(fd):
            fds.append(fd.mean())
    if not fds:
        return None
    return float(np.mean(fds))


rows = []
for subject in SUBJECTS:
    sid = subject.replace("sub-", "")
    row = {"subject": sid}
    for cond, session, runs in CONDITION_SPECS:
        val = mean_fd_for_runs(subject, session, runs)
        row[cond] = val if val is not None else ""
        print(f"  {subject} {cond}: {val}")
    rows.append(row)

out = OUT_DIR / "mean_fd_wide.csv"
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["subject"] + CONDS)
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved: {out}")
