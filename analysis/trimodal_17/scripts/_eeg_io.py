"""
_eeg_io.py
Shared loading helper for the trimodal_17 EEG analyses. Loads preprocessed
resting-state EEG for one subject/session, averaging runs 1-2 into the
pre-feedback rest condition and runs 3-4 into the post-feedback rest
condition (confirmed against the CONN project's session count: 10 =
2 loc + 4 nf1 + 4 nf2).

Must be run where /projects/swglab/data/rtBPD is reachable (the cluster),
using the eeg_preproc conda env (has mne):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python
"""
import os
from pathlib import Path
import mne

mne.set_log_level("ERROR")

EEG_ROOT = Path(os.environ.get(
    "RTBPD_EEG_ROOT", "/projects/swglab/data/rtBPD/derivatives/eeg_preprocessed"
))
# Preprocessing wasn't uniformly re-run at 500Hz for every subject/session --
# several subject-sessions only ever got a 250Hz derivative. Our bands of
# interest (theta 4-8Hz, alpha 8-13Hz) are well below the 125Hz Nyquist of
# 250Hz data, so prefer 500Hz per-run but fall back to 250Hz rather than
# dropping the run, then resample everything to COMMON_SFREQ so runs within
# a condition can be concatenated safely.
PREFERRED_SFREQS = [500, 250]
COMMON_SFREQ = 250
RUN_GROUPS = {"pre": ["run-01", "run-02"], "post": ["run-03", "run-04"]}
SESSIONS = ["ses-nf1", "ses-nf2"]
CONDITIONS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]


def _find_run_file(subject, session, run):
    base = EEG_ROOT / subject / session / "eeg"
    for sfreq in PREFERRED_SFREQS:
        f = base / f"{subject}_{session}_task-rest_{run}_desc-preproc{sfreq}Hz_eeg.fif"
        if f.exists():
            return f
    return None


def load_phase_raw(subject, session, phase):
    """Load + concatenate the 1-2 runs for one (session, phase), or None if missing."""
    raws = []
    for run in RUN_GROUPS[phase]:
        f = _find_run_file(subject, session, run)
        if f is not None:
            raw = mne.io.read_raw_fif(f, preload=True, verbose=False)
            if raw.info["sfreq"] != COMMON_SFREQ:
                raw.resample(COMMON_SFREQ, verbose=False)
            raws.append(raw)
    if not raws:
        return None
    return mne.concatenate_raws(raws, verbose=False) if len(raws) > 1 else raws[0]


def load_all_conditions(subject):
    """Return {condition_name: raw_or_None} for all 4 rest_nf{1,2}_{pre,post} conditions."""
    out = {}
    for session in SESSIONS:
        nf = "nf1" if session == "ses-nf1" else "nf2"
        for phase in ["pre", "post"]:
            out[f"rest_{nf}_{phase}"] = load_phase_raw(subject, session, phase)
    return out


def list_subjects(subjects_txt):
    with open(subjects_txt) as f:
        return [f"sub-{line.strip()}" if not line.strip().startswith("sub-") else line.strip()
                for line in f if line.strip()]
