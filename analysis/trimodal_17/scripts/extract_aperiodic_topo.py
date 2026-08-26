#!/usr/bin/env python3
"""
extract_aperiodic_topo.py
Per-CHANNEL (not ROI-averaged) 1/f aperiodic exponent, all 31 scalp
channels, per subject x condition -- for topomap visualization of the
frontal/central/parietal 1/f exponent increase found by
extract_aperiodic.py (which averaged within 4 ROIs and discarded the
per-channel values). Same FOOOF fit as extract_aperiodic.py, just not
ROI-averaged.

Must run on the cluster (needs the eeg_preproc conda env, fooof 1.1.1):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_aperiodic_topo.py
"""
import csv
from pathlib import Path
import numpy as np
from scipy.signal import welch
from fooof import FOOOF

from _eeg_io import load_all_conditions, list_subjects, CONDITIONS

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
EEG_DIR.mkdir(parents=True, exist_ok=True)

NPERSEG = 1024
FIT_RANGE = (2.0, 40.0)
EXCLUDE = {"ECG"}


def channel_aperiodic_exponent(raw, ch):
    sfreq = raw.info["sfreq"]
    if ch not in raw.ch_names:
        return None
    data = raw.get_data(picks=[ch])[0] * 1e6
    f, pxx = welch(data, fs=sfreq, nperseg=NPERSEG)
    fm = FOOOF(verbose=False, aperiodic_mode="fixed")
    try:
        fm.fit(f, pxx, FIT_RANGE)
        return float(fm.get_params("aperiodic_params", "exponent"))
    except Exception:
        return None


def main():
    subjects = list_subjects(HERE.parent / "subjects.txt")
    rows = []

    all_channels = None
    for subject in subjects:
        print(f"=== {subject} ===")
        conditions = load_all_conditions(subject)
        if all_channels is None:
            for raw in conditions.values():
                if raw is not None:
                    all_channels = [c for c in raw.ch_names if c not in EXCLUDE]
                    break
        for cond in CONDITIONS:
            raw = conditions.get(cond)
            if raw is None:
                print(f"  MISSING: {cond}")
                continue
            for ch in all_channels:
                exp = channel_aperiodic_exponent(raw, ch)
                rows.append({"subject": subject.replace("sub-", ""),
                             "condition": cond, "channel": ch,
                             "exponent": exp if exp is not None else ""})
            print(f"  {cond}: OK")

    out = EEG_DIR / "eeg_aperiodic_topo_long.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "condition", "channel", "exponent"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
