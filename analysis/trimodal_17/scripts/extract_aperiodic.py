#!/usr/bin/env python3
"""
extract_aperiodic.py
1/f aperiodic exponent per scalp ROI (frontal, central, parietal,
occipital), via FOOOF/specparam (Donoghue et al. 2020). Increasingly
cited as an index of cortical excitation/inhibition balance in
psychiatric EEG literature -- a complementary measure to the band-power
and connectivity battery already extracted, not overlapping with either.

Fits the aperiodic ("1/f") component of the Welch PSD (2-40Hz, excluding
the line-noise-adjacent very low frequencies) per ROI-averaged channel,
per subject x condition. 4 ROIs x 1 measure (exponent) = 4 measures.

Must run on the cluster (needs the eeg_preproc conda env, which has
fooof 1.1.1):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_aperiodic.py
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

ROIS = {
    "frontal":   ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8", "FC1", "FC2", "FC5", "FC6"],
    "central":   ["C3", "C4", "Cz", "T7", "T8"],
    "parietal":  ["P3", "P4", "Pz", "P7", "P8", "CP1", "CP2", "CP5", "CP6"],
    "occipital": ["O1", "O2", "Oz", "POz"],
}


def roi_aperiodic_exponent(raw, chs):
    sfreq = raw.info["sfreq"]
    available = set(raw.ch_names)
    chs_present = [c for c in chs if c in available]
    if not chs_present:
        return None
    data = raw.get_data(picks=chs_present) * 1e6
    exponents = []
    for i in range(data.shape[0]):
        f, pxx = welch(data[i], fs=sfreq, nperseg=NPERSEG)
        fm = FOOOF(verbose=False, aperiodic_mode="fixed")
        try:
            fm.fit(f, pxx, FIT_RANGE)
            exponents.append(fm.get_params("aperiodic_params", "exponent"))
        except Exception:
            continue
    if not exponents:
        return None
    return float(np.mean(exponents))


def main():
    subjects = list_subjects(HERE.parent / "subjects.txt")
    rows = {f"aperiodic_{roi}": [] for roi in ROIS}

    for subject in subjects:
        print(f"=== {subject} ===")
        conditions = load_all_conditions(subject)
        vals = {m: {"subject": subject.replace("sub-", "")} for m in rows}
        for cond in CONDITIONS:
            raw = conditions.get(cond)
            if raw is None:
                print(f"  MISSING: {cond}")
                for m in rows:
                    vals[m][cond] = ""
                continue
            for roi, chs in ROIS.items():
                exp = roi_aperiodic_exponent(raw, chs)
                vals[f"aperiodic_{roi}"][cond] = exp if exp is not None else ""
            print(f"  {cond}: OK")
        for m in rows:
            rows[m].append(vals[m])

    for m, r in rows.items():
        out = EEG_DIR / f"eeg_{m}_wide.csv"
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["subject"] + CONDITIONS)
            writer.writeheader()
            writer.writerows(r)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
