#!/usr/bin/env python3
"""
extract_eeg_features_extended.py
Extended EEG measures per subject x condition (rest_nf1_pre, rest_nf1_post,
rest_nf2_pre, rest_nf2_post), n=17 trimodal cohort. Extends
extract_eeg_features.py (Fz-Pz connectivity + frontal theta power + alpha
asymmetry) with:

  1. Regional band power: 4 canonical bands (delta 1-4Hz, theta 4-8Hz,
     alpha 8-13Hz, beta 13-30Hz) x 4 scalp ROIs (frontal, central,
     parietal, occipital), log10(uV^2/Hz), averaged across each ROI's
     channels and across the ROI's own channel-pair band-power estimates
     (Welch PSD per channel, then mean over ROI channels).
  2. Extended connectivity: imaginary part of coherency (same method as
     Fz-Pz) for 3 additional literature-motivated pairs -- F3-F4
     (interhemispheric frontal, relevant to frontal alpha asymmetry
     literature), P3-P4 (interhemispheric parietal), Fz-Oz (frontal-
     occipital long-range axis) -- in theta and alpha bands.

TP9/TP10 excluded throughout (artifact-prone in simultaneous EEG-fMRI,
same convention as the microstate pipeline).

Must be run on the cluster (needs /projects/swglab/data/rtBPD + the
eeg_preproc conda env):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_eeg_features_extended.py
"""
import csv
from pathlib import Path
import numpy as np
from scipy.signal import csd, welch

from _eeg_io import load_all_conditions, list_subjects, CONDITIONS

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
EEG_DIR.mkdir(parents=True, exist_ok=True)

BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}
NPERSEG = 1024

ROIS = {
    "frontal":   ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8", "FC1", "FC2", "FC5", "FC6"],
    "central":   ["C3", "C4", "Cz", "T7", "T8"],
    "parietal":  ["P3", "P4", "Pz", "P7", "P8", "CP1", "CP2", "CP5", "CP6"],
    "occipital": ["O1", "O2", "Oz", "POz"],
}

CONN_PAIRS = {
    "conn_F3F4": ("F3", "F4"),
    "conn_P3P4": ("P3", "P4"),
    "conn_FzOz": ("Fz", "Oz"),
}
CONN_BANDS = ["theta", "alpha"]


def imaginary_coherence(x, y, sfreq, fmin, fmax):
    f, pxy = csd(x, y, fs=sfreq, nperseg=NPERSEG)
    _, pxx = welch(x, fs=sfreq, nperseg=NPERSEG)
    _, pyy = welch(y, fs=sfreq, nperseg=NPERSEG)
    coh = pxy / np.sqrt(pxx * pyy)
    band = (f >= fmin) & (f <= fmax)
    return float(np.mean(np.abs(np.imag(coh[band]))))


def band_power(x, sfreq, fmin, fmax):
    f, pxx = welch(x, fs=sfreq, nperseg=NPERSEG)
    band = (f >= fmin) & (f <= fmax)
    return float(np.mean(pxx[band]))


def extract_one(raw):
    sfreq = raw.info["sfreq"]
    available = set(raw.ch_names)
    out = {}

    # -- regional band power --
    for roi_name, chs in ROIS.items():
        chs_present = [c for c in chs if c in available]
        if not chs_present:
            continue
        roi_data = raw.get_data(picks=chs_present) * 1e6  # uV
        for band_name, (fmin, fmax) in BANDS.items():
            powers = [band_power(roi_data[i], sfreq, fmin, fmax) for i in range(roi_data.shape[0])]
            out[f"power_{roi_name}_{band_name}"] = float(np.log10(np.mean(powers)))

    # -- extended connectivity --
    for pair_name, (ch1, ch2) in CONN_PAIRS.items():
        if ch1 not in available or ch2 not in available:
            continue
        x = raw.get_data(picks=[ch1])[0] * 1e6
        y = raw.get_data(picks=[ch2])[0] * 1e6
        for band_name in CONN_BANDS:
            fmin, fmax = BANDS[band_name]
            out[f"{pair_name}_{band_name}"] = imaginary_coherence(x, y, sfreq, fmin, fmax)

    return out


def main():
    subjects = list_subjects(HERE.parent / "subjects.txt")

    all_measure_names = (
        [f"power_{roi}_{band}" for roi in ROIS for band in BANDS]
        + [f"{pair}_{band}" for pair in CONN_PAIRS for band in CONN_BANDS]
    )
    rows = {m: [] for m in all_measure_names}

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
            feats = extract_one(raw)
            for m in rows:
                vals[m][cond] = feats.get(m, "")
            print(f"  {cond}: OK ({len(feats)} measures)")
        for m in rows:
            rows[m].append(vals[m])

    for m in all_measure_names:
        out = EEG_DIR / f"eeg_{m}_wide.csv"
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["subject"] + CONDITIONS)
            writer.writeheader()
            writer.writerows(rows[m])
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
