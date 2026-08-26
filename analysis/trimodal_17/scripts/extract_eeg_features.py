#!/usr/bin/env python3
"""
extract_eeg_features.py
Extracts 3 EEG measures per subject x condition (rest_nf1_pre, rest_nf1_post,
rest_nf2_pre, rest_nf2_post), n=17 trimodal cohort:

  1. Frontal-parietal connectivity (Fz-Pz), theta (4-8Hz) and alpha (8-13Hz)
     bands, via imaginary part of coherency (Nolte et al. 2004) -- robust to
     zero-lag volume-conduction/common-reference artifacts that would inflate
     a plain envelope correlation between two nearby midline electrodes.
  2. Frontal midline theta power (Fz), log10(uV^2/Hz), Welch PSD.
  3. Frontal alpha asymmetry, ln(alpha_F4) - ln(alpha_F3), Welch PSD.

Must be run on the cluster (needs /projects/swglab/data/rtBPD + the
eeg_preproc conda env):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_eeg_features.py
"""
import csv
from pathlib import Path
import numpy as np
from scipy.signal import csd, welch

from _eeg_io import load_all_conditions, list_subjects, CONDITIONS

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
EEG_DIR.mkdir(parents=True, exist_ok=True)

BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0)}
NPERSEG = 1024  # ~2s windows @ 500Hz -> ~0.5Hz freq resolution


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
    fz = raw.get_data(picks=["Fz"])[0] * 1e6  # V -> uV
    pz = raw.get_data(picks=["Pz"])[0] * 1e6
    f3 = raw.get_data(picks=["F3"])[0] * 1e6
    f4 = raw.get_data(picks=["F4"])[0] * 1e6

    theta_conn = imaginary_coherence(fz, pz, sfreq, *BANDS["theta"])
    alpha_conn = imaginary_coherence(fz, pz, sfreq, *BANDS["alpha"])

    theta_power_fz = band_power(fz, sfreq, *BANDS["theta"])
    log_theta_power = float(np.log10(theta_power_fz))

    alpha_power_f3 = band_power(f3, sfreq, *BANDS["alpha"])
    alpha_power_f4 = band_power(f4, sfreq, *BANDS["alpha"])
    alpha_asymmetry = float(np.log(alpha_power_f4) - np.log(alpha_power_f3))

    return {
        "conn_theta": theta_conn,
        "conn_alpha": alpha_conn,
        "theta_power": log_theta_power,
        "alpha_asymmetry": alpha_asymmetry,
    }


def main():
    subjects = list_subjects(HERE.parent / "subjects.txt")

    rows = {m: [] for m in ["conn_theta", "conn_alpha", "theta_power", "alpha_asymmetry"]}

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
                vals[m][cond] = feats[m]
            print(f"  {cond}: {feats}")
        for m in rows:
            rows[m].append(vals[m])

    out_names = {
        "conn_theta": "eeg_connectivity_theta_wide.csv",
        "conn_alpha": "eeg_connectivity_alpha_wide.csv",
        "theta_power": "eeg_theta_power_wide.csv",
        "alpha_asymmetry": "eeg_alpha_asymmetry_wide.csv",
    }
    for m, fname in out_names.items():
        out = EEG_DIR / fname
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["subject"] + CONDITIONS)
            writer.writeheader()
            writer.writerows(rows[m])
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
