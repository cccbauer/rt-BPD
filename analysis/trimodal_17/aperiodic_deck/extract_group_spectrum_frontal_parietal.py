#!/usr/bin/env python3
"""
extract_group_spectrum_frontal_parietal.py
Real group-average PSD for all 4 rest conditions, for the frontal and
parietal ROIs (central already done separately) -- the three ROIs
whose 1/f aperiodic exponent contrast survives FDR correction
(lmm_aperiodic.py: frontal p_fdr=.00036, central p_fdr=.00046,
parietal p_fdr=.0033; occipital n.s. p_fdr=.083, skipped).

Must run on the cluster (eeg_preproc conda env):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_group_spectrum_frontal_parietal.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.signal import welch
from fooof import FOOOF
import sys

sys.path.insert(0, "/projects/swglab/data/rtBPD/analysis/trimodal_17_eeg_extract/scripts")
from _eeg_io import load_all_conditions, list_subjects

HERE = Path(__file__).resolve().parent
NPERSEG = 1024
FIT_RANGE = (2.0, 40.0)
ROIS = {
    "frontal":  ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8", "FC1", "FC2", "FC5", "FC6"],
    "parietal": ["P3", "P4", "Pz", "P7", "P8", "CP1", "CP2", "CP5", "CP6"],
}
CONDS = ["rest_nf1_pre", "rest_nf1_post", "rest_nf2_pre", "rest_nf2_post"]

subjects = list_subjects(Path("/projects/swglab/data/rtBPD/analysis/trimodal_17_eeg_extract/subjects.txt"))

# cache each subject's raw conditions once, reuse across both ROIs
all_psd = {roi: {c: [] for c in CONDS} for roi in ROIS}
freqs = None
for subject in subjects:
    conditions = load_all_conditions(subject)
    for cond in CONDS:
        raw = conditions.get(cond)
        if raw is None:
            continue
        for roi, chlist in ROIS.items():
            chs = [c for c in chlist if c in raw.ch_names]
            data = raw.get_data(picks=chs) * 1e6
            pxx_list = []
            for i in range(data.shape[0]):
                f, pxx = welch(data[i], fs=raw.info["sfreq"], nperseg=NPERSEG)
                pxx_list.append(pxx)
            freqs = f
            all_psd[roi][cond].append(np.mean(pxx_list, axis=0))
    print(f"{subject}: done", flush=True)

for roi in ROIS:
    out = {"freqs": freqs.tolist()}
    for cond in CONDS:
        group_psd = np.mean(all_psd[roi][cond], axis=0)
        out[f"{cond}_psd"] = group_psd.tolist()
        fm = FOOOF(verbose=False, aperiodic_mode="fixed")
        fm.fit(freqs, group_psd, FIT_RANGE)
        out[f"{cond}_aperiodic_params"] = fm.get_params("aperiodic_params").tolist()
        out[f"{cond}_exponent"] = float(fm.get_params("aperiodic_params", "exponent"))
        out[f"{cond}_offset"] = float(fm.get_params("aperiodic_params", "offset"))
        print(roi, cond, "exponent=", out[f"{cond}_exponent"], "offset=", out[f"{cond}_offset"])
    out_path = HERE / f"group_spectrum_{roi}_4cond.json"
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"Saved: {out_path}")
