#!/usr/bin/env python3
"""
extract_group_spectrum.py
Real group-average frontal-ROI PSD for rest_nf1_pre and rest_nf2_post
(the two endpoints of the headline aperiodic contrast), for an honest
"real data" version of the deck's fig4 (previously a synthetic
illustration). Averages the Welch PSD across all 17 subjects' frontal
channels, then fits specparam once per condition on the group-average
spectrum purely for display -- the actual statistics are the existing
per-subject/per-channel LMM (lmm_aperiodic.py), not this fit.

Must run on the cluster (eeg_preproc conda env):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_group_spectrum.py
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
FRONTAL = ["Fp1", "Fp2", "F3", "F4", "Fz", "F7", "F8", "FC1", "FC2", "FC5", "FC6"]
CONDS = ["rest_nf1_pre", "rest_nf2_post"]

subjects = list_subjects(Path("/projects/swglab/data/rtBPD/analysis/trimodal_17_eeg_extract/subjects.txt"))

all_psd = {c: [] for c in CONDS}
freqs = None
for subject in subjects:
    conditions = load_all_conditions(subject)
    for cond in CONDS:
        raw = conditions.get(cond)
        if raw is None:
            continue
        chs = [c for c in FRONTAL if c in raw.ch_names]
        data = raw.get_data(picks=chs) * 1e6
        pxx_list = []
        for i in range(data.shape[0]):
            f, pxx = welch(data[i], fs=raw.info["sfreq"], nperseg=NPERSEG)
            pxx_list.append(pxx)
        freqs = f
        all_psd[cond].append(np.mean(pxx_list, axis=0))
    print(f"{subject}: done", flush=True)

out = {"freqs": freqs.tolist()}
for cond in CONDS:
    group_psd = np.mean(all_psd[cond], axis=0)
    out[f"{cond}_psd"] = group_psd.tolist()
    fm = FOOOF(verbose=False, aperiodic_mode="fixed")
    fm.fit(freqs, group_psd, FIT_RANGE)
    ap_fit = fm._ap_fit if hasattr(fm, "_ap_fit") else None
    out[f"{cond}_aperiodic_params"] = fm.get_params("aperiodic_params").tolist()
    out[f"{cond}_exponent"] = float(fm.get_params("aperiodic_params", "exponent"))
    out[f"{cond}_offset"] = float(fm.get_params("aperiodic_params", "offset"))
    print(cond, "exponent=", out[f"{cond}_exponent"], "offset=", out[f"{cond}_offset"])

out_path = HERE / "group_spectrum_frontal.json"
with open(out_path, "w") as f:
    json.dump(out, f)
print(f"Saved: {out_path}")
