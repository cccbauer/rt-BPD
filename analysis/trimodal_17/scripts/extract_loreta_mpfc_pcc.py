#!/usr/bin/env python3
"""
extract_loreta_mpfc_pcc.py
EEG-source (eLORETA) replication of the fMRI Fox-MPFC -> PCC seed
connectivity finding, at the sensor-density this dataset actually has
(31-channel template head model, not individual MRI/digitized
electrodes -- standard limitation, addressed by using MNE's fsaverage
template pipeline exactly as documented for EEG-only, no-individual-MRI
source analysis).

Pipeline per subject:
  1. Force each raw onto the `standard_1020` template montage (the
     preprocessing pipeline's embedded montage uses a different head
     radius/scaling than `standard_1020`, which is what fsaverage's
     `trans='fsaverage'` assumes -- using the embedded montage directly
     would silently misalign electrodes to the template head).
  2. One EEG forward model for the whole cohort (identical channel
     geometry across subjects, template MRI) -- computed once, reused.
  3. One inverse operator per subject, from a pooled data covariance
     across that subject's 4 rest conditions (so the same operator is
     applied uniformly across conditions -- no covariance-driven
     condition differences).
  4. Two small ~10mm-radius source labels seeded at the MNI coordinates
     already used for the fMRI seed (MPFC, from the study's own
     DMNax_brainmaskero2_mpfc_mask.nii.gz centroid, MNI [1,48,4]) and
     the significant fMRI PCC cluster (MNI [-20,-32,36]).
  5. eLORETA source estimate per condition, restricted to each label
     (label restriction keeps this fast), mean-flip label time course.
  6. Imaginary part of coherency (theta 4-8Hz, alpha 8-13Hz) between the
     two label time courses -- identical method/params to
     extract_eeg_features_extended.py, for direct comparability with
     the sensor-level connectivity battery.

Must run on the cluster (eeg_preproc conda env; needs mne's fsaverage
template already fetched via mne.datasets.fetch_fsaverage()):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_loreta_mpfc_pcc.py
"""
import csv
from pathlib import Path
import numpy as np
from scipy.signal import csd, welch
import mne
from mne.minimum_norm import make_inverse_operator, apply_inverse_raw

from _eeg_io import load_all_conditions, list_subjects, CONDITIONS

mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
EEG_DIR.mkdir(parents=True, exist_ok=True)

NPERSEG = 1024
BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0)}
LAMBDA2 = 1.0 / 9.0  # SNR = 3, standard default
LABEL_EXTENT_MM = 10.0

MPFC_MNI = (1.0, 48.0, 4.0)
PCC_MNI = (-20.0, -32.0, 36.0)

fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
SUBJECTS_DIR = fs_dir.parent
SUBJECT = "fsaverage"
TRANS = "fsaverage"
SRC_PATH = fs_dir / "bem" / "fsaverage-ico-5-src.fif"
BEM_PATH = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"

STD_MONTAGE = mne.channels.make_standard_montage("standard_1020")


def imaginary_coherence(x, y, sfreq, fmin, fmax):
    f, pxy = csd(x, y, fs=sfreq, nperseg=NPERSEG)
    _, pxx = welch(x, fs=sfreq, nperseg=NPERSEG)
    _, pyy = welch(y, fs=sfreq, nperseg=NPERSEG)
    coh = pxy / np.sqrt(pxx * pyy)
    band = (f >= fmin) & (f <= fmax)
    return float(np.mean(np.abs(np.imag(coh[band]))))


def nearest_vertex_label(mni_xyz, src, name):
    """Find the (hemi, vertex) in `src` closest to an MNI coordinate,
    across both hemispheres, then grow a small label around it."""
    best = None
    for hemi_idx, hemi in enumerate(["lh", "rh"]):
        verts = src[hemi_idx]["vertno"]
        mni = mne.vertex_to_mni(verts, hemi_idx, SUBJECT, subjects_dir=SUBJECTS_DIR)
        d = np.linalg.norm(mni - np.array(mni_xyz), axis=1)
        j = np.argmin(d)
        if best is None or d[j] < best[0]:
            best = (d[j], hemi_idx, verts[j])
    dist, hemi_idx, vertex = best
    hemi = ["lh", "rh"][hemi_idx]
    print(f"  {name}: nearest vertex hemi={hemi} vertex={vertex} dist={dist:.1f}mm")
    label = mne.grow_labels(SUBJECT, seeds=[vertex], extents=[LABEL_EXTENT_MM],
                             hemis=[hemi_idx], subjects_dir=SUBJECTS_DIR,
                             names=[name])[0]
    return label


# Canonical 31-channel scalp layout. Used instead of each raw's own
# ch_names because at least one subject (sub-rtbpd018) has a session
# recorded with a different auxiliary-channel setup (missing Oz/POz,
# EOG/EKG channels named differently) -- picking down to this list
# before concatenation keeps every subject's own 4 conditions
# channel-consistent, and MNE's make_inverse_operator gracefully
# intersects against the (possibly larger) forward model's channel set.
CANONICAL_EEG_CHS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
                      "F7", "F8", "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz", "Oz",
                      "FC1", "FC2", "CP1", "CP2", "FC5", "FC6", "CP5", "CP6",
                      "TP9", "TP10", "POz"]


def prep_raw(raw, keep_chs):
    raw = raw.copy()
    raw.pick([c for c in keep_chs if c in raw.ch_names])
    raw.set_montage(STD_MONTAGE, on_missing="warn")
    raw.set_eeg_reference("average", projection=True)
    return raw


def main():
    subjects = list_subjects(HERE.parent / "subjects.txt")

    print("Loading source space / BEM ...")
    src = mne.read_source_spaces(SRC_PATH)

    # -- forward model: identical geometry for every subject, compute once --
    print("Finding first available raw for forward-model info ...")
    ref_info = None
    for subject in subjects:
        conditions = load_all_conditions(subject)
        for raw in conditions.values():
            if raw is not None:
                ref_info = prep_raw(raw, CANONICAL_EEG_CHS).info
                break
        if ref_info is not None:
            break
    print("Building forward solution (once, reused for all subjects) ...")
    fwd = mne.make_forward_solution(ref_info, trans=TRANS, src=src, bem=BEM_PATH,
                                     eeg=True, meg=False, verbose=False)

    print("Growing MPFC / PCC labels from MNI seeds ...")
    mpfc_label = nearest_vertex_label(MPFC_MNI, src, "MPFC")
    pcc_label = nearest_vertex_label(PCC_MNI, src, "PCC")

    rows_theta, rows_alpha = [], []

    for subject in subjects:
        print(f"=== {subject} ===")
        conditions = load_all_conditions(subject)
        present = {c: r for c, r in conditions.items() if r is not None}
        if len(present) < 2:
            print("  SKIP: too few conditions available")
            continue
        common_ch = None
        for r in present.values():
            chs = set(r.ch_names) & set(CANONICAL_EEG_CHS)
            common_ch = chs if common_ch is None else (common_ch & chs)
        keep_chs = [c for c in CANONICAL_EEG_CHS if c in common_ch]
        if len(keep_chs) < len(CANONICAL_EEG_CHS):
            missing = set(CANONICAL_EEG_CHS) - set(keep_chs)
            print(f"  NOTE: only {len(keep_chs)}/{len(CANONICAL_EEG_CHS)} channels common "
                  f"across this subject's conditions (missing: {sorted(missing)})")
        avail = {c: prep_raw(r, keep_chs) for c, r in present.items()}

        pooled = mne.concatenate_raws([r.copy() for r in avail.values()])
        cov = mne.compute_raw_covariance(pooled, method="auto", verbose=False)
        inv = make_inverse_operator(pooled.info, fwd, cov, loose=1.0, depth=0.8, verbose=False)

        row_t = {"subject": subject.replace("sub-", "")}
        row_a = {"subject": subject.replace("sub-", "")}
        for cond in CONDITIONS:
            raw = avail.get(cond)
            if raw is None:
                row_t[cond] = ""
                row_a[cond] = ""
                print(f"  MISSING: {cond}")
                continue
            stc_mpfc = apply_inverse_raw(raw, inv, LAMBDA2, method="eLORETA",
                                          label=mpfc_label, verbose=False)
            stc_pcc = apply_inverse_raw(raw, inv, LAMBDA2, method="eLORETA",
                                         label=pcc_label, verbose=False)
            ts_mpfc = mne.extract_label_time_course(stc_mpfc, mpfc_label, src,
                                                      mode="mean_flip", verbose=False)[0]
            ts_pcc = mne.extract_label_time_course(stc_pcc, pcc_label, src,
                                                     mode="mean_flip", verbose=False)[0]
            sfreq = raw.info["sfreq"]
            row_t[cond] = imaginary_coherence(ts_mpfc, ts_pcc, sfreq, *BANDS["theta"])
            row_a[cond] = imaginary_coherence(ts_mpfc, ts_pcc, sfreq, *BANDS["alpha"])
            print(f"  {cond}: theta={row_t[cond]:.4f}  alpha={row_a[cond]:.4f}")
        rows_theta.append(row_t)
        rows_alpha.append(row_a)

    for name, rows in [("theta", rows_theta), ("alpha", rows_alpha)]:
        out = EEG_DIR / f"eeg_loreta_mpfc_pcc_{name}_wide.csv"
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["subject"] + CONDITIONS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
