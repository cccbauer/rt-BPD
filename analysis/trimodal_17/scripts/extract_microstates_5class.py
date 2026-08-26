#!/usr/bin/env python3
"""
extract_microstates_5class.py
5-class (A-E) microstate analysis for the trimodal_17 cohort, using
pycrostates -- same method as extract_microstates.py (4-class canonical
solution), but extended to 5 classes specifically to test the BPD-
specific microstate signature reported in Deiber et al. 2023 (Brain
Topography): lower MS-C prevalence and higher MS-E prevalence in BPD
vs controls, where MS-E only exists in a 5+-class solution (it isn't
part of the standard 4-class A-D scheme used in extract_microstates.py).

Same steps as the 4-class script: fit one group-level template on all
17 subjects x 4 conditions pooled, backfit per subject x condition,
extract time coverage / mean duration / occurrence rate per class.
Outputs use an "ms5_" prefix (A-E) to stay distinct from the 4-class
"ms_" (A-D) files -- these are two separate, complementary analyses,
not a replacement of one by the other.

Must run on the cluster (needs the eeg_preproc conda env, which has
pycrostates 0.6.1):
    /home/cccbauer/.conda/envs/eeg_preproc/bin/python extract_microstates_5class.py
"""
import csv
from pathlib import Path
import numpy as np
import mne
from pycrostates.cluster import ModKMeans

from _eeg_io import load_all_conditions, list_subjects, CONDITIONS

mne.set_log_level("ERROR")

HERE = Path(__file__).resolve().parent
EEG_DIR = HERE.parent / "eeg"
EEG_DIR.mkdir(parents=True, exist_ok=True)

N_CLUSTERS = 5
EXCLUDE_CHS = ["TP9", "TP10"]
MIN_SEGMENT_SAMPLES = 8  # ~32ms at 250Hz, standard noise-rejection threshold
CLASS_LABELS = "ABCDE"
# Marqui 1995 majority-vote smoothing before segment-length rejection --
# standard practice, not just a speed hack: unsmoothed (factor=0)
# segmentation produces a huge number of 1-2-sample segments that the
# length-rejection step then reassigns one at a time (729s vs 111s per
# 10-min recording, measured on this data with the 4-class script).
SMOOTH_FACTOR = 10
SMOOTH_HALF_WINDOW = 3


def clean_raw(raw):
    raw = raw.copy()
    drop = [ch for ch in raw.ch_names if "ECG" in ch.upper() or ch in EXCLUDE_CHS]
    if drop:
        raw.drop_channels(drop)
    return raw


def main():
    subjects = list_subjects(HERE.parent / "subjects.txt")

    print("=" * 60)
    print("1. Loading all subjects x conditions")
    print("=" * 60)
    all_raws = {}  # (subject, condition) -> raw
    common_ch = None
    for subject in subjects:
        conditions = load_all_conditions(subject)
        for cond in CONDITIONS:
            raw = conditions.get(cond)
            if raw is None:
                print(f"  MISSING: {subject} {cond}")
                continue
            raw = clean_raw(raw)
            all_raws[(subject, cond)] = raw
            chset = set(raw.ch_names)
            common_ch = chset if common_ch is None else (common_ch & chset)
        print(f"  loaded {subject}")

    common_ch = sorted(common_ch)
    print(f"\nCommon channels ({len(common_ch)}): {common_ch}")
    for key, raw in all_raws.items():
        if raw.ch_names != common_ch:
            raw.reorder_channels(common_ch)

    print("\n" + "=" * 60)
    print(f"2. Fitting group-level ModKMeans (n_clusters={N_CLUSTERS})")
    print("=" * 60)
    pooled = mne.concatenate_raws([r.copy() for r in all_raws.values()], verbose=False)
    cluster = ModKMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    cluster.fit(pooled, n_jobs=4)
    print(f"GEV (pooled fit): {cluster.GEV_:.4f}")

    print("\n" + "=" * 60)
    print("3+4. Backfitting each subject x condition, extracting parameters")
    print("=" * 60)

    PARAMS = ["timecov", "meandurs", "occurrences", "gev"]
    raw_results = {}
    gev_totals = {}

    for subject in subjects:
        for cond in CONDITIONS:
            raw = all_raws.get((subject, cond))
            if raw is None:
                continue
            seg = cluster.predict(raw, min_segment_length=MIN_SEGMENT_SAMPLES,
                                    reject_edges=True, factor=SMOOTH_FACTOR,
                                    half_window_size=SMOOTH_HALF_WINDOW)
            params = seg.compute_parameters()
            class_keys = sorted({k.rsplit("_", 1)[0] for k in params if k.endswith("_gev")})
            raw_results[(subject, cond)] = {
                ck: {p: params.get(f"{ck}_{p}", "") for p in PARAMS} for ck in class_keys
            }
            for ck in class_keys:
                gev_totals[ck] = gev_totals.get(ck, 0.0) + params.get(f"{ck}_gev", 0.0)
            print(f"  {subject} {cond}: OK")

    ranked = sorted(gev_totals, key=lambda k: -gev_totals[k])
    label_map = {orig: CLASS_LABELS[i] for i, orig in enumerate(ranked)}  # A=highest total GEV
    print(f"Class GEV ranking -> canonical label: {label_map}")

    OUT_PARAMS = ["timecov", "meandurs", "occurrences"]
    rows = {f"ms5_{lbl}_{p}": [] for lbl in CLASS_LABELS for p in OUT_PARAMS}

    for subject in subjects:
        sid = subject.replace("sub-", "")
        vals = {m: {"subject": sid} for m in rows}
        for cond in CONDITIONS:
            result = raw_results.get((subject, cond))
            if result is None:
                for m in rows:
                    vals[m][cond] = ""
                continue
            for orig, lbl in label_map.items():
                for p in OUT_PARAMS:
                    m = f"ms5_{lbl}_{p}"
                    vals[m][cond] = result.get(orig, {}).get(p, "")
        for m in rows:
            rows[m].append(vals[m])

    for m, r in rows.items():
        out = EEG_DIR / f"eeg_{m}_wide.csv"
        with open(out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["subject"] + CONDITIONS)
            writer.writeheader()
            writer.writerows(r)
        print(f"Saved: {out}")

    np.save(str(EEG_DIR / "microstate_templates_5class.npy"), cluster.cluster_centers_)
    with open(EEG_DIR / "microstate_channel_order.txt", "w") as f:
        f.write("\n".join(common_ch))
    print(f"Saved templates and channel order to {EEG_DIR}")


if __name__ == "__main__":
    main()
