# config_rtbpd.py — rtBPD EEG preprocessing pipeline
# Adapted from DMNELF config with rtbpd-specific paths and subjects
from pathlib import Path

# ── SSH / Cluster ──────────────────────────────────────────
CLUSTER_USER   = "cccbauer"
CLUSTER_HOST   = "explorer.northeastern.edu"
CLUSTER_SSH    = CLUSTER_USER + "@" + CLUSTER_HOST
SLURM_ACCOUNT  = "suewhit"
PYTHON         = "/home/cccbauer/.conda/envs/eeg_preproc/bin/python"

# ── Cluster paths — EEG Preprocessing ──────────────────────
# Scripts and job management for EEG preprocessing
EEG_PREPROC_BASE = "/projects/swglab/data/rtBPD/analysis/MNE/eeg_preprocessing"
# Input raw EEG data in BIDS format
EEG_RAW_ROOT     = "/projects/swglab/data/rtBPD/rawdata_eeg"
# Output directory for preprocessed FIF files and QC images
EEG_OUT_ROOT     = "/projects/swglab/data/rtBPD/derivatives/eeg_preprocessed"
EEG_PREP_ROOT    = Path("/projects/swglab/data/rtBPD/derivatives/eeg_preprocessed")

# ── Cluster paths — Microstate Analysis ────────────────────
# Scripts and analysis for microstate PDA pipeline
MICROSTATE_BASE = "/projects/swglab/data/rtBPD/analysis/MNE/microstate_pda_v3"
# fMRI-related paths for integration with microstate analysis
DIFUMO_ROOT     = "/projects/swglab/data/rtBPD/analysis/MNE/microstate_pda_v3/derivatives/difumo_timeseries"
CONFOUND_ROOT   = "/projects/swglab/data/rtBPD/derivatives/fmriprep"
FMRIPREP_ROOT   = "/projects/swglab/data/rtBPD/derivatives/fmriprep"

# ── Local paths (machine-agnostic) ─────────────────────────
import os
_user = os.environ.get("USER", "")
if _user == "anitya":
    _dropbox = Path("/Users/anitya/MIT Dropbox/Clemen Bauer/04_2026/0_ResearchScientist/02_rtbpd")
elif _user == "cccbauer":
    _dropbox = Path("/Users/cccbauer/MIT Dropbox/Clemen Bauer/04_2026/0_ResearchScientist/02_rtbpd")
else:
    _dropbox = Path.home() / "rtbpd"

LOCAL_BASE  = _dropbox / "microstate_pda_v3"
SCRIPTS_DIR = LOCAL_BASE / "scripts"
FIGURES_DIR = LOCAL_BASE / "figures"
LOGS_DIR    = LOCAL_BASE / "logs"
MODELS_DIR  = LOCAL_BASE / "models"
RESULTS_DIR = LOCAL_BASE / "results"

# ── Subjects ───────────────────────────────────────────────
# rtbpd subjects (42 total from rawdata_eeg/)
SUBJECTS = [
    "sub-rtbpd002",
    "sub-rtbpd003",
    "sub-rtbpd004",
    "sub-rtbpd009",
    "sub-rtbpd010",
    "sub-rtbpd011",
    "sub-rtbpd012",
    "sub-rtbpd013",
    "sub-rtbpd015",
    "sub-rtbpd018",
    "sub-rtbpd020",
    "sub-rtbpd021",
    "sub-rtbpd022",
    "sub-rtbpd024",
    "sub-rtbpd026",
    "sub-rtbpd027",
    "sub-rtbpd028",
    "sub-rtbpd030",
    "sub-rtbpd034",
    "sub-rtbpd036",
    "sub-rtbpd038",
    "sub-rtbpd040",
]

# Runs with no raw data (never acquired) — excluded from pipeline
MISSING_RUNS = {}

# ── Tasks / runs ───────────────────────────────────────────
# rtbpd task structure from rawdata_eeg
# Note: Not all subjects have all tasks; adjust per analysis needs
RUN_MAP = {
    "feedback":     ["01", "02", "03", "04", "05"],
    "rest":         ["01", "02", "03", "04"],
    "selfref":      ["01", "02", "03", "04"],
    "transferpre":  ["01"],
    "transferpost": ["01"],
}

# ── EEG ────────────────────────────────────────────────────
SFREQ          = 250        # Hz after resampling
N_CHANNELS     = 31         # Standard EEG cap
TR_SAMPLES     = 240        # EEG samples per TR at 250 Hz
ALIGNMENT_TOL  = 480        # max tolerated misalignment (~2 TR)

# ── Microstate — Custo 2017 ────────────────────────────────
N_MICROSTATES       = 7     # NOT 4 — validated against Tarailis 2023
N_KMEANS_RESTARTS   = 20
KMEANS_MAX_ITER     = 1000
GFP_OUTLIER_SD      = 3.0   # reject GFP peaks above this for fitting
POLARITY_INVARIANT  = True  # standard for microstate analysis

# ── fMRI / DiFuMo-64 ───────────────────────────────────────
N_PARCELS      = 64
# DiFuMo-64 parcel indices (0-based) for DMN and CEN
DMN_IDX = [3, 6, 29, 35, 38, 58, 60, 61]
CEN_IDX = [4, 31, 47, 48, 50, 51]

# ── MURFI-aligned PDA ──────────────────────────────────────
BASELINE_VOLS  = 25         # first 25 vols = 30s baseline per run
PSA_WINDOW     = 25         # rolling window for PSA multiplier

# ── HRF convolution ────────────────────────────────────────
TR             = 1.2        # seconds
HRF_PEAK_S     = 5.0        # canonical HRF peak delay (seconds)

# ── Decoder ────────────────────────────────────────────────
# Features: 7 T-hat (TESS) + GFP + GMD = 9 per TR
N_FEATURES     = 9
DECODER_MODEL  = "elasticnet"
ALPHAS         = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
CV_STRATEGY    = "leave_one_run_out"
TRAIN_TASK     = "feedback"
TEST_TASKS     = ["feedback"]
Z_SCORE_FEATS  = True
Z_SCORE_TARGET = True

# EEG filename suffix for minimally preprocessed files
EEG_RAW_SUFFIX = "_desc-bvaAC1kHz_eeg.edf"
