# rtBPD EEG Preprocessing Setup

## Overview
The rtBPD project uses a modified version of the DMNELF microstate/PDA pipeline, with dedicated configuration and deployment scripts.

## Directory Structure

### Local (Dropbox)
```
/Users/cccbauer/MIT Dropbox/Clemen Bauer/04_2026/0_ResearchScientist/02_rtbpd/microstate_pda_v3/
├── scripts/       # Local processing scripts
├── logs/          # Local job logs
├── figures/       # Analysis figures
├── models/        # Saved models
└── results/       # Analysis results
```

### Cluster
```
/projects/swglab/data/rtbpd/
├── analysis/MNE/jupyter/microstate_pda_v3/
│   ├── scripts/
│   ├── logs/
│   ├── figures/
│   ├── models/
│   └── results/
└── derivatives/
    └── eeg_preprocessed/    ← Output goes here
```

## Key Files for rtBPD

### Configuration
- **config_rtbpd.py**: rtBPD-specific configuration (paths, subjects, parameters)
  - Cluster paths point to `/projects/swglab/data/rtbpd/`
  - Local paths point to the Dropbox rtbpd folder
  - Subjects: `sub-rtbpd003` (expand as needed)

### Deployment
- **eeg_preproc_deploy_rtbpd.py**: Wrapper to submit EEG preprocessing jobs for rtBPD
  - Usage: `python deploy_scripts/eeg_preproc_deploy_rtbpd.py`
  - Submits both 250 Hz and 500 Hz preprocessing jobs

## Raw Data Location
- Local EEG files: `/Users/cccbauer/Documents/GitHub/rt-BPD/analysis/edfs/`
  - Naming: `sub-rtbpd003_task-feedback-run01.edf` etc.

## Usage

### 1. Activate Environment
```bash
cd /Users/cccbauer/Documents/GitHub/rt-BPD/analysis
conda activate rtbpd_env
```

### 2. Deploy Preprocessing
```bash
cd MNE/mne_eeg_preprocessing
python deploy_scripts/eeg_preproc_deploy_rtbpd.py
```

### 3. Monitor Jobs
```bash
ssh cccbauer@explorer.northeastern.edu "squeue -u cccbauer"
```

### 4. Fetch Results
```bash
python deploy_scripts/fetch_results.py
```

## Configuration Parameters

Edit `config_rtbpd.py` to modify:
- **SUBJECTS**: Add more rtBPD subjects as they're acquired
- **RUN_MAP**: Adjust task/run structure if different from feedback-01-04
- **EEG parameters**: SFREQ, N_CHANNELS, etc.
- **Microstate parameters**: N_MICROSTATES, KMEANS settings
- **fMRI parameters**: N_PARCELS, DMN_IDX, CEN_IDX

## Notes

- The original DMNELF pipeline is preserved in `config.py` and `eeg_preproc_deploy.py`
- `config_rtbpd.py` runs in parallel without affecting DMNELF processing
- Update subject lists in `config_rtbpd.py` as new rtBPD subjects are acquired
- fMRI paths (DIFUMO_ROOT, CONFOUND_ROOT) may need adjustment based on actual data location

## Troubleshooting

If scripts fail with import errors:
- Ensure you're using `config_rtbpd` imports, not the base `config`
- Check that paths in `config_rtbpd.py` match your actual directory structure
- Verify SSH keys are set up for passwordless cluster access
