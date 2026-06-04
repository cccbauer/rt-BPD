# fMRI Self-Reference Analysis Pipeline — HPC Launch Guide

## Overview

This repository contains two complementary single-subject Level 1 FEAT analysis pipelines for the self-reference fMRI task on the Northeastern Explorer HPC cluster:

1. **Raw FSL Pipeline** (`run_singlesubject_level1.py`) — Uses raw BOLD data with FSL preprocessing
2. **fMRIPrep Pipeline** (`run_singlesubject_fmriprep_level1.py`) — Uses fMRIPrep preprocessed derivatives

Both pipelines generate FSL FEAT configuration files and timing files for event-related analysis.

---

## Quick Start

### Option 1: Launch Raw FSL Pipeline

**On the HPC cluster:**

```bash
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference

# Generate FEAT files and submit job
sbatch submit_level1_analysis.sh
```

Check job status:
```bash
squeue -u $USER --job=<JOB_ID>
```

### Option 2: Launch fMRIPrep Pipeline

**On the HPC cluster:**

```bash
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/fmriprep

# Submit job (using SLURM array for runs 1 and 2)
sbatch run_feat_fmriprep_sub-rtbpd001_ses-nf1.sh
```

Check job status:
```bash
squeue -u $USER
```

---

## Setup & Prerequisites

### Local Workspace (macOS)

1. **Files in** `/Users/cccbauer/Documents/GitHub/rt-BPD/analysis/selfreference/`:
   - `run_singlesubject_level1.py` — Raw FSL pipeline script
   - `run_singlesubject_fmriprep_level1.py` — fMRIPrep pipeline script
   - `template_level1.fsf` — FSL FEAT template configuration

2. **Python dependencies (local):**
   ```bash
   python3 -m pip install pandas numpy
   ```

### Remote HPC Cluster (Northeastern Explorer)

**Required modules:**
```bash
module load fsl
module load python/3.9    # If available
```

If `python/3.9` not available, system Python 3 is pre-installed.

---

## Detailed Workflow

### Step 1: Transfer Scripts to HPC

From your local machine:

```bash
scp run_singlesubject_level1.py \
    cccbauer@explorer.northeastern.edu:/projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/

scp run_singlesubject_fmriprep_level1.py \
    cccbauer@explorer.northeastern.edu:/projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/
```

### Step 2: Connect to HPC

```bash
ssh cccbauer@explorer.northeastern.edu
```

### Step 3: Generate Analysis Files

#### For Raw FSL Pipeline:

```bash
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference

python3 run_singlesubject_level1.py \
    --subject sub-rtbpd001 \
    --session ses-nf1 \
    --base-dir /projects/swglab/data/rtBPD
```

**Output generated in:** `level1/run1/` and `level1/run2/`
- `semantic_events.txt`, `self_events.txt`, `other_events.txt`
- `sub-rtbpd001_ses-nf1_run-{1,2}_level1.fsf`
- `submit_level1_analysis.sh` (SLURM batch script)

#### For fMRIPrep Pipeline:

```bash
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference

python3 run_singlesubject_fmriprep_level1.py \
    --subject sub-rtbpd001 \
    --session ses-nf1 \
    --base-dir /projects/swglab/data/rtBPD
```

**Output generated in:** `level1/fmriprep/run1/` and `level1/fmriprep/run2/`
- Timing files (semantic, self, other events)
- Confound regressors extracted from fMRIPrep
- `sub-rtbpd001_ses-nf1_run-{1,2}_fmriprep_level1.fsf`
- `run_feat_fmriprep_sub-rtbpd001_ses-nf1.sh` (SLURM batch script)
- `COMPARISON_REPORT.md` (pipeline comparison documentation)

### Step 4: Submit Job to SLURM

#### Raw FSL Pipeline:

```bash
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference

chmod +x submit_level1_analysis.sh
sbatch submit_level1_analysis.sh
```

Returns: `Submitted batch job <JOB_ID>`

#### fMRIPrep Pipeline:

```bash
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/fmriprep

chmod +x run_feat_fmriprep_sub-rtbpd001_ses-nf1.sh
sbatch run_feat_fmriprep_sub-rtbpd001_ses-nf1.sh
```

---

## Job Monitoring

### Check Job Status

```bash
# View all your jobs
squeue -u $USER

# View specific job
squeue -u $USER --job=<JOB_ID>

# View job details
scontrol show job <JOB_ID>
```

### View Job Output

```bash
# Raw FSL pipeline
tail -f /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/job_<JOB_ID>.out
tail -f /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/job_<JOB_ID>.err

# fMRIPrep pipeline (SLURM array)
tail -f /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/fmriprep/run_feat_fmriprep_sub-rtbpd001_ses-nf1_1.out
tail -f /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/fmriprep/run_feat_fmriprep_sub-rtbpd001_ses-nf1_2.out
```

### Cancel a Job

```bash
scancel <JOB_ID>
```

---

## Resource Requirements

### Raw FSL Pipeline
- **Time:** 30 minutes
- **Memory:** 8 GB
- **CPUs:** 2 cores
- **Storage:** ~10 GB output (combined runs)

### fMRIPrep Pipeline
- **Time:** 2 hours per run (array job)
- **Memory:** 16 GB
- **CPUs:** 4 cores
- **Storage:** ~2-3 GB confounds + timing files per run

---

## Output Locations

### Raw FSL Pipeline Results

```
level1/
├── run1/
│   ├── semantic_events.txt
│   ├── self_events.txt
│   ├── other_events.txt
│   └── sub-rtbpd001_ses-nf1_run-1_level1.fsf
├── run2/
│   ├── semantic_events.txt
│   ├── self_events.txt
│   ├── other_events.txt
│   └── sub-rtbpd001_ses-nf1_run-2_level1.fsf
└── sub-rtbpd001_ses-nf1_run-{1,2}_level1.feat/
    ├── stats/
    └── logs/
```

### fMRIPrep Pipeline Results

```
level1/fmriprep/
├── run1/
│   ├── semantic_events.txt
│   ├── self_events.txt
│   ├── other_events.txt
│   ├── confounds.txt
│   └── sub-rtbpd001_ses-nf1_run-1_fmriprep_level1.fsf
├── run2/
│   ├── semantic_events.txt
│   ├── self_events.txt
│   ├── other_events.txt
│   ├── confounds.txt
│   └── sub-rtbpd001_ses-nf1_run-2_fmriprep_level1.fsf
├── sub-rtbpd001_ses-nf1_run-{1,2}_fmriprep_level1.feat/
│   ├── stats/
│   └── logs/
└── COMPARISON_REPORT.md
```

---

## Data Sources

### Raw BOLD Input
```
/projects/swglab/data/rtBPD/rawdata/sub-rtbpd001/ses-nf1/func/
  sub-rtbpd001_ses-nf1_task-selfref_run-0{1,2}_bold.nii.gz
  sub-rtbpd001_ses-nf1_task-selfref_run-0{1,2}_bold.json
```

### fMRIPrep Preprocessed Input
```
/projects/swglab/data/rtBPD/derivatives/fmriprep_25.2.5_fmap/sub-rtbpd001/ses-nf1/func/
  sub-rtbpd001_ses-nf1_task-selfref_run-0{1,2}_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz
  sub-rtbpd001_ses-nf1_task-selfref_run-0{1,2}_desc-confounds_timeseries.tsv
  sub-rtbpd001_ses-nf1_task-selfref_run-0{1,2}_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz
```

### Event Files
```
/projects/swglab/data/rtBPD/sourcedata/task_outputs/rtBPD001/
  sub-rtbpd001_ses-nf_task-selfref_run-{1,2}_events.tsv
```

---

## Troubleshooting

### Issue: Script Not Found

**Error:** `python3: can't open file 'run_singlesubject_level1.py': [Errno 2] No such file or directory`

**Solution:**
```bash
# Verify files are in correct directory
ls -la /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/

# If missing, transfer from local:
scp run_singlesubject_level1.py cccbauer@explorer.northeastern.edu:/projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/
```

### Issue: Module Load Failure

**Error:** `Unable to locate a modulefile for 'python/3.9'`

**Solution:**
```bash
# Use system Python 3
python3 --version  # Should show Python 3.10+

# Continue with scripts — they work with Python 3.10+ too
python3 run_singlesubject_level1.py ...
```

### Issue: Path Not Found

**Error:** `ERROR: Path does not exist: /projects/swglab/data/rtBPD/...`

**Solution:**
1. Verify you're using correct base directory:
   ```bash
   --base-dir /projects/swglab/data/rtBPD
   ```

2. Check raw data exists:
   ```bash
   ls -lh /projects/swglab/data/rtBPD/rawdata/sub-rtbpd001/ses-nf1/func/
   ```

3. Check sourcedata exists:
   ```bash
   ls -lh /projects/swglab/data/rtBPD/sourcedata/task_outputs/rtBPD001/
   ```

### Issue: Job Stuck in PENDING

**Cause:** Resource contention or scheduling delay

**Check:**
```bash
sinfo  # Shows node availability
squeue -u $USER  # Shows all jobs
```

**Wait or adjust:**
```bash
# Reduce resources in SBATCH header (if needed)
#SBATCH --mem=4GB    # Reduce from 8GB
#SBATCH --cpus-per-task=1  # Reduce from 2
```

### Issue: FEAT Complains About Missing Files

**Error:** `fsl: command not found` or FSL issues

**Solution:**
```bash
# Load FSL module before submitting job
module load fsl

# Verify FSL is available
which feat
feat --version
```

---

## Pipeline Comparison

See `level1/COMPARISON_REPORT.md` for detailed comparison between:
- **Raw FSL:** Linear registration, basic motion confounds
- **fMRIPrep:** Non-linear registration, comprehensive confound handling, B0 correction

**Recommendation:** Use **fMRIPrep** for publication-quality results. Use **Raw FSL** for quick exploratory checks.

---

## Command Summary

```bash
# Setup
ssh cccbauer@explorer.northeastern.edu
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference

# Generate files (Raw FSL)
python3 run_singlesubject_level1.py --subject sub-rtbpd001 --session ses-nf1 --base-dir /projects/swglab/data/rtBPD

# Submit Raw FSL job
sbatch submit_level1_analysis.sh

# Generate files (fMRIPrep)
python3 run_singlesubject_fmriprep_level1.py --subject sub-rtbpd001 --session ses-nf1 --base-dir /projects/swglab/data/rtBPD

# Submit fMRIPrep job
sbatch level1/fmriprep/run_feat_fmriprep_sub-rtbpd001_ses-nf1.sh

# Monitor
squeue -u $USER
```

---

## Support & Questions

For issues or questions:
1. Check output logs: `job_*.err` and `job_*.out`
2. Verify data paths exist
3. Check FSL module is loaded
4. Verify Python 3.x is available
5. Confirm SLURM account access

**Job IDs from successful submissions:**
- Raw FSL: 7426280 (initial test run)
- fMRIPrep: [pending — will be assigned on submission]

---

**Last Updated:** June 4, 2026
**Subject:** sub-rtbpd001
**Session:** ses-nf1
