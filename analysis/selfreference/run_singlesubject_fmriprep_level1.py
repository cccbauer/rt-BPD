#!/usr/bin/env python3
"""
Single Subject Level 1 FEAT Analysis using fMRIPrep Outputs
Generates FSL FEAT setup files using preprocessed data from fMRIPrep

Usage:
    python run_singlesubject_fmriprep_level1.py --subject sub-rtbpd001 --session ses-nf1
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import json
import subprocess

class FMRIPrepLevel1:
    def __init__(self, subject, session, base_dir):
        """Initialize analysis parameters for fMRIPrep preprocessing"""
        self.subject = subject
        self.session = session
        self.base_dir = Path(base_dir)
        
        # Extract numeric subject code (e.g., "001" from "sub-rtbpd001")
        subject_num = ''.join(c for c in subject if c.isdigit()).lstrip('0') or '0'
        subject_num = subject_num.zfill(3)  # Pad to 3 digits
        subject_code = f"rtBPD{subject_num}"  # "rtBPD001"
        
        # fMRIPrep derivative paths
        self.fmriprep_dir = self.base_dir / "derivatives" / "fmriprep_25.2.5_fmap" / subject / session / "func"
        self.fmriprep_anat_dir = self.base_dir / "derivatives" / "fmriprep_25.2.5_fmap" / subject / "ses-loc" / "anat"
        self.sourcedata_dir = self.base_dir / "sourcedata" / "task_outputs" / subject_code
        self.analysis_dir = self.base_dir / "analysis" / "proj_clemens" / "from_remind" / "self_reference" / "level1" / "fmriprep"
        self.template_fsf = self.base_dir / "analysis" / "proj_clemens" / "from_remind" / "self_reference" / "template_level1_fmriprep.fsf"

        # Runs
        self.runs = [1, 2]
        self.tr = 1.2  # TR in seconds
        self.space = "MNI152NLin6Asym"  # fMRIPrep space
        self.resolution = "res-2"  # 2mm resolution

        # fMRIPrep T1 (already in MNI152NLin6Asym 2mm) used as FEAT highres so a reg/ dir is produced
        self.t1_mni = self.fmriprep_anat_dir / f"{subject}_ses-loc_space-MNI152NLin6Asym_res-2_desc-preproc_T1w.nii.gz"
        self.t1_mni_mask = self.fmriprep_anat_dir / f"{subject}_ses-loc_space-MNI152NLin6Asym_res-2_desc-brain_mask.nii.gz"
        self.struct_brain = self.analysis_dir / "anat" / f"{subject}_ses-loc_space-MNI152NLin6Asym_res-2_desc-brain_T1w.nii.gz"

        # FSL standard-space brain template
        self.fsldir = os.environ.get("FSLDIR", "/projects/swglab/software/fsl/fsl-6.0.7.18")
        self.standard_brain = f"{self.fsldir}/data/standard/MNI152_T1_2mm_brain"
        
        # Event types
        self.ev_names = ["semantic", "self", "other"]
        
    def validate_paths(self):
        """Validate that all required paths exist"""
        required_paths = [
            self.fmriprep_dir,
            self.sourcedata_dir,
            self.template_fsf,
            self.t1_mni,
            self.t1_mni_mask
        ]

        for path in required_paths:
            if not path.exists():
                print(f"ERROR: Path does not exist: {path}")
                return False
        return True

    def prepare_structural(self):
        """Create a brain-extracted MNI-space T1 (preproc T1 * brain mask) for FEAT highres."""
        print(f"\n--- Preparing structural (fMRIPrep MNI T1) ---")
        self.struct_brain.parent.mkdir(parents=True, exist_ok=True)

        if self.struct_brain.exists():
            print(f"  Using existing brain-extracted T1: {self.struct_brain}")
            return True

        print(f"  Masking {self.t1_mni.name} with brain mask")
        result = subprocess.run(
            ['fslmaths', str(self.t1_mni), '-mas', str(self.t1_mni_mask), str(self.struct_brain)],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"ERROR: fslmaths failed: {result.stderr}")
            return False
        print(f"  Created brain-extracted T1: {self.struct_brain}")
        return True
    
    def load_events(self, run):
        """Load events from TSV file"""
        # Event files use ses-nf but BIDS raw data uses ses-nf1
        # Extract session code and remove trailing digit if present
        session_code = self.session.split('-')[1]  # e.g., "nf1" from "ses-nf1"
        if session_code.endswith('1'):
            session_code = session_code[:-1]  # "nf1" -> "nf"
        
        events_file = self.sourcedata_dir / f"{self.subject}_ses-{session_code}_task-selfref_run-{run}_events.tsv"
        
        if not events_file.exists():
            print(f"WARNING: Events file not found: {events_file}")
            return None
        
        df = pd.read_csv(events_file, sep='\t')
        print(f"Loaded {len(df)} events from run {run}")
        return df
    
    def load_confounds(self, run):
        """Load confound regressors from fMRIPrep confounds file"""
        confounds_file = self.fmriprep_dir / f"{self.subject}_{self.session}_task-selfref_run-{run:02d}_desc-confounds_timeseries.tsv"
        
        if not confounds_file.exists():
            print(f"WARNING: Confounds file not found: {confounds_file}")
            return None
        
        df = pd.read_csv(confounds_file, sep='\t')
        print(f"Loaded confounds from {confounds_file}")
        print(f"  Available columns: {df.columns.tolist()[:10]}... ({len(df.columns)} total)")
        return df
    
    def extract_word_events(self, events_df):
        """Extract word presentation events grouped by block type"""
        word_events = events_df[events_df['trial_type'].isin(['positive', 'negative'])].copy()
        semantic_events = word_events[word_events['block_type'] == 'semantic'].copy()
        self_events = word_events[word_events['block_type'] == 'self'].copy()
        other_events = word_events[word_events['block_type'] == 'other'].copy()

        return semantic_events, self_events, other_events
    
    def create_timing_files(self, run):
        """Create FSL 3-column timing files for each EV"""
        print(f"\n--- Creating timing files for run {run} (fMRIPrep) ---")
        
        events_df = self.load_events(run)
        if events_df is None:
            return False
        
        semantic_events, self_events, other_events = self.extract_word_events(events_df)
        
        # Create run-specific analysis directory
        run_dir = self.analysis_dir / f"run{run}"
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Write timing files
        if len(semantic_events) > 0:
            semantic_file = run_dir / "semantic_events.txt"
            semantic_timing = semantic_events[['onset', 'duration']].astype(float).values
            semantic_timing = np.column_stack([semantic_timing, np.ones(len(semantic_timing))])
            np.savetxt(semantic_file, semantic_timing, fmt='%.4f', delimiter=' ')
            print(f"  Created {semantic_file}")

        if len(self_events) > 0:
            self_file = run_dir / "self_events.txt"
            self_timing = self_events[['onset', 'duration']].astype(float).values
            self_timing = np.column_stack([self_timing, np.ones(len(self_timing))])
            np.savetxt(self_file, self_timing, fmt='%.4f', delimiter=' ')
            print(f"  Created {self_file}")

        if len(other_events) > 0:
            other_file = run_dir / "other_events.txt"
            other_timing = other_events[['onset', 'duration']].astype(float).values
            other_timing = np.column_stack([other_timing, np.ones(len(other_timing))])
            np.savetxt(other_file, other_timing, fmt='%.4f', delimiter=' ')
            print(f"  Created {other_file}")
        
        return True
    
    def create_confound_files(self, run):
        """Create confound regressors file for FEAT"""
        print(f"\n--- Creating confound files for run {run} ---")
        
        confounds_df = self.load_confounds(run)
        if confounds_df is None:
            return False
        
        run_dir = self.analysis_dir / f"run{run}"
        run_dir.mkdir(parents=True, exist_ok=True)  # Ensure directory exists
        
        # Select standard fMRIPrep confound columns (motion + ICA-AROMA)
        confound_cols = [col for col in confounds_df.columns 
                        if any(pattern in col for pattern in [
                            'trans_x', 'trans_y', 'trans_z',
                            'rot_x', 'rot_y', 'rot_z',
                            'framewise_displacement',
                            'dvars',
                            'aroma_motion'
                        ])]
        
        if not confound_cols:
            # Fallback to basic motion parameters
            confound_cols = [col for col in confounds_df.columns 
                           if any(pattern in col for pattern in ['trans', 'rot'])]
        
        print(f"  Using {len(confound_cols)} confound regressors:")
        for col in confound_cols[:10]:
            print(f"    - {col}")
        if len(confound_cols) > 10:
            print(f"    ... and {len(confound_cols) - 10} more")
        
        # Write confounds to file
        confounds_file = run_dir / "confounds.txt"
        confounds_subset = confounds_df[confound_cols].fillna(0)
        np.savetxt(confounds_file, confounds_subset.values, fmt='%.6f')
        print(f"  Created {confounds_file}")
        
        return True
    
    def get_fmriprep_bold(self, run):
        """Get path to preprocessed BOLD in standard space"""
        bold_file = self.fmriprep_dir / f"{self.subject}_{self.session}_task-selfref_run-{run:02d}_space-{self.space}_{self.resolution}_desc-preproc_bold.nii.gz"
        
        if not bold_file.exists():
            print(f"ERROR: fMRIPrep BOLD not found: {bold_file}")
            return None
        
        return bold_file
    
    def get_volume_count(self, bold_file):
        """Get the number of volumes in BOLD file using fslinfo"""
        try:
            result = subprocess.run(['fslinfo', str(bold_file)], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                print(f"ERROR: fslinfo failed with code {result.returncode}: {result.stderr}")
                print(f"Using default 324 volumes")
                return 324
            
            for line in result.stdout.split('\n'):
                if line.startswith('dim4'):
                    try:
                        vol_count = int(line.split()[-1])
                        print(f"  Successfully detected {vol_count} volumes from BOLD file")
                        return vol_count
                    except ValueError as e:
                        print(f"ERROR: Could not parse volume count from line: {line}")
                        print(f"Using default 324 volumes")
                        return 324
            
            print(f"ERROR: dim4 line not found in fslinfo output")
            print(f"Using default 324 volumes")
            return 324
            
        except Exception as e:
            print(f"ERROR: Exception in get_volume_count: {e}")
            print(f"Using default 324 volumes")
            return 324
    
    def create_feat_file(self, run, output_feat_dir):
        """Create FSL FEAT setup file for fMRIPrep outputs"""
        print(f"\n--- Creating FEAT setup file for run {run} (fMRIPrep) ---")
        
        # Read template
        with open(self.template_fsf, 'r') as f:
            feat_content = f.read()
        
        # Get fMRIPrep BOLD file (already in standard space)
        bold_file = self.get_fmriprep_bold(run)
        if bold_file is None:
            return False
        
        run_dir = self.analysis_dir / f"run{run}"
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Important differences from raw analysis:
        # 1. Use preprocessed (MNI-space) BOLD
        # 2. Skip registration to standard space (already done)
        # 3. Include confound regressors
        
        # FEAT output directory (within run directory)
        feat_dir = run_dir / "feat"
        feat_dir.mkdir(parents=True, exist_ok=True)
        
        # Get actual volume count from BOLD file
        n_volumes = self.get_volume_count(bold_file)
        print(f"  Volume count: {n_volumes}")
        
        replacements = {
            "OUTDIR": str(feat_dir / f"{self.subject}_{self.session}_run-{run}_fmriprep_level1.feat"),
            "INPUT_BOLD": str(bold_file),
            "HIGHRES_BRAIN": str(self.struct_brain),
            "STANDARD_BRAIN": self.standard_brain,
            "CONFOUND_FILE": str(run_dir / "confounds.txt"),
            "SEMANTIC_EVENTS": str(run_dir / "semantic_events.txt"),
            "SELF_EVENTS": str(run_dir / "self_events.txt"),
            "OTHER_EVENTS": str(run_dir / "other_events.txt"),
        }
        
        for old, new in replacements.items():
            feat_content = feat_content.replace(old, new)
        
        # Fix npts to match actual volume count (use regex to handle variations)
        import re
        # Match "set fmri(npts) <number>"
        feat_content = re.sub(r'set fmri\(npts\) \d+', f'set fmri(npts) {n_volumes}', feat_content)
        
        if str(n_volumes) in feat_content and f"set fmri(npts) {n_volumes}" in feat_content:
            print(f"  Successfully updated npts to {n_volumes}")
        else:
            print(f"  WARNING: Could not verify npts update to {n_volumes}")
        
        # Write FSF file
        fsf_file = run_dir / f"{self.subject}_{self.session}_run-{run}_fmriprep_level1.fsf"
        with open(fsf_file, 'w') as f:
            f.write(feat_content)
        
        print(f"  Created FEAT setup file: {fsf_file}")
        return fsf_file
    
    def generate_comparison_report(self):
        """Generate comparison report between raw and fMRIPrep pipelines"""
        print(f"\n{'='*60}")
        print("Comparison: Raw FSL vs fMRIPrep Preprocessing")
        print(f"{'='*60}\n")
        
        report = f"""
PIPELINE COMPARISON REPORT
========================

Subject: {self.subject}
Session: {self.session}
Analysis Date: {pd.Timestamp.now()}

RAW FSL PIPELINE (run_singlesubject_level1.py)
----------------------------------------------
Input:          Raw BOLD from rawdata/ directory
Preprocessing:  FSL FEAT (motion correction, smoothing)
Registration:   FSL to MNI152 2mm standard space
Confounds:      Motion parameters only (from FEAT)
Output Space:   MNI152 2mm

fMRIPrep PIPELINE (run_singlesubject_fmriprep_level1.py)
----------------------------------------------
Input:          BIDS-formatted raw BOLD data
Preprocessing:  fMRIPrep comprehensive pipeline:
                - HMC motion correction with FSL MCFLIRT
                - B0 unwarping with fmap correction
                - Slice timing correction
                - Coregistration to T1w and standard space
                - Smoothing (as needed)
Confounds:      Comprehensive from fMRIPrep:
                - 6 motion parameters (translation, rotation)
                - Frame-wise displacement
                - DVARS (temporal variance)
                - ICA-AROMA motion components (if available)
Output Space:   MNI152NLin6Asym 2mm (non-linear registration)

KEY DIFFERENCES
---------------
1. Registration: FSL linear vs fMRIPrep non-linear
   Impact: Better anatomical correspondence with fMRIPrep
   
2. B0 Correction: Not included in raw FSL vs included in fMRIPrep
   Impact: Reduced geometric distortion with fMRIPrep
   
3. Confound Handling: Basic motion vs comprehensive
   Impact: Better motion artifact removal with fMRIPrep
   
4. Speed: Raw FSL faster vs fMRIPrep more comprehensive

RECOMMENDATION
--------------
For publication-quality results, use fMRIPrep outputs due to:
- Non-linear registration to standard space
- B0 fieldmap correction
- Comprehensive confound handling
- BIDS compliance
- Reproducibility

For quick checks/exploratory analysis, either pipeline is acceptable.

Generated timing files and FSF configurations for both pipelines:
- Raw FSL: {self.analysis_dir.parent}
- fMRIPrep: {self.analysis_dir}

"""
        
        # Write report
        report_file = self.analysis_dir.parent / "COMPARISON_REPORT.md"
        with open(report_file, 'w') as f:
            f.write(report)
        
        print(report)
        print(f"\nReport saved to: {report_file}")
        
        return report_file
    
    def create_batch_script(self):
        """Create a batch submission script for SLURM"""
        print(f"\n--- Creating batch submission script ---")
        
        batch_script = f"""#!/bin/bash
#SBATCH --job-name=fmriprep_level1_{self.subject}
#SBATCH --time=02:00:00
#SBATCH --mem=16GB
#SBATCH --cpus-per-task=4
#SBATCH --array=1-2

# Make FSL available (native install; module not present on all nodes)
module load fsl 2>/dev/null || true
export FSLDIR="${{FSLDIR:-/projects/swglab/software/fsl/fsl-6.0.7.18}}"
export PATH="$FSLDIR/bin:$PATH"

# Set up paths
SUBJECT={self.subject}
SESSION={self.session}
ANALYSIS_DIR={self.analysis_dir}

# Get run number from SLURM array
RUN=${{SLURM_ARRAY_TASK_ID}}

# Run FEAT on fMRIPrep preprocessed data
FSF_FILE=${{ANALYSIS_DIR}}/run${{RUN}}/${{SUBJECT}}_${{SESSION}}_run-${{RUN}}_fmriprep_level1.fsf
feat ${{FSF_FILE}}

echo "Completed fMRIPrep FEAT analysis for ${{SUBJECT}} ${{SESSION}} run ${{RUN}}"
"""
        
        batch_file = self.analysis_dir / f"run_feat_fmriprep_{self.subject}_{self.session}.sh"
        with open(batch_file, 'w') as f:
            f.write(batch_script)
        
        os.chmod(batch_file, 0o755)
        print(f"  Created batch script: {batch_file}")
        return batch_file
    
    def run(self):
        """Run the full fMRIPrep-based analysis pipeline"""
        print(f"\n{'='*60}")
        print(f"Single Subject Level 1 FEAT Analysis (fMRIPrep)")
        print(f"Subject: {self.subject}")
        print(f"Session: {self.session}")
        print(f"Output: {self.analysis_dir}")
        print(f"{'='*60}\n")
        
        # Validate paths
        if not self.validate_paths():
            print("ERROR: Required paths not found. Exiting.")
            return False

        # Prepare MNI-space structural for registration
        if not self.prepare_structural():
            print("ERROR: Failed to prepare structural. Exiting.")
            return False

        # Create timing and confound files for each run
        for run in self.runs:
            if not self.create_timing_files(run):
                print(f"WARNING: Failed to create timing files for run {run}")
            if not self.create_confound_files(run):
                print(f"WARNING: Failed to create confound files for run {run}")
        
        # Create FEAT setup files
        for run in self.runs:
            self.create_feat_file(run, self.analysis_dir)
        
        # Create batch script
        self.create_batch_script()
        
        # Generate comparison report
        self.generate_comparison_report()
        
        print(f"\n{'='*60}")
        print("fMRIPrep setup complete!")
        print(f"Next steps:")
        print(f"1. Review FEAT files in: {self.analysis_dir}")
        print(f"2. Submit batch job: sbatch {self.analysis_dir}/run_feat_fmriprep_{self.subject}_{self.session}.sh")
        print(f"{'='*60}\n")
        
        return True


def main():
    parser = argparse.ArgumentParser(
        description='Generate single-subject FEAT analysis using fMRIPrep preprocessed data'
    )
    parser.add_argument('--subject', default='sub-rtbpd001', help='Subject ID')
    parser.add_argument('--session', default='ses-nf1', help='Session ID')
    parser.add_argument('--base-dir', 
                       default='/projects/swglab/data/rtBPD',
                       help='Base directory for data')
    
    args = parser.parse_args()
    
    # Create analysis object and run
    analysis = FMRIPrepLevel1(args.subject, args.session, args.base_dir)
    
    success = analysis.run()
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
