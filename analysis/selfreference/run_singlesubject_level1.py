#!/usr/bin/env python3
"""
Single Subject Level 1 FEAT Analysis for Self-Reference Task
Generates FSL FEAT setup files and timing files from BIDS events data

Usage:
    python run_singlesubject_level1.py --subject sub-rtbpd001 --session ses-nf
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import json
import subprocess

class SelfRefLevel1:
    def __init__(self, subject, session, base_dir):
        """Initialize analysis parameters"""
        self.subject = subject
        self.session = session
        self.base_dir = Path(base_dir)
        
        # Extract numeric subject code (e.g., "001" from "sub-rtbpd001")
        numeric_code = subject.split('-')[1][5:]  # "rtbpd001" -> "001"
        subject_code = f"rtBPD{numeric_code}"  # "rtBPD001"
        
        # Data paths
        self.rawdata_dir = self.base_dir / "rawdata" / subject / session / "func"
        self.sourcedata_dir = self.base_dir / "sourcedata" / "task_outputs" / subject_code
        self.analysis_dir = self.base_dir / "analysis" / "proj_clemens" / "from_remind" / "self_reference" / "level1" / "raw"
        self.template_fsf = self.base_dir / "analysis" / "proj_clemens" / "from_remind" / "self_reference" / "template_level1_raw.fsf"

        # Structural T1 (acquired in the localizer session) for BOLD->T1->MNI registration
        self.anat_dir = self.base_dir / "rawdata" / subject / "ses-loc" / "anat"
        self.t1_file = self.anat_dir / f"{subject}_ses-loc_T1w.nii.gz"
        self.struct_brain = self.analysis_dir / "anat" / f"{subject}_ses-loc_T1w_brain.nii.gz"

        # FSL standard-space brain template
        self.fsldir = os.environ.get("FSLDIR", "/projects/swglab/software/fsl/fsl-6.0.7.18")
        self.standard_brain = f"{self.fsldir}/data/standard/MNI152_T1_2mm_brain"

        # Runs and EVs
        self.runs = [1, 2]
        self.tr = 1.2  # TR in seconds (from template)
        self.n_volumes = 324  # Total volumes per run (from template)
        
        # Event types and conditions
        self.ev_names = ["semantic", "self", "other"]
        
    def validate_paths(self):
        """Validate that all required paths exist"""
        required_paths = [
            self.rawdata_dir,
            self.sourcedata_dir,
            self.template_fsf,
            self.t1_file
        ]

        for path in required_paths:
            if not path.exists():
                print(f"ERROR: Path does not exist: {path}")
                return False
        return True

    def prepare_structural(self):
        """Brain-extract the T1 once for use as the FEAT highres structural."""
        print(f"\n--- Preparing structural (BET) ---")
        self.struct_brain.parent.mkdir(parents=True, exist_ok=True)

        if self.struct_brain.exists():
            print(f"  Using existing brain-extracted T1: {self.struct_brain}")
            return True

        print(f"  Running BET on {self.t1_file}")
        result = subprocess.run(
            ['bet', str(self.t1_file), str(self.struct_brain), '-R', '-f', '0.3'],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print(f"ERROR: BET failed: {result.stderr}")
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
        print(f"  Columns: {df.columns.tolist()}")
        print(f"  Block types: {df['block_type'].unique()}")
        print(f"  Trial types: {df['trial_type'].unique()}")
        
        return df
    
    def extract_word_events(self, events_df):
        """Extract word presentation events (positive/negative) grouped by block type"""
        # Filter to only word presentation events (positive/negative trial_type)
        word_events = events_df[events_df['trial_type'].isin(['positive', 'negative'])].copy()
        
        # Group by block_type
        semantic_events = word_events[word_events['block_type'] == 'semantic'].copy()
        self_events = word_events[word_events['block_type'] == 'self'].copy()
        other_events = word_events[word_events['block_type'] == 'other'].copy()

        return semantic_events, self_events, other_events
    
    def create_timing_files(self, run):
        """Create FSL 3-column timing files for each EV"""
        print(f"\n--- Creating timing files for run {run} ---")
        
        events_df = self.load_events(run)
        if events_df is None:
            return False
        
        semantic_events, self_events, other_events = self.extract_word_events(events_df)

        # Create run-specific analysis directory
        run_dir = self.analysis_dir / f"run{run}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Write timing files in 3-column format (onset, duration, event_type)
        # For semantic condition (semantic block_type)
        if len(semantic_events) > 0:
            semantic_file = run_dir / "semantic_events.txt"
            semantic_timing = semantic_events[['onset', 'duration']].astype(float).values
            semantic_timing = np.column_stack([semantic_timing, np.ones(len(semantic_timing))])
            np.savetxt(semantic_file, semantic_timing, fmt='%.4f', delimiter=' ')
            print(f"  Created {semantic_file} with {len(semantic_events)} events")

        # For self condition (self block_type)
        if len(self_events) > 0:
            self_file = run_dir / "self_events.txt"
            self_timing = self_events[['onset', 'duration']].astype(float).values
            self_timing = np.column_stack([self_timing, np.ones(len(self_timing))])
            np.savetxt(self_file, self_timing, fmt='%.4f', delimiter=' ')
            print(f"  Created {self_file} with {len(self_events)} events")

        # For other condition (other block_type)
        if len(other_events) > 0:
            other_file = run_dir / "other_events.txt"
            other_timing = other_events[['onset', 'duration']].astype(float).values
            other_timing = np.column_stack([other_timing, np.ones(len(other_timing))])
            np.savetxt(other_file, other_timing, fmt='%.4f', delimiter=' ')
            print(f"  Created {other_file} with {len(other_events)} events")
        
        return True
    
    def get_bold_info(self, run):
        """Get BOLD metadata from JSON"""
        json_file = self.rawdata_dir / f"{self.subject}_{self.session}_task-selfref_run-{run:02d}_bold.json"
        
        if json_file.exists():
            with open(json_file, 'r') as f:
                metadata = json.load(f)
            return metadata
        return {}
    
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
        """Create FSL FEAT setup file (.fsf) for this run"""
        print(f"\n--- Creating FEAT setup file for run {run} ---")
        
        # Read template
        with open(self.template_fsf, 'r') as f:
            feat_content = f.read()
        
        # Get BOLD file path
        bold_file = self.rawdata_dir / f"{self.subject}_{self.session}_task-selfref_run-{run:02d}_bold.nii.gz"
        
        # Create run-specific directories
        run_dir = self.analysis_dir / f"run{run}"
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # FEAT output directory (within run directory)
        feat_dir = run_dir / "feat"
        feat_dir.mkdir(parents=True, exist_ok=True)
        
        # Get actual volume count from BOLD file
        n_volumes = self.get_volume_count(bold_file)
        print(f"  Volume count: {n_volumes}")
        
        replacements = {
            "OUTDIR": str(feat_dir / f"{self.subject}_{self.session}_run-{run}_level1.feat"),
            "INPUT_BOLD": str(bold_file),
            "HIGHRES_BRAIN": str(self.struct_brain),
            "STANDARD_BRAIN": self.standard_brain,
            "CONFOUND_FILE": "",  # Motion handled by FEAT MCFLIRT (motionevs)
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
        fsf_file = run_dir / f"{self.subject}_{self.session}_run-{run}_level1.fsf"
        with open(fsf_file, 'w') as f:
            f.write(feat_content)
        
        print(f"  Created FEAT setup file: {fsf_file}")
        return fsf_file
    
    def create_batch_script(self):
        """Create a batch submission script for SLURM"""
        print(f"\n--- Creating batch submission script ---")
        
        batch_script = f"""#!/bin/bash
#SBATCH --job-name=fmri_level1_{self.subject}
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

# Run FEAT
FSF_FILE=${{ANALYSIS_DIR}}/run${{RUN}}/${{SUBJECT}}_${{SESSION}}_run-${{RUN}}_level1.fsf
feat ${{FSF_FILE}}

echo "Completed FEAT analysis for ${{SUBJECT}} ${{SESSION}} run ${{RUN}}"
"""
        
        batch_file = self.analysis_dir / f"run_feat_{self.subject}_{self.session}.sh"
        with open(batch_file, 'w') as f:
            f.write(batch_script)
        
        os.chmod(batch_file, 0o755)
        print(f"  Created batch script: {batch_file}")
        return batch_file
    
    def run(self):
        """Run the full analysis pipeline"""
        print(f"\n{'='*60}")
        print(f"Single Subject Level 1 FEAT Analysis")
        print(f"Subject: {self.subject}")
        print(f"Session: {self.session}")
        print(f"Output: {self.analysis_dir}")
        print(f"{'='*60}\n")
        
        # Validate paths
        if not self.validate_paths():
            print("ERROR: Required paths not found. Exiting.")
            return False

        # Brain-extract structural for registration
        if not self.prepare_structural():
            print("ERROR: Failed to prepare structural. Exiting.")
            return False

        # Create timing files for each run
        for run in self.runs:
            if not self.create_timing_files(run):
                print(f"WARNING: Failed to create timing files for run {run}")
        
        # Create FEAT setup files
        for run in self.runs:
            self.create_feat_file(run, self.analysis_dir)
        
        # Create batch script
        self.create_batch_script()
        
        print(f"\n{'='*60}")
        print("Setup complete! Next steps:")
        print(f"1. Review FEAT files in: {self.analysis_dir}")
        print(f"2. Submit batch job: sbatch {self.analysis_dir}/run_feat_{self.subject}_{self.session}.sh")
        print(f"   OR run manually: feat <fsf_file>")
        print(f"{'='*60}\n")
        
        return True


def main():
    parser = argparse.ArgumentParser(
        description='Generate single-subject FEAT analysis setup for self-reference task'
    )
    parser.add_argument('--subject', default='sub-rtbpd001', help='Subject ID')
    parser.add_argument('--session', default='ses-nf', help='Session ID')
    parser.add_argument('--base-dir', 
                       default='/projects/swglab/data/rtBPD',
                       help='Base directory for data')
    
    args = parser.parse_args()
    
    # Create analysis object and run
    analysis = SelfRefLevel1(args.subject, args.session, args.base_dir)
    
    success = analysis.run()
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
