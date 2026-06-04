#!/usr/bin/env python3
"""
Single Subject Level 2 (higher-level) FEAT Analysis for Self-Reference Task

Combines the two task runs within a subject using a fixed-effects model.
Works for either the raw FSL pipeline or the fMRIPrep pipeline; both now
produce first-level .feat directories that contain a reg/ directory, which
FEAT requires for higher-level analysis.

Usage:
    python run_singlesubject_level2.py --subject sub-rtbpd001 --session ses-nf1 --pipeline fmriprep
    python run_singlesubject_level2.py --subject sub-rtbpd001 --session ses-nf1 --pipeline raw
    python run_singlesubject_level2.py --subject sub-rtbpd001 --session ses-nf1 --pipeline both
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


class SelfRefLevel2:
    # Per-pipeline first-level .feat naming
    PIPELINES = {
        "fmriprep": "{subject}_{session}_run-{run}_fmriprep_level1.feat",
        "raw": "{subject}_{session}_run-{run}_level1.feat",
    }

    def __init__(self, subject, session, base_dir, pipeline):
        self.subject = subject
        self.session = session
        self.pipeline = pipeline
        self.base_dir = Path(base_dir)

        self.selfref_dir = self.base_dir / "analysis" / "proj_clemens" / "from_remind" / "self_reference"
        self.level1_dir = self.selfref_dir / "level1" / pipeline
        self.level2_dir = self.selfref_dir / "level2" / pipeline / subject
        self.template_fsf = self.selfref_dir / "template_level2.fsf"

        self.runs = [1, 2]

        self.fsldir = os.environ.get("FSLDIR", "/projects/swglab/software/fsl/fsl-6.0.7.18")
        self.standard_brain = f"{self.fsldir}/data/standard/MNI152_T1_2mm_brain"

    def feat_dir(self, run):
        """Path to a first-level .feat directory for a given run."""
        name = self.PIPELINES[self.pipeline].format(
            subject=self.subject, session=self.session, run=run
        )
        return self.level1_dir / f"run{run}" / "feat" / name

    def validate(self):
        if not self.template_fsf.exists():
            print(f"ERROR: L2 template not found: {self.template_fsf}")
            return False

        ok = True
        for run in self.runs:
            fdir = self.feat_dir(run)
            if not fdir.exists():
                print(f"ERROR: Level-1 FEAT dir not found: {fdir}")
                ok = False
                continue
            if not (fdir / "reg").exists():
                print(f"ERROR: No reg/ directory in {fdir}")
                print("       Re-run Level 1 with registration enabled first.")
                ok = False
            if not (fdir / "stats" / "cope1.nii.gz").exists():
                print(f"ERROR: No stats/cope1.nii.gz in {fdir} (Level 1 incomplete)")
                ok = False
        return ok

    def create_feat_file(self):
        print(f"\n--- Creating Level 2 FEAT setup file ({self.pipeline}) ---")

        with open(self.template_fsf, 'r') as f:
            content = f.read()

        self.level2_dir.mkdir(parents=True, exist_ok=True)
        out_prefix = self.level2_dir / f"{self.subject}_{self.session}"  # FEAT appends .gfeat

        replacements = {
            "L2_OUTDIR": str(out_prefix),
            "FEATDIR1": str(self.feat_dir(1)),
            "FEATDIR2": str(self.feat_dir(2)),
            "STANDARD_BRAIN": self.standard_brain,
        }
        for old, new in replacements.items():
            content = content.replace(old, new)

        fsf_file = self.level2_dir / f"{self.subject}_{self.session}_level2.fsf"
        with open(fsf_file, 'w') as f:
            f.write(content)
        print(f"  Created: {fsf_file}")
        print(f"  Output will be: {out_prefix}.gfeat")
        return fsf_file

    def run_feat(self, fsf_file):
        print(f"\n--- Running FEAT (Level 2, {self.pipeline}) ---")
        result = subprocess.run(['feat', str(fsf_file)])
        if result.returncode != 0:
            print(f"ERROR: feat exited with code {result.returncode}")
            return False
        print(f"  Level 2 FEAT complete: {self.level2_dir}/{self.subject}_{self.session}.gfeat")
        return True

    def run(self, execute=True):
        print(f"\n{'='*60}")
        print(f"Single Subject Level 2 FEAT Analysis ({self.pipeline})")
        print(f"Subject: {self.subject}   Session: {self.session}")
        print(f"{'='*60}")

        if not self.validate():
            print("ERROR: Validation failed. Exiting.")
            return False

        fsf_file = self.create_feat_file()

        if execute:
            return self.run_feat(fsf_file)

        print(f"\nTo run manually: feat {fsf_file}")
        return True


def main():
    parser = argparse.ArgumentParser(
        description='Generate/run single-subject Level 2 (fixed-effects) FEAT analysis'
    )
    parser.add_argument('--subject', default='sub-rtbpd001', help='Subject ID')
    parser.add_argument('--session', default='ses-nf1', help='Session ID')
    parser.add_argument('--pipeline', default='both',
                        choices=['fmriprep', 'raw', 'both'],
                        help='Which first-level pipeline to combine')
    parser.add_argument('--base-dir', default='/projects/swglab/data/rtBPD',
                        help='Base directory for data')
    parser.add_argument('--no-run', action='store_true',
                        help='Only generate the .fsf files, do not run FEAT')

    args = parser.parse_args()

    pipelines = ['fmriprep', 'raw'] if args.pipeline == 'both' else [args.pipeline]

    all_ok = True
    for pipeline in pipelines:
        analysis = SelfRefLevel2(args.subject, args.session, args.base_dir, pipeline)
        if not analysis.run(execute=not args.no_run):
            all_ok = False

    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
