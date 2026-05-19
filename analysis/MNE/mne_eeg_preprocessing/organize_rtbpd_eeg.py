#!/usr/bin/env python3
"""
organize_rtbpd_eeg.py
Organize rtBPD EDF files from /projects/swglab/data/rtBPD/analysis/eeg/export
into BIDS format: /projects/swglab/data/rtBPD/rawdata_eeg

File naming:
  Input:  sub-rtbpd002_ses-nf2_task-feedback_run-03_Segment 1.edf
  Output: sub-rtbpd002_ses-nf2_task-feedback_run-03_desc-bvaAC1kHz_eeg.edf

Directory structure:
  /projects/swglab/data/rtBPD/rawdata_eeg/
  ├── sub-rtbpd002/
  │   ├── ses-nf/
  │   │   └── eeg/
  │   │       └── sub-rtbpd002_ses-nf_task-feedback_run-01_desc-bvaAC1kHz_eeg.edf
  │   └── ses-nf2/
  │       └── eeg/
  │           └── sub-rtbpd002_ses-nf2_task-feedback_run-03_desc-bvaAC1kHz_eeg.edf
  ...

Usage:
  python organize_rtbpd_eeg.py --dry-run          # Preview changes
  python organize_rtbpd_eeg.py --execute          # Actually organize files
"""

import os
import sys
import re
import shutil
from pathlib import Path
import argparse

# Paths
EXPORT_DIR = Path("/projects/swglab/data/rtBPD/analysis/eeg/export")
RAWDATA_EEG_DIR = Path("/projects/swglab/data/rtBPD/rawdata_eeg")

def parse_filename(filename):
    """
    Parse filename to extract subject, session, task, run.
    
    Input: sub-rtbpd002_ses-nf2_task-feedback_run-03_Segment 1.edf
    Output: {
        'subject': 'sub-rtbpd002',
        'session': 'ses-nf2',
        'task': 'feedback',
        'run': '03',
        'new_filename': 'sub-rtbpd002_ses-nf2_task-feedback_run-03_desc-bvaAC1kHz_eeg.edf'
    }
    """
    # Match BIDS pattern: sub-{label}_ses-{label}_task-{label}_run-{label}_*.edf
    match = re.match(
        r'(sub-[^_]+)_+(ses-[^_]+)_+task[_-]([^_]+)_+run[_-](\d+).*\.edf$',
        filename,
        re.IGNORECASE
    )
    
    if not match:
        return None
    
    subject = match.group(1)
    session = match.group(2)
    task = match.group(3)
    run = match.group(4)  # Extract run number as string
    run = str(int(run)).zfill(2)  # Convert to int then back to string with zero-padding
    
    # Normalize task name (remove duplicates, standardize)
    task = task.replace('_', '')
    
    new_filename = f"{subject}_{session}_task-{task}_run-{run}_desc-bvaAC1kHz_eeg.edf"
    
    return {
        'subject': subject,
        'session': session,
        'task': task,
        'run': run,
        'new_filename': new_filename
    }


def organize_files(dry_run=True):
    """Organize files into BIDS structure."""
    
    if not EXPORT_DIR.exists():
        print(f"❌ Export directory not found: {EXPORT_DIR}")
        return False
    
    print(f"📂 Source: {EXPORT_DIR}")
    print(f"📂 Target: {RAWDATA_EEG_DIR}")
    print()
    
    # Get all EDF files
    edf_files = sorted([f for f in EXPORT_DIR.iterdir() if f.suffix.lower() == '.edf'])
    print(f"Found {len(edf_files)} EDF files")
    
    if not edf_files:
        print("⚠️  No EDF files found in export directory")
        return False
    
    # Parse and organize
    operations = []
    for edf_file in edf_files:
        parsed = parse_filename(edf_file.name)
        if not parsed:
            print(f"⚠️  Could not parse: {edf_file.name}")
            continue
        
        # Construct target path
        target_dir = (RAWDATA_EEG_DIR / 
                      parsed['subject'] / 
                      parsed['session'] / 
                      'eeg')
        target_path = target_dir / parsed['new_filename']
        
        operations.append({
            'src': edf_file,
            'dst': target_path,
            'src_name': edf_file.name,
            'dst_name': parsed['new_filename'],
            'target_dir': target_dir
        })
    
    if not operations:
        print("❌ No files could be parsed")
        return False
    
    # Print plan
    print(f"\n📋 Organization plan ({len(operations)} files):\n")
    
    for op in operations:
        print(f"  {op['src_name']}")
        print(f"  └─> {op['dst'].relative_to(RAWDATA_EEG_DIR)}")
    
    if dry_run:
        print(f"\n🔄 DRY RUN: No files were moved")
        print(f"✓ Run with --execute to organize files")
        return True
    
    # Execute moves
    print(f"\n✏️  Organizing files...\n")
    success_count = 0
    
    for op in operations:
        try:
            # Create directory
            op['target_dir'].mkdir(parents=True, exist_ok=True)
            
            # Move file
            shutil.move(str(op['src']), str(op['dst']))
            print(f"✓ {op['dst_name']}")
            success_count += 1
        except Exception as e:
            print(f"✗ {op['dst_name']}: {e}")
    
    print(f"\n✅ Successfully organized {success_count}/{len(operations)} files")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Organize rtBPD EDF files into BIDS format"
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        default=True,
        help='Preview changes without moving files (default: True)'
    )
    parser.add_argument(
        '--execute',
        action='store_true',
        help='Actually move files (default: dry-run only)'
    )
    
    args = parser.parse_args()
    
    if args.execute:
        args.dry_run = False
    
    organize_files(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
