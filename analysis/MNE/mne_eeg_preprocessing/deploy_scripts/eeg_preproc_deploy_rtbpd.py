# eeg_preproc_deploy_rtbpd.py
# Run locally: python eeg_preproc_deploy_rtbpd.py
# Deploys eeg_preproc.py to cluster for rtbpd subjects
# Submits SLURM ARRAY jobs for parallel processing
#
# Usage:
#   python eeg_preproc_deploy_rtbpd.py --task rest                     # all subjects, rest task
#   python eeg_preproc_deploy_rtbpd.py --task rest --subject sub-rtbpd003
#   python eeg_preproc_deploy_rtbpd.py --task feedback --subject sub-rtbpd002
#   python eeg_preproc_deploy_rtbpd.py --task rest --overwrite

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import run_ssh, scp_to
from config_rtbpd import EEG_PREPROC_BASE, SLURM_ACCOUNT, LOCAL_BASE, SUBJECTS, RUN_MAP

CLUSTER_PYTHON = "/home/cccbauer/.conda/envs/eeg_preproc/bin/python"
CLUSTER_SCRIPT = EEG_PREPROC_BASE + "/scripts/eeg_preproc.py"


def main():
    parser = argparse.ArgumentParser(
        description="Deploy EEG preprocessing for rtbpd subjects using SLURM array jobs"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="rest",
        choices=list(RUN_MAP.keys()),
        help=f"Task to process (default: rest). Available: {list(RUN_MAP.keys())}"
    )
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Process specific subject (default: all subjects)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs"
    )

    args = parser.parse_args()

    # ── Deploy required scripts to cluster ──────────────────────────
    print("\n📤 Deploying required scripts to cluster...")
    eeg_preproc_local = Path(__file__).parent / "eeg_preproc.py"
    eeg_preproc_cluster = EEG_PREPROC_BASE + "/scripts/eeg_preproc.py"
    
    if eeg_preproc_local.exists():
        scp_to(str(eeg_preproc_local), eeg_preproc_cluster, verbose=False)
        print(f"  ✓ eeg_preproc.py deployed")
    else:
        print(f"  ⚠️  WARNING: eeg_preproc.py not found at {eeg_preproc_local}")
        sys.exit(1)

    # Determine subjects to process
    if args.subject:
        subjects_to_process = [args.subject]
    else:
        subjects_to_process = SUBJECTS

    task = args.task
    runs = RUN_MAP.get(task, [])
    
    print(f"\n📋 Job configuration:")
    print(f"  Task: {task}")
    print(f"  Runs: {runs}")
    print(f"  Subjects: {len(subjects_to_process)} subjects")
    print(f"  Total tasks: {len(subjects_to_process) * len(runs) * 2} (250Hz + 500Hz for each)")

    # ── Create job mapping (task_id -> subject, task, run, sfreq) ──
    job_mapping = []
    for subject in subjects_to_process:
        for run in runs:
            for sfreq in ["250", "500"]:
                job_mapping.append({
                    "subject": subject,
                    "task": task,
                    "run": run,
                    "sfreq": sfreq
                })

    # Save mapping to cluster
    mapping_file = LOCAL_BASE / "scripts" / "job_mapping.json"
    with open(mapping_file, "w") as f:
        json.dump(job_mapping, f, indent=2)
    
    scp_to(str(mapping_file),
           EEG_PREPROC_BASE + "/scripts/job_mapping.json",
           verbose=False)
    print(f"  ✓ Job mapping deployed ({len(job_mapping)} tasks)")

    # ── Create Python array job wrapper script ────────────────────
    wrapper_script = LOCAL_BASE / "scripts" / "eeg_preproc_array_wrapper.py"
    wrapper_lines = [
        "#!/usr/bin/env python3",
        "\"\"\"SLURM array task wrapper - maps SLURM_ARRAY_TASK_ID to preprocessing job.\"\"\"",
        "",
        "import json",
        "import sys",
        "import os",
        "import subprocess",
        "",
        "# Get task ID (1-indexed from SLURM)",
        "task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 1))",
        "task_idx = task_id - 1  # Convert to 0-indexed",
        "",
        "# Load job mapping",
        "with open('" + EEG_PREPROC_BASE + "/scripts/job_mapping.json') as f:",
        "    job_mapping = json.load(f)",
        "",
        "if task_idx >= len(job_mapping):",
        "    print(f'ERROR: task_id {task_id} out of range (max {len(job_mapping)})')",
        "    sys.exit(1)",
        "",
        "# Get parameters for this task",
        "job_params = job_mapping[task_idx]",
        "subject = job_params['subject']",
        "task = job_params['task']",
        "run = job_params['run']",
        "sfreq = job_params['sfreq']",
        "",
        "# Build and run command",
        "cmd = [",
        f"    '{CLUSTER_PYTHON}',",
        f"    '{CLUSTER_SCRIPT}',",
        "    '--subject', subject,",
        "    '--task', task,",
        "    '--run', run,",
        "    '--sfreq', sfreq,",
        ]
    
    if args.overwrite:
        wrapper_lines.append("    '--overwrite',")
    
    wrapper_lines.extend([
        "]",
        "",
        "print(f'Task {task_id}: {subject} {task} run-{run} {sfreq}Hz')",
        "result = subprocess.run(cmd)",
        "sys.exit(result.returncode)",
    ])
    
    with open(wrapper_script, "w") as f:
        f.write("\n".join(wrapper_lines))
    
    wrapper_script.chmod(0o755)
    scp_to(str(wrapper_script),
           EEG_PREPROC_BASE + "/scripts/eeg_preproc_array_wrapper.py",
           verbose=False)
    print(f"  ✓ Python array wrapper script deployed")

    # ── Create SLURM array job script ──────────────────────────────
    n_tasks = len(job_mapping)
    sbatch_script = LOCAL_BASE / "scripts" / "eeg_preproc_array.sh"
    sbatch_lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=eeg_preproc_{task}_array",
        f"#SBATCH --output={EEG_PREPROC_BASE}/logs/eeg_preproc_{task}_%a.out",
        f"#SBATCH --error={EEG_PREPROC_BASE}/logs/eeg_preproc_{task}_%a.err",
        "#SBATCH --partition=short",
        "#SBATCH --time=08:00:00",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=32G",
        f"#SBATCH --account={SLURM_ACCOUNT}",
        f"#SBATCH --array=1-{n_tasks}",
        "",
        f"python3 {EEG_PREPROC_BASE}/scripts/eeg_preproc_array_wrapper.py",
    ]
    
    with open(sbatch_script, "w") as f:
        f.write("\n".join(sbatch_lines))
    
    sbatch_script.chmod(0o755)
    scp_to(str(sbatch_script),
           EEG_PREPROC_BASE + "/scripts/eeg_preproc_array.sh",
           verbose=False)
    print(f"  ✓ SLURM array job script deployed")

    # ── Submit SLURM array job ────────────────────────────────────
    print(f"\n🚀 Submitting SLURM array job...")
    result = run_ssh(f"sbatch {EEG_PREPROC_BASE}/scripts/eeg_preproc_array.sh")
    
    job_id = ""
    for line in result.stdout.strip().split("\n"):
        if "Submitted" in line or "array" in line.lower():
            parts = line.strip().split()
            for i, part in enumerate(parts):
                if part.isdigit() and len(part) > 6:
                    job_id = part
                    break
    
    if job_id:
        print(f"  ✅ Array job submitted: {job_id}")
        print(f"     Task range: 1-{n_tasks} ({len(subjects_to_process)} subjects × {len(runs)} runs × 2 sfreq)")
    else:
        print(f"  ⚠️  Could not extract job ID. Full output:")
        print(result.stdout)

    # ── Print monitoring instructions ──────────────────────────────
    print("\n" + "="*70)
    print("📊 DEPLOYMENT COMPLETE")
    print("="*70)
    print(f"Task: {task}")
    print(f"Subjects: {', '.join(subjects_to_process[:3])}{'...' if len(subjects_to_process) > 3 else ''}")
    print(f"Array job mapping: 1-{n_tasks} tasks")
    print(f"  {len(subjects_to_process)} subjects × {len(runs)} runs × 2 sfreq (250Hz + 500Hz)")
    print(f"Overwrite: {args.overwrite}")
    print("\n📝 Monitoring commands:")
    print(f"  Check queue:     squeue -u cccbauer")
    if job_id:
        print(f"  Watch this job:  squeue -j {job_id}")
    print(f"  Monitor logs:    ssh cccbauer@explorer.northeastern.edu")
    print(f"                   tail -f {EEG_PREPROC_BASE}/logs/eeg_preproc_{task}_*.out")
    print("\n⚠️  Note: First few tasks may show INVALID if they complete too quickly (normal)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
