#!/bin/bash
#SBATCH --job-name=singlesubj_level1
#SBATCH --time=00:30:00
#SBATCH --mem=8GB
#SBATCH --cpus-per-task=2
#SBATCH --output=/projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/job_%j.out
#SBATCH --error=/projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference/level1/job_%j.err

# Load modules if needed
module load python/3.9

# Set up environment
cd /projects/swglab/data/rtBPD/analysis/proj_clemens/from_remind/self_reference

# Run the analysis script
python3 run_singlesubject_level1.py \
    --subject sub-rtbpd001 \
    --session ses-nf \
    --base-dir /projects/swglab/data/rtBPD

echo "Analysis job completed!"
