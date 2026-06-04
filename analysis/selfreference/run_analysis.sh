#!/bin/bash
# Run single-subject FEAT analysis for self-reference task

# Configuration
SUBJECT=${1:-sub-rtbpd001}
SESSION=${2:-ses-nf}
BASE_DIR=/projects/swglab/data/rtBPD

# Run Python analysis script
python3 $(dirname $0)/run_singlesubject_level1.py \
    --subject $SUBJECT \
    --session $SESSION \
    --base-dir $BASE_DIR

echo "Analysis setup complete!"
