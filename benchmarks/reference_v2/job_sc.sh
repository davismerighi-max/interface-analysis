#!/bin/bash
#SBATCH --job-name=sc_refbench
#SBATCH --account=leepstruct
#SBATCH --partition=basic
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# Shape complementarity for the expanded InterACCT reference benchmark.
# Before submitting: unzip sc_bundle.zip, cd into the sc_bundle folder, and set REPO to your
# clone of interface-analysis (it needs biopython, numpy, scipy). Re-submitting resumes: rows
# already in sc_results.csv are skipped.
set -euo pipefail
REPO=${REPO:-$HOME/interface-analysis}
cd "$SLURM_SUBMIT_DIR"
python3 sc_job.py "$REPO" "$SLURM_CPUS_PER_TASK" > sc_job.log 2>&1
sha256sum sc_results.csv > sc_results.sha256
