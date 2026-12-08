#!/bin/bash
#SBATCH --job-name=gfp_raw_extension
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=0-49%20

# Existing MLP pipeline runs on CPU; no GPU allocation is needed.
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/gfp_mpl_${SLURM_JOB_ID}"
exec /nethome/akolchina/miniconda3/envs/combi/bin/python \
    -m scripts.peak_matrix_raw_extension run --index "$SLURM_ARRAY_TASK_ID"
