#!/bin/bash
#SBATCH --job-name=gfp_transfer_models_report
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/gfp_mpl_${SLURM_JOB_ID}"
exec /nethome/akolchina/miniconda3/envs/combi/bin/python -u \
    -m scripts.peak_transfer_models finalize
