#!/bin/bash
#SBATCH --job-name=gfp_raw_finalize
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

# Submit with --dependency=afterok:<training-array-job-id>.
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/gfp_mpl_${SLURM_JOB_ID}"
exec /nethome/akolchina/miniconda3/envs/combi/bin/python \
    -m scripts.peak_matrix_raw_extension finalize
