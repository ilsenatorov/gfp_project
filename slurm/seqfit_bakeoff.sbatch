#!/bin/bash
#SBATCH --job-name=gfp_seqfit_bakeoff
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-14
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /nethome/akolchina/miniconda3/envs/combi/bin/python -u \
    -m scripts.seqfit.bakeoff run --index "$SLURM_ARRAY_TASK_ID"
