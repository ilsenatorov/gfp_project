#!/bin/bash
#SBATCH --job-name=gfp_seqfit_bakeoff_report
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/gfp_mpl
exec /nethome/akolchina/miniconda3/envs/combi/bin/python -u \
    -m scripts.seqfit.bakeoff finalize
