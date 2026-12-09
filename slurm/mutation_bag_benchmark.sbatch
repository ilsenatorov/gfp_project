#!/bin/bash
#SBATCH --job-name=gfp_mutation_bags
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --constraint=vram32g
#SBATCH --array=0-17
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /nethome/akolchina/miniconda3/envs/combi/bin/python -u -m scripts.mutation_bag_benchmark run --index "$SLURM_ARRAY_TASK_ID"
