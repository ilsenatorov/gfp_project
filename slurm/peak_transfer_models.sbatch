#!/bin/bash
#SBATCH --job-name=gfp_transfer_cnn
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --constraint=vram32g
#SBATCH --array=0-17%4
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=/data/users/akolchina/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec /nethome/akolchina/miniconda3/envs/combi/bin/python -u \
    -m scripts.peak_transfer_models run --model "$1" --index "$SLURM_ARRAY_TASK_ID"
