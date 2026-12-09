#!/bin/bash
#SBATCH --job-name=gfp_transfer_esm_features
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --constraint=vram32g
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME=/data/users/akolchina/hf
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec /nethome/akolchina/miniconda3/envs/combi/bin/python -u \
    -m scripts.peak_transfer_models embed
