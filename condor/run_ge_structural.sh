#!/bin/bash
set -euo pipefail
cd /nethome/akolchina/gfp_project
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
raw=/data/users/akolchina/gfp_project/ge_structural_ortholog_leave_one_out_v2_seed42_46_runs
exec /nethome/akolchina/miniconda3/envs/combi/bin/python -m scripts.ge_structural.run \
  --directory "$raw" --target "$1" --condition "$2" --seed "$3"
