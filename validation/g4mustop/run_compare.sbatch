#!/bin/bash
# Kernel arms and the comparison: NumPy float64, JAX float64 and JAX float32 draws, then compare.py compare.
#   sbatch -A <account> -p standard -c 1 --mem 16G -t 1:00:00 -o <log> run_compare.sbatch RUN SIMKERNELS PY_SIF
set -euo pipefail
W=$(readlink -f ${1:?run}); K=$(readlink -f ${2:?hep-simkernels}); PY=${3:?python image with jax, scipy, pandas}
module load apptainer
C="apptainer exec --cleanenv -B $W -B $K --env PYTHONPATH=$K,JAX_PLATFORMS=cpu,XLA_PYTHON_CLIENT_PREALLOCATE=false $PY python3 $K/validation/g4mustop/compare.py"
$C draw $W --arm numpy
apptainer exec --cleanenv -B $W -B $K --env PYTHONPATH=$K,JAX_PLATFORMS=cpu,HEPSIMK_DEVICE_FLOAT=float64 $PY \
  python3 $K/validation/g4mustop/compare.py draw $W --arm jax
apptainer exec --cleanenv -B $W -B $K --env PYTHONPATH=$K,JAX_PLATFORMS=cpu,HEPSIMK_DEVICE_FLOAT=float32 $PY \
  python3 $K/validation/g4mustop/compare.py draw $W --arm jax
$C compare $W
