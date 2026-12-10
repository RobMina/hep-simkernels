#!/bin/bash
# Stepping transport benchmark (validation/step_transport), both device floats. CPU JAX by default; on a GPU
# allocation pass --gres and PLAT=cuda (the record names the device).
#SBATCH -J simk-step
#SBATCH -p standard
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
# usage: sbatch -A <account> -o <log> run_uva.sbatch <hep-simkernels checkout> <hep-simlib checkout> <image.sif>
set -euo pipefail
K=${1:?hep-simkernels}; L=${2:?hep-simlib}; SIF=${3:?image}
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV=--nv
TAG=${TAG:-cpu}
module load apptainer
cd "$K"
for dt in float64 float32; do
  apptainer exec $NV "$SIF" env PYTHONPATH="$K:$L" HEPSIMK_DEVICE_FLOAT=$dt JAX_PLATFORMS=${PLAT:-cpu} \
    XLA_PYTHON_CLIENT_PREALLOCATE=false python3 validation/step_transport/compare.py \
    --out "validation/step_transport/record_${TAG}_$dt.json"
done
apptainer exec "$SIF" env PYTHONPATH="$K:$L" python3 validation/step_transport/compare.py \
  --report validation/step_transport/record_${TAG}_float64.json validation/step_transport/record_${TAG}_float32.json
