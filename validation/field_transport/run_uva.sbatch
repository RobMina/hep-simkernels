#!/bin/bash
# Device field transport benchmark (validation/field_transport), both device floats. CPU JAX by default; on a GPU
# allocation pass --gres and PLAT=cuda (the record names the device).
#SBATCH -J simk-field
#SBATCH -p standard
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:45:00
# usage: sbatch -A <account> -o <log> run_uva.sbatch <hep-simkernels checkout> <hep-simlib checkout> <image.sif>
set -uo pipefail
K=${1:?hep-simkernels}; L=${2:?hep-simlib}; SIF=${3:?image}
NV=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && NV=--nv
TAG=${TAG:-cpu}
module load apptainer
cd "$K"
rc=0
for dt in ${DTYPES:-float64 float32}; do
  apptainer exec $NV "$SIF" env PYTHONPATH="$K:$L" HEPSIMK_DEVICE_FLOAT=$dt JAX_PLATFORMS=${PLAT:-cpu} \
    XLA_PYTHON_CLIENT_PREALLOCATE=false python3 validation/field_transport/compare.py \
    --out "validation/field_transport/record_${TAG}_$dt.json" || rc=1   # a failed criterion still runs the other float
done
apptainer exec "$SIF" env PYTHONPATH="$K:$L" python3 validation/field_transport/compare.py \
  --report validation/field_transport/record_${TAG}_float64.json validation/field_transport/record_${TAG}_float32.json
exit $rc
