#!/bin/bash
# Kernel stage: the NumPy and device arms against the Geant4 output (compare.py), CPU JAX in the fastsim image.
#   sbatch -A <account> -p standard -c 1 --mem 8G -t 2:00:00 -o <log> run_compare.sbatch WORK SIMKERNELS PYLIBS SIF
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); P=$(readlink -f ${3:?dir with hep-simlib, hep-simbench}); SIF=${4:?image}
module load apptainer
echo "hep-simkernels $(git -C $K log -1 --format=%h) node $(hostname)"; date
apptainer exec --cleanenv -B $W -B $K -B $P $SIF env PYTHONPATH=$K:$P/hep-simlib:$P/hep-simbench PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu HEPSIMK_DEVICE_FLOAT=float64 \
  python3 $K/validation/g4brem/compare.py $W --criteria $K/validation/g4brem/criteria.json --out $W/record.json
date
