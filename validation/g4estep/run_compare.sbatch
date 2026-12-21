#!/bin/bash
# estep arm and the comparison: estep (NumPy float64) on the same sources, then compare.py compare.
#   sbatch -A <account> -p standard -c <cores> --mem <mem> -t <time> -o <log> run_compare.sbatch RUN SIMKERNELS PY_SIF [N]
set -euo pipefail
W=$(readlink -f ${1:?run}); K=$(readlink -f ${2:?hep-simkernels}); PY=${3:?python image with numpy, scipy, pandas}
N=${4:-100000}
module load apptainer
C="apptainer exec --cleanenv -B $W -B $K --env PYTHONPATH=$K,JAX_PLATFORMS=cpu $PY python3 $K/validation/g4estep/compare.py"
/usr/bin/time -f "TIME draw %e s %M kB" $C draw $W --n $N --workers ${SLURM_CPUS_PER_TASK:-1}
$C compare $W
