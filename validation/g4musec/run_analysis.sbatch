#!/bin/bash
# Comparison stage: one array task per (case, arm); arms: null + numpy, device float64, device float32.
#   sbatch -A <account> -p standard -c 1 --mem <mem> -t <time> --array=0-<3 x cases - 1> -o <log> \
#     run_analysis.sbatch WORK SIMKERNELS ANA_SIF [SIMKERNELS_2]
# With SIMKERNELS_2 (another hep-simkernels tree) each task also runs its kernel arms on that tree, named <arm>_fix.
# then: analyze.py --combine WORK/rec_*.json --output WORK/record.json
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); ANA=${3:?analysis image}; K2=${4:-}
module load apptainer
E="apptainer exec --cleanenv -B $W -B $K $ANA env PYTHONNOUSERSITE=1 PYTHONPATH=$K PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu"
cases=($($E python3 -c "import json; print(' '.join(c['case'] for c in json.load(open('$W/run/campaign.json'))['cases']))"))
i=${SLURM_ARRAY_TASK_ID:?array}; c=${cases[$((i / 3))]}; arm=$((i % 3))
case $arm in
  0) $E python3 $K/validation/g4musec/analyze.py $W/run --cases $c --arms null,numpy --output $W/rec_${c}_np.json ;;
  1) $E env HEPSIMK_DEVICE_FLOAT=float64 python3 $K/validation/g4musec/analyze.py $W/run --cases $c --arms device --output $W/rec_${c}_d64.json ;;
  2) $E env HEPSIMK_DEVICE_FLOAT=float32 python3 $K/validation/g4musec/analyze.py $W/run --cases $c --arms device --output $W/rec_${c}_d32.json ;;
esac
[ -n "$K2" ] || exit 0
K2=$(readlink -f $K2)
E2="apptainer exec --cleanenv -B $W -B $K -B $K2 $ANA env PYTHONNOUSERSITE=1 PYTHONPATH=$K2 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu"
A="python3 $K/validation/g4musec/analyze.py $W/run --cases $c --arm-suffix _fix"
case $arm in
  0) $E2 $A --arms numpy --output $W/rec_${c}_np_fix.json ;;
  1) $E2 env HEPSIMK_DEVICE_FLOAT=float64 $A --arms device --output $W/rec_${c}_d64_fix.json ;;
  2) $E2 env HEPSIMK_DEVICE_FLOAT=float32 $A --arms device --output $W/rec_${c}_d32_fix.json ;;
esac
