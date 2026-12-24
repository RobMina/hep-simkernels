#!/bin/bash
# Comparison stage: one single-core array task per (case, arm): arm 0 the null and the NumPy arms (rule, cut, default), 1
# the device rule arm in float64, 2 in float32. The task after the last case runs the parity check of field=None against
# main (MAIN, a hep-simkernels tree at the main commit criteria.json names) in both device floats.
#   sbatch -A <account> -p <partition> -c 1 --mem 8G -t <time> --array=0-<3 x cases> -o <log> \
#     run_analysis.sbatch WORK SIMKERNELS ANA_SIF MAIN RUN
# then: straight.py --combine WORK/out/*.json --output record.json
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); ANA=${3:?analysis image}
M=$(readlink -f ${4:?main tree}); R=$W/${5:?run}
command -v apptainer >/dev/null || module load apptainer
mkdir -p $W/out
B="apptainer exec --cleanenv -B $W -B $K -B $M $ANA env PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu"
E="$B PYTHONPATH=$K"
cases=($($E python3 -c "import json; print(' '.join(c['case'] for c in json.load(open('$R/campaign.json'))['cases']))"))
i=${SLURM_ARRAY_TASK_ID:?array}
date
if [ "$i" -lt $((3 * ${#cases[@]})) ]; then
  c=${cases[$((i / 3))]}
  A="python3 $K/validation/g4straightslab/straight.py $R --cases $c"
  case $((i % 3)) in
    0) $E $A --arms null,numpy --output $W/out/rec_${c}_np.json ;;
    1) $E HEPSIMK_DEVICE_FLOAT=float64 $A --arms device --output $W/out/rec_${c}_d64.json ;;
    2) $E HEPSIMK_DEVICE_FLOAT=float32 $A --arms device --output $W/out/rec_${c}_d32.json ;;
  esac
else
  P=$K/validation/g4fieldslab/parity.py
  for f in float64 float32; do
    $B PYTHONPATH=$M HEPSIMK_DEVICE_FLOAT=$f python3 $P --hash $W/out/hash_main_$f.tmp --rev $(git -C $M rev-parse HEAD)
    $E HEPSIMK_DEVICE_FLOAT=$f python3 $P --hash $W/out/hash_branch_$f.tmp --rev $(git -C $K rev-parse HEAD)
    $E python3 $P --compare $W/out/hash_main_$f.tmp $W/out/hash_branch_$f.tmp --output $W/out/parity_$f.json || true
  done
fi
date
