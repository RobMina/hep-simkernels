#!/bin/bash
# Comparison stage: one array task per case; each runs the null and NumPy arms and the device arm in float64 and in
# float32 (one process per device float). Task 0 also runs the deterministic checks: parity of field=None against main
# (MAIN, a hep-simkernels tree at main) and the vacuum check, in both floats.
#   sbatch -A <account> -p standard -c 2 --mem 8G -t <time> --array=0-11 -o <log> \
#     run_analysis.sbatch WORK SIMKERNELS ANA_SIF MAIN RUN
# then: analyze.py --combine WORK/out/*.json --output-dir <dir>   -> record_float64.json, record_float32.json
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); ANA=${3:?analysis image}
M=$(readlink -f ${4:?main tree}); R=$W/${5:?run}
module load apptainer
mkdir -p $W/out
B="apptainer exec --cleanenv -B $W -B $K -B $M $ANA env PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu"
E="$B PYTHONPATH=$K"
cases=($($E python3 -c "import json; print(' '.join(c['case'] for c in json.load(open('$R/campaign.json'))['cases']))"))
i=${SLURM_ARRAY_TASK_ID:?array}; c=${cases[$i]}
A="python3 $K/validation/g4fieldslab/analyze.py $R --cases $c"
date
$E $A --arms null,numpy --output $W/out/rec_${c}_np.json
$E env HEPSIMK_DEVICE_FLOAT=float64 $A --arms device --output $W/out/rec_${c}_d64.json
$E env HEPSIMK_DEVICE_FLOAT=float32 $A --arms device --output $W/out/rec_${c}_d32.json
date
[ "$i" = 0 ] || exit 0
P=$K/validation/g4fieldslab/parity.py
for f in float64 float32; do
  $B PYTHONPATH=$M HEPSIMK_DEVICE_FLOAT=$f python3 $P --hash $W/out/hash_main_$f.tmp
  $E HEPSIMK_DEVICE_FLOAT=$f python3 $P --hash $W/out/hash_branch_$f.tmp
  $E python3 $P --compare $W/out/hash_main_$f.tmp $W/out/hash_branch_$f.tmp --output $W/out/parity_$f.json || true
  $E HEPSIMK_DEVICE_FLOAT=$f python3 $K/validation/g4fieldslab/analyze.py --vacuum --output $W/out/vacuum_$f.json
done
date
