#!/bin/bash
# Build mudedx in a Geant4 11.3.2 image, dump the reference for the materials of criteria.json on the energies.py grid
# (QGSP_BERT), then compare in an analysis image (hep-simkernels with JAX).
#   sbatch -A <account> -p <partition> -c 1 --mem 8G -t <time> -o <log> run.sbatch WORK SIMKERNELS G4_SIF ANA_SIF [DUNE]
# Output: WORK/mudedx.json (the reference, committed as validation/g4mudedx/mudedx.json) and WORK/record.json.
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); G4=${3:?geant4 image}; ANA=${4:?analysis image}
DUNE=${5:-}
H=$K/validation/g4mudedx
module load apptainer
mkdir -p $W
echo "hep-simkernels $(git -C $K log -1 --format=%h 2>/dev/null || echo copy)"; date
E="apptainer exec --cleanenv -B $W -B $K $ANA env PYTHONNOUSERSITE=1 PYTHONPATH=$K PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu"
$E python3 $H/energies.py > $W/energies.txt
mats=$($E python3 -c "import json; print(' '.join(json.load(open('$H/criteria.json'))['materials']))")
if [ ! -x $W/build/mudedx ]; then
  apptainer exec --cleanenv -B $W -B $K $G4 bash -c "cmake -S $H -B $W/build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/conda > $W/build.log 2>&1 && cmake --build $W/build >> $W/build.log 2>&1" \
    || { tail -40 $W/build.log; exit 1; }
fi
apptainer exec --cleanenv -B $W --pwd $W $G4 $W/build/mudedx QGSP_BERT $W/energies.txt $W/mudedx.json $mats \
  > $W/mudedx.log 2>&1 || { tail -40 $W/mudedx.log; exit 1; }
$E python3 $H/compare.py $W/mudedx.json --output $W/record.json ${DUNE:+--dune $DUNE} || echo "compare: criteria failed"
date
