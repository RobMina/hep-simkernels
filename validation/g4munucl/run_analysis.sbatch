#!/bin/bash
# muonNuclear libraries and held-out comparison (CPU JAX in the analysis image).
#   sbatch -A <account> -p standard -c <cores> --mem <mem> -t <time> -o <log> run_analysis.sbatch WORK SIMKERNELS \
#     SIMLIB ANA_SIF [ARMS]
# Builds WORK/lib.npz (pool 1000, 3000 below 10 GeV) and the CI library (Al, Fe, Cu, Pb, pool 50) from
# WORK/run/train_*.txt (each skipped if present), then runs compare.py on the held-out shards.
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); L=$(readlink -f ${3:?hep-simlib}); ANA=${4:?image}
ARMS=${5:-null,numpy,device,switches}
module load apptainer
R=$(readlink -f $W/run)                                                  # WORK/run may be a link to the shards
E="apptainer exec --cleanenv -B $W -B $R -B $K -B $L $ANA env PYTHONPATH=$K:$L PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu"
C=$K/validation/g4munucl/campaign.json
REV=${REV:-$(git -C $K log -1 --format=%h 2>/dev/null || echo none)}     # or the commit, from the caller
date
[ -s $W/lib.npz ] || $E python3 -m hepsimkernels.munuclear build $W/lib.npz $R/train_*.txt \
  --pool 1000 --pool-low 3000 \
  --campaign $C --commit "$REV"
[ -s $W/lib_ci.npz ] || $E python3 -m hepsimkernels.munuclear build $W/lib_ci.npz $R/train_*.txt --pool 50 \
  --elements 13,26,29,82 --name core.munuclear.shieldingm1132ci --campaign $C --commit "$REV"
ls -la $W/lib.npz $W/lib_ci.npz; date
$E python3 $K/validation/g4munucl/compare.py $R --library $W/lib.npz --xs $W/xs.json --arms $ARMS \
  --output $W/record_${ARMS//,/_}.json
date
