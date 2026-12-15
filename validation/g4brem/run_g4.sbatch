#!/bin/bash
# Geant4 stage: build g4brem in the hep-simlib Geant4 11.3.2 image and run the three configurations of criteria.json.
#   sbatch -A <account> -p standard -c 1 --mem 4G -t 1:00:00 -o <log> run_g4.sbatch WORK SIMKERNELS G4_SIF
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); G4=${3:?geant4 image}
module load apptainer
mkdir -p $W
echo "hep-simkernels $(git -C $K log -1 --format=%h 2>/dev/null || echo copy) node $(hostname)"; date
if [ ! -x $W/build/g4brem ]; then
  apptainer exec --cleanenv -B $W -B $K $G4 bash -c "cmake -S $K/validation/g4brem -B $W/build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/conda > $W/build.log 2>&1 && cmake --build $W/build -j 1 >> $W/build.log 2>&1" \
    || { tail -40 $W/build.log; exit 1; }
fi
E=2000,10000,100000,1000000,10000000
for c in "emz_lpm FTFP_BERT_EMZ 1 11" "ftfp_lpm FTFP_BERT 1 12" "emz_nolpm FTFP_BERT_EMZ 0 13"; do
  set -- $c; mkdir -p $W/$1
  [ -s $W/$1/summary.json ] && continue
  /usr/bin/time -f "TIME $1 %e s %M kB" apptainer exec --cleanenv -B $W --pwd $W/$1 $G4 $W/build/g4brem $2 $3 $W/$1 \
    400000 $4 1.0 $E G4_lAr G4_Fe G4_W > $W/$1/log 2>&1 || { echo FAIL $1; tail -20 $W/$1/log; exit 1; }
  tail -1 $W/$1/log
done
du -sh $W; date
