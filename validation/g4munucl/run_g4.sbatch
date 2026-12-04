#!/bin/bash
# muonNuclear Geant4 references: build munucl (munucl.cc) in the hep-simlib Geant4 image and run every shard of a
# task list (campaign.py), one Geant4 process per core; then Geant4's cross sections (munucl xs).
#   sbatch -A <account> -p standard -c <cores> --mem <mem> -t <time> -o <log> run_g4.sbatch WORK SIMKERNELS G4_SIF \
#     ANA_SIF SCALE SET [CAMPAIGN_JSON] [PART/NPARTS]
# PART/NPARTS (e.g. 0/4) runs every NPARTS-th shard from PART; part 0 also writes xs.json. Build munucl first when
# several parts share WORK (they would race on WORK/build).
# Measured (pilot, 136 shards of 200 events, 4 cores): 3-7 s per shard, mostly ShieldingM start-up; MaxRSS 1.8 GB
# for 4 processes.
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); G4=${3:?geant4 image}; ANA=${4:?analysis image}
SCALE=${5:?scale}; SET=${6:-all}; C=$(readlink -f ${7:-$K/validation/g4munucl/campaign.json}); PART=${8:-0/1}; NC=${SLURM_CPUS_PER_TASK:-1}
P0=${PART%/*}; NP=${PART#*/}
module load apptainer
mkdir -p $W/run
echo "hep-simkernels $(git -C $K log -1 --format=%h 2>/dev/null || echo unversioned), cores $NC, scale $SCALE, set $SET, part $PART"
date
if [ ! -x $W/build/munucl ]; then
  apptainer exec --cleanenv -B $W -B $K $G4 bash -c "cmake -S $K/validation/g4munucl -B $W/build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/conda > $W/build.log 2>&1 && \
    cmake --build $W/build -j $NC >> $W/build.log 2>&1" || { tail -40 $W/build.log; exit 1; }
fi
PL=$(apptainer exec --cleanenv -B $K -B $(dirname $C) $ANA python3 -c "import json;print(json.load(open('$C'))['physics_list'])")
PMIN=$(apptainer exec --cleanenv -B $K -B $(dirname $C) $ANA python3 -c "import json;print(json.load(open('$C'))['pmin_MeV'])")
apptainer exec --cleanenv -B $W -B $K -B $(dirname $C) $ANA python3 $K/validation/g4munucl/campaign.py $W/tasks_${SET}_$P0.txt --campaign $C --scale $SCALE --set $SET
ZS=$(apptainer exec --cleanenv -B $K -B $(dirname $C) $ANA python3 -c "import json;print(' '.join(map(str,json.load(open('$C'))['elements_z'])))")
[ "$P0" != 0 ] || [ -s $W/xs.json ] || apptainer exec --cleanenv -B $W --pwd $W $G4 $W/build/munucl xs $PL $W/xs.json $ZS > $W/xs.log 2>&1
export W G4 PL PMIN
awk -v p=$P0 -v n=$NP '(NR - 1) % n == p' $W/tasks_${SET}_$P0.txt | xargs -P $NC -L 1 bash -c 'o=$5; grep -q "^# end" $W/run/$o 2>/dev/null && exit 0;
  /usr/bin/time -f "TIME $o %e s %M kB" apptainer exec --cleanenv -B $W --pwd $W/run $G4 $W/build/munucl vertex $PL \
  $0 $1 $2 $3 $4 $o $PMIN > $W/run/${o%.txt}.log 2> $W/run/${o%.txt}.time || { echo FAIL $o; tail -5 $W/run/${o%.txt}.log; exit 255; }'
cat $W/run/*.time | grep TIME | sort -k3 -n | tail -3
du -sh $W/run; date
