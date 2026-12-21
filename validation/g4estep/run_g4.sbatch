#!/bin/bash
# Geant4 stage: build g4estep in the hep-simlib Geant4 11.3.2 image and run the shards of commands.txt, one per core.
#   sbatch -A <account> -p standard -c <cores> --mem <mem> -t <time> -o <log> run_g4.sbatch RUN SIMKERNELS G4_SIF [EVENTS]
# A pilot: EVENTS small (e.g. 20000) on one core, to measure the rate before the production shards, in its own RUN
# directory (a shard whose output exists is skipped; compare.py refuses outputs of the wrong size).
# EVENTS defaults to criteria.json's events_per_half.
set -euo pipefail
W=$(readlink -f ${1:?run}); K=$(readlink -f ${2:?hep-simkernels}); G4=${3:?geant4 image}; EV=${4:-250000}
NC=${SLURM_CPUS_PER_TASK:-1}
module load apptainer
mkdir -p $W/g4
echo "hep-simkernels $(git -C $K log -1 --format=%h 2>/dev/null || echo copy), cores $NC, events/shard $EV"; date
if [ ! -x $W/build/g4estep ]; then
  apptainer exec --cleanenv -B $W -B $K $G4 bash -c "cmake -S $K/validation/g4estep -B $W/build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/conda > $W/build.log 2>&1 && cmake --build $W/build -j $NC >> $W/build.log 2>&1" \
    || { tail -40 $W/build.log; exit 1; }
fi
apptainer exec --cleanenv -B $W -B $K $G4 python3 $K/validation/g4estep/compare.py commands $W --events $EV
export W G4
xargs -a $W/commands.txt -P $NC -I{} bash -c 'b=$(echo {} | tr " " "\\n" | sed -n "s/^out=//p");
  [ -s $W/g4/$b.json ] && exit 0;
  /usr/bin/time -f "TIME $b %e s %M kB" apptainer exec --cleanenv -B $W --pwd $W/g4 $G4 $W/build/g4estep {} \
    > $W/g4/$b.log 2> $W/g4/$b.time || { echo FAIL $b; tail -5 $W/g4/$b.log; exit 255; }'
grep -h TIME $W/g4/*.time | sort -k3 -n | tail -5
du -sh $W/g4; date
