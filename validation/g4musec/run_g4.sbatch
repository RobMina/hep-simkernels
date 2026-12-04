#!/bin/bash
# Geant4 stage: build musec in the hep-simlib Geant4 11.3.2 image and run every shard of commands.txt, one per core.
#   sbatch -A <account> -p standard -c <cores> --mem <mem> -t <time> -o <log> run_g4.sbatch WORK SIMKERNELS G4_SIF SCALE
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); G4=${3:?geant4 image}; SCALE=${4:?scale}
NC=${SLURM_CPUS_PER_TASK:-1}
module load apptainer
mkdir -p $W/run
echo "hep-simkernels $(git -C $K log -1 --format=%h 2>/dev/null || echo copy), cores $NC"; date
if [ ! -x $W/build/musec ]; then
  apptainer exec --cleanenv -B $W -B $K $G4 bash -c "cmake -S $K/validation/g4musec -B $W/build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=/opt/conda > $W/build.log 2>&1 && cmake --build $W/build -j $NC >> $W/build.log 2>&1" \
    || { tail -40 $W/build.log; exit 1; }
fi
apptainer exec --cleanenv -B $W -B $K $G4 python3 $K/validation/g4musec/campaign.py $W/run --scale $SCALE
export W G4
xargs -a $W/run/commands.txt -P $NC -I{} bash -c 'b=$(echo {} | tr " " "\\n" | sed -n "s/^out=//p");
  [ -s $W/run/$b.json ] && exit 0;
  /usr/bin/time -f "TIME $b %e s %M kB" apptainer exec --cleanenv -B $W --pwd $W/run $G4 $W/build/musec {} \
    > $W/run/$b.log 2> $W/run/$b.time || { echo FAIL $b; tail -5 $W/run/$b.log; exit 255; }'
grep -h TIME $W/run/*.time | sort -k3 -n | tail -5
du -sh $W/run; date
