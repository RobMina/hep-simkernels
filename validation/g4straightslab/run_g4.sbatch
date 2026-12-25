#!/bin/bash
# Geant4 stage: build fieldslab (validation/g4fieldslab) in the hep-simlib Geant4 11.3.2 image and run every shard of
# this folder's campaign (field=none), one per core.
#   sbatch -A <account> -p <partition> -c <cores> --mem <mem> -t <time> -o <log> \
#     run_g4.sbatch WORK SIMKERNELS G4_SIF SCALE RUN
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); G4=${3:?geant4 image}; SCALE=${4:?scale}
R=$W/${5:?run}
NC=${SLURM_CPUS_PER_TASK:-1}
command -v apptainer >/dev/null || module load apptainer
mkdir -p $R
echo "hep-simkernels $(git -C $K log -1 --format=%h 2>/dev/null || echo copy), cores $NC"; date
if [ ! -x $W/build/fieldslab ]; then
  apptainer exec --cleanenv -B $W -B $K $G4 bash -c "cmake -S $K/validation/g4fieldslab -B $W/build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/conda > $W/build.log 2>&1 && \
    cmake --build $W/build -j $NC >> $W/build.log 2>&1" || { tail -40 $W/build.log; exit 1; }
fi
apptainer exec --cleanenv -B $W -B $K $G4 python3 $K/validation/g4fieldslab/campaign.py $R --scale $SCALE \
  --campaign $K/validation/g4straightslab/campaign.json
export R G4 W
xargs -a $R/commands.txt -P $NC -I{} bash -c 'b=$(echo {} | tr " " "\\n" | sed -n "s/^out=//p");
  [ -s $R/$b.json ] && exit 0;
  /usr/bin/time -f "TIME $b %e s %M kB" apptainer exec --cleanenv -B $W --pwd $R $G4 $W/build/fieldslab {} \
    > $R/$b.log 2> $R/$b.time || { echo FAIL $b; tail -5 $R/$b.log; exit 255; }'
grep -h TIME $R/*.time | sort -k3 -n | tail -5
du -sh $R; date
