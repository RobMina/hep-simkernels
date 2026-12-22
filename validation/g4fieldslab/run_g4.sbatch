#!/bin/bash
# Geant4 stage: build fieldslab in the hep-simlib Geant4 11.3.2 image and run every shard of commands.txt, one per core.
#   sbatch -A <account> -p <partition> -c <cores> --mem <mem> -t <time> -o <log> \
#     run_g4.sbatch WORK SIMKERNELS G4_SIF SCALE RUN [ANA_SIF]
# RUN: the run directory under WORK (pilot: SCALE 0.05). With ANA_SIF (the pilot) the analysis also runs on cases A1, B3
# and C1 of this run in every arm at 10k kernel muons, to time it and to try the analysis before the campaign.
set -euo pipefail
W=$(readlink -f ${1:?work}); K=$(readlink -f ${2:?hep-simkernels}); G4=${3:?geant4 image}; SCALE=${4:?scale}
R=$W/${5:?run}; ANA=${6:-}
NC=${SLURM_CPUS_PER_TASK:-1}
command -v apptainer >/dev/null || module load apptainer
mkdir -p $R
echo "hep-simkernels $(git -C $K log -1 --format=%h 2>/dev/null || echo copy), cores $NC"; date
if [ ! -x $W/build/fieldslab ]; then
  apptainer exec --cleanenv -B $W -B $K $G4 bash -c "cmake -S $K/validation/g4fieldslab -B $W/build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/conda > $W/build.log 2>&1 && \
    cmake --build $W/build -j $NC >> $W/build.log 2>&1" || { tail -40 $W/build.log; exit 1; }
fi
apptainer exec --cleanenv -B $W -B $K $G4 python3 $K/validation/g4fieldslab/campaign.py $R --scale $SCALE
export R G4 W
xargs -a $R/commands.txt -P $NC -I{} bash -c 'b=$(echo {} | tr " " "\\n" | sed -n "s/^out=//p");
  [ -s $R/$b.json ] && exit 0;
  /usr/bin/time -f "TIME $b %e s %M kB" apptainer exec --cleanenv -B $W --pwd $R $G4 $W/build/fieldslab {} \
    > $R/$b.log 2> $R/$b.time || { echo FAIL $b; tail -5 $R/$b.log; exit 255; }'
grep -h TIME $R/*.time | sort -k3 -n | tail -5
du -sh $R; date
[ -n "$ANA" ] || exit 0
E="apptainer exec --cleanenv -B $W -B $K $ANA env PYTHONNOUSERSITE=1 PYTHONPATH=$K PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu"
A="python3 $K/validation/g4fieldslab/analyze.py $R --cases A1,B3,C1 --events 10000"
$E $A --arms null,numpy --output $R/smoke_np.json
$E env HEPSIMK_DEVICE_FLOAT=float64 $A --arms device --output $R/smoke_d64.json
$E env HEPSIMK_DEVICE_FLOAT=float32 $A --arms device --output $R/smoke_d32.json
$E python3 -c "
import json
for f in ('np', 'd64', 'd32'):
    r = json.load(open('$R/smoke_' + f + '.json'))
    print(f, {k: round(v, 1) for k, v in r['timing_s'].items()})
"
date
