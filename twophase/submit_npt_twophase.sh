#!/bin/bash
# Submit two-phase NPT coexistence scan at fixed P.
# Layout: p{P}/twophase/NPT_mliap/{T}/analysis/
#
# Starting config = frozen-closed 2048-atom two-phase cell (no post-close warm eq).
#
# Usage (from this directory):
#   PRESS=225 TEMPS="1400 1500 1600 1700 1800" bash submit_npt_twophase.sh
#   PRESS=200 TEMPS="$(seq 1500 100 1800)" bash submit_npt_twophase.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PRESS=${PRESS:-225}
TEMPS=${TEMPS:-$(seq 1400 100 1800)}
DEPENDS=${DEPENDS:-}

cfg=$ROOT/configs/data.twophase.relaxed.txt
if [ ! -f "$cfg" ]; then
  echo "Missing starting config: $cfg"; exit 1
fi

PARTITION=${PARTITION:-gpuA100x4}
MEM=${MEM:-40g}
ACCOUNT=${ACCOUNT:-bcqo-delta-gpu}

dep_flag=()
if [ -n "$DEPENDS" ]; then
  dep_flag=(--dependency=afterok:"$DEPENDS")
fi

for temp in $TEMPS; do
  RUNDIR=$ROOT/p${PRESS}/twophase/NPT_mliap/$temp
  mkdir -p "$RUNDIR/analysis"
  ln -sfn "$cfg" "$ROOT/p${PRESS}/data_twophase.txt"
  cd "$RUNDIR"
  JOB=$(sbatch \
    -p "$PARTITION" \
    --gpus=1 \
    -N 1 \
    --mem=$MEM \
    --ntasks=16 \
    --account=$ACCOUNT \
    -t 03:00:00 \
    "${dep_flag[@]}" \
    --export=ALL,temp=$temp,press=$PRESS,cfgfile=$cfg,ROOT=$ROOT \
    -J tp2048_NPT_p${PRESS}_T${temp} \
    --mail-type=NONE \
    $ROOT/slurm_gpu_mliap_npt_twophase.sh | tr -cd '0-9')
  echo "Submitted T=$temp job=$JOB -> $RUNDIR"
done
