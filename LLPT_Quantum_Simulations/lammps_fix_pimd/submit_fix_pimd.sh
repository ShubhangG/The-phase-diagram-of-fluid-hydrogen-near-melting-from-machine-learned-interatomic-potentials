#!/bin/bash
# =============================================================================
# submit_fix_pimd.sh
# -----------------------------------------------------------------------------
# Submit chained native-LAMMPS PIMD (fix pimd/langevin + MACE) jobs on Delta.
#
# Directory / naming style matches:
#   LLPT_Scan/M29-quantum/360atoms/submit_gpu_mliap.sh
#
#   runs/<N>atoms/T<T>/p<P>/mass<M>/<phase>/<case>/
#   job name:  PIMD_mass<M>_<P>_<T>_<N>atoms_fixpimd
#
# Dependencies (same as 360atoms):
#   Capture the numeric job ID from sbatch, then:
#       --dependency=afterany:<that_job_id>
#   Optional AFTER_JOBID=<id> makes the first segment wait on an existing job.
#
# Initial conditions (bundled, one file per system size):
#   initial_conditions/data_atomic_cubic_360.txt
#   initial_conditions/data_atomic_cubic_576.txt
#   initial_conditions/data_atomic_cubic_1200.txt
#   Copied to data.bead01 .. data.bead<NBEADS> for every (T, P) run.
#   Same cubic snapshot on every bead at t=0; NPT + thermostat set T/P.
#
# Defaults: 360 atoms, 4×A100, 24g, 3h, 5×10 ps segments, 10 beads.
#
# Examples:
#   ./submit_fix_pimd.sh
#   NATOMS=576 TEMPS="1700" PRES_LIST="155 157" ./submit_fix_pimd.sh
#   NATOMS=1200 TEMPS="1700" PRES_LIST="160" NSEGS=5 ./submit_fix_pimd.sh
#   DRY_RUN=1 NATOMS=360 TEMPS="1600" PRES_LIST="170" ./submit_fix_pimd.sh
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

# ---------- user knobs (override on the command line) ----------
NATOMS="${NATOMS:-360}"                 # 360 | 576 | 1200
TEMPS="${TEMPS:-1600}"                  # e.g. "1600 1670"
PRES_LIST="${PRES_LIST:-170}"           # e.g. "170 180"  (GPa)
MASS="${MASS:-1}"
PHASE="${PHASE:-atomic}"
CASE="${CASE:-NPT_fix_pimd_mliap}"
NBEADS="${NBEADS:-10}"
NGPUS="${NGPUS:-4}"
NSEGS="${NSEGS:-5}"                     # chained 10 ps segments
NSTEPS="${NSTEPS:-50000}"               # 50000 steps × 0.2 fs = 10 ps
PARTITION="${PARTITION:-gpuA100x4}"
ACCOUNT="${ACCOUNT:-bcqo-delta-gpu}"
WALLTIME="${WALLTIME:-03:00:00}"
MEM="${MEM:-24g}"
MEM_PER_GPU="${MEM_PER_GPU:-}"          # if set (e.g. 40G), use --mem-per-gpu instead of --mem
DRY_RUN="${DRY_RUN:-0}"
AFTER_JOBID="${AFTER_JOBID:-}"          # optional: first segment waits on this job ID

WORKDIR="${WORKDIR:-${REPO_ROOT}/runs/${NATOMS}atoms}"
IC_FILE="${IC_FILE:-${REPO_ROOT}/initial_conditions/data_atomic_cubic_${NATOMS}.txt}"

EXECUTABLE="${EXECUTABLE:-${REPO_ROOT}/slurm_fix_pimd_rhel9.sh}"
LMP_BUILD="${LMP_BUILD:-/work/hdd/bcqo/shubhanggoswami/lammps-mace-mliap-rh9-replica/build-rhel9-replica}"
MODEL_PATH="${MODEL_PATH:-/work/hdd/bcqo/isaitov/HYDROGEN/M29_elite_LLPT-07-29-2025.model-mliap_lammps.pt}"

chmod +x "$EXECUTABLE" 2>/dev/null || true

# ---------- helpers ----------

# Copy bundled cubic data -> data.bead01 .. data.beadNN (same for all T/P).
prepare_bead_ics () {
  local rundir="$1"
  local b bb

  mkdir -p "${rundir}/analysis"

  if [[ ! -f "$IC_FILE" ]]; then
    echo "ERROR: missing initial-condition file for NATOMS=${NATOMS}:"
    echo "  ${IC_FILE}"
    echo "  Expected one of:"
    echo "    initial_conditions/data_atomic_cubic_360.txt"
    echo "    initial_conditions/data_atomic_cubic_576.txt"
    echo "    initial_conditions/data_atomic_cubic_1200.txt"
    exit 1
  fi

  if compgen -G "${rundir}/data.bead*" > /dev/null; then
    echo "  ICs already present: ${rundir}/data.bead*"
    return 0
  fi

  for b in $(seq 1 "$NBEADS"); do
    printf -v bb "%02d" "$b"
    cp -f "$IC_FILE" "${rundir}/data.bead${bb}"
  done
  cp -f "$IC_FILE" "${rundir}/data_atomic_cubic.txt"

  echo "  Prepared ${NBEADS} bead ICs from bundled file:"
  echo "    ${IC_FILE}"
  echo "  -> ${rundir}/data.bead01 .. data.bead$(printf '%02d' "$NBEADS")"
}

submit_chain () {
  local temp="$1" p="$2"
  local mass="$MASS" phase="$PHASE"
  local rundir jobname seed export_vars
  local prev_jobid="" seg this_jobid dep_args

  rundir="${WORKDIR}/T${temp}/p${p}/mass${mass}/${phase}/${CASE}"
  mkdir -p "$rundir"

  echo "==== T=${temp}  P=${p} GPa  N=${NATOMS}  phase=${phase} ===="
  echo "  rundir: ${rundir}"
  prepare_bead_ics "$rundir"

  cat > "${rundir}/case_meta.txt" <<EOF
natoms=${NATOMS}
case=${CASE}
temp_K=${temp}
press_GPa=${p}
mass=${mass}
phase=${phase}
nbeads=${NBEADS}
ngpus=${NGPUS}
nsteps_per_seg=${NSTEPS}
nsegs=${NSEGS}
ic_file=${IC_FILE}
dt_fs=0.2
model=${MODEL_PATH}
lmp_build=${LMP_BUILD}
EOF

  # Job *name* includes atom count (squeue readability). Dependency uses job *ID*.
  jobname="PIMD_mass${mass}_${p}_${temp}_${NATOMS}atoms_fixpimd"
  # Marsaglia RNG seed must fit in a signed 32-bit int (< 2^31-1).
  # Keep it unique but compact: fold (T,P,N) into <1e9.
  seed=$(( (temp * 10007 + ${p%.*} * 97 + NATOMS * 13) % 1000000000 ))
  if (( seed < 1 )); then seed=1; fi

  export_vars="ALL"
  export_vars+=",temp=${temp},pres=${p},nbeads=${NBEADS},mass=${mass},phase=${phase}"
  export_vars+=",ngpus=${NGPUS},nsteps=${NSTEPS},seed=${seed},natoms=${NATOMS}"
  export_vars+=",REPO_ROOT=${REPO_ROOT},LMP_BUILD=${LMP_BUILD},MODEL_PATH=${MODEL_PATH}"

  pushd "$rundir" > /dev/null

  prev_jobid="${AFTER_JOBID}"

  for seg in $(seq 1 "$NSEGS"); do
    dep_args=()
    if [[ -n "$prev_jobid" ]]; then
      dep_args=(--dependency="afterany:${prev_jobid}")
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
      echo "  DRY_RUN seg ${seg}/${NSEGS}: sbatch -J ${jobname} ${dep_args[*]:-} ${EXECUTABLE}"
      prev_jobid="DRY${seg}"
      continue
    fi

    mem_args=(--mem="$MEM")
    if [[ -n "$MEM_PER_GPU" ]]; then
      mem_args=(--mem-per-gpu="$MEM_PER_GPU")
    fi

    this_jobid=$(sbatch \
      -p "$PARTITION" \
      -N 1 \
      --gpus="$NGPUS" \
      --ntasks="$NBEADS" \
      --cpus-per-task=1 \
      --account="$ACCOUNT" \
      "${mem_args[@]}" \
      -t "$WALLTIME" \
      --export="$export_vars" \
      -J "$jobname" \
      --mail-type=NONE \
      --output="${PWD}/%x_%j.out" \
      --error="${PWD}/%x_%j.err" \
      "${dep_args[@]}" \
      "$EXECUTABLE" | tr -cd '0-9')

    if [[ -z "$this_jobid" ]]; then
      echo "ERROR: sbatch failed for seg ${seg}"
      popd > /dev/null
      exit 1
    fi

    if [[ -n "${dep_args[*]:-}" ]]; then
      echo "  seg ${seg}/${NSEGS}: job ${this_jobid}  (afterany:${prev_jobid})"
    else
      echo "  seg ${seg}/${NSEGS}: job ${this_jobid}  (first segment)"
    fi
    prev_jobid="$this_jobid"
  done

  popd > /dev/null
}

# ---------- main ----------

echo "REPO_ROOT = ${REPO_ROOT}"
echo "NATOMS    = ${NATOMS}"
echo "IC_FILE   = ${IC_FILE}"
echo "WORKDIR   = ${WORKDIR}"
if [[ -n "$MEM_PER_GPU" ]]; then
  echo "NSEGS     = ${NSEGS} × ${NSTEPS} steps  (${NGPUS} GPUs, mem-per-gpu=${MEM_PER_GPU}, time=${WALLTIME})"
else
  echo "NSEGS     = ${NSEGS} × ${NSTEPS} steps  (${NGPUS} GPUs, mem=${MEM}, time=${WALLTIME})"
fi

if [[ ! -f "$IC_FILE" ]]; then
  echo "ERROR: IC file not found: ${IC_FILE}"
  exit 1
fi
mkdir -p "$WORKDIR"

for temp in $TEMPS; do
  if [[ -n "${PRES_SEQ:-}" ]]; then
    plist=$(eval echo "$PRES_SEQ")
  else
    plist=$PRES_LIST
  fi
  for p in $plist; do
    submit_chain "$temp" "$p"
  done
done

echo "Done.  squeue -u \$USER"
