#!/bin/bash
# =============================================================================
# slurm_fix_pimd_rhel9.sh
# -----------------------------------------------------------------------------
# Job body for native LAMMPS fix pimd/langevin + MACE ML-IAP on Delta.
# Invoked by submit_fix_pimd.sh via sbatch (cwd = case directory).
#
# Expects in cwd:
#   Fresh start : data.bead01 .. data.bead<N>   (prepared by submit script)
#   Continuation: restart.pimd.*               (written by previous segment)
#
# Env from submit (sbatch --export):
#   temp, pres, nbeads, ngpus, nsteps, seed, natoms, mass, phase
#   REPO_ROOT, LMP_BUILD, MODEL_PATH
# =============================================================================

set -euo pipefail

# ---------- paths / defaults ----------
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")" && pwd)}"
LMP_BUILD="${LMP_BUILD:-/work/hdd/bcqo/shubhanggoswami/lammps-mace-mliap-rh9-replica/build-rhel9-replica}"
LMP="${LMP_BUILD}/lmp"
MODEL_PATH="${MODEL_PATH:-/work/hdd/bcqo/isaitov/HYDROGEN/M29_elite_LLPT-07-29-2025.model-mliap_lammps.pt}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-lammps-mliap-rhel9}"
IPI_PYTHON_PATH="${IPI_PYTHON_PATH:-/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/python}"

temp="${temp:?set temp (K) via sbatch --export}"
pres="${pres:?set pres (GPa) via sbatch --export}"
nbeads="${nbeads:-10}"
ngpus="${ngpus:-4}"
nsteps="${nsteps:-50000}"
seed="${seed:-${temp}${pres}}"
natoms="${natoms:-360}"
mass="${mass:-1}"
phase="${phase:-atomic}"

# metal units: pressure in bars
PRESS_BAR=$(python3 -c "print(float('${pres}') * 10000.0)")

# ---------- modules / libraries ----------
module purge
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV_NAME}"
module load cuda/12.9
module load nvhpc-hpcx-cuda12/26.5

HPCX_BASE="${HPCX_DIR:-/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/comm_libs/12.9/hpcx/hpcx-2.50}"
export PATH=${HPCX_BASE}/ompi/bin:$PATH
export LD_LIBRARY_PATH=${HPCX_BASE}/ompi/lib:${LD_LIBRARY_PATH:-}
export LD_LIBRARY_PATH=${LMP_BUILD}:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/cuequivariance_ops/lib/:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib/libcublasLt.so.12
export PYTHONPATH=${IPI_PYTHON_PATH}:${PYTHONPATH:-}
export PYTHONPATH=${LMP_BUILD}:$PYTHONPATH

# Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  (multi-GPU segfault)

export OMPI_MCA_coll_hcoll_enable=0
export OMPI_MCA_coll_ucc_enable=0
export OMP_NUM_THREADS=1
export OMPI_MCA_pml=ucx
export UCX_TLS="${UCX_TLS:-sm,cuda_copy}"   # multi-node: sm,self,cuda_copy,tcp
export OMPI_MCA_hwloc_base_binding_policy=none

# ---------- start vs continue ----------
if compgen -G "restart.pimd.*" > /dev/null; then
  INFILE="${REPO_ROOT}/in.pimd_langevin.continue.mliap"
  MODE=continue
else
  INFILE="${REPO_ROOT}/in.pimd_langevin.mliap"
  MODE=start
  # Sanity: bead data must exist for a fresh start
  if [[ ! -f data.bead01 ]]; then
    echo "ERROR: mode=start but data.bead01 missing in $(pwd)"
    echo "  Run submit_fix_pimd.sh (it copies ICs from SCAN_ROOT) or place data.bead* here."
    exit 1
  fi
fi

echo "FIX_PIMD mode=${MODE}  N=${natoms}  T=${temp}  P=${pres} GPa  beads=${nbeads}  gpus=${ngpus}  steps=${nsteps}"
echo "LMP=${LMP}"
echo "MODEL=${MODEL_PATH}"
echo "cwd=$(pwd)  infile=${INFILE}  host=$(hostname)  date=$(date)"
nvidia-smi -L || true

# ---------- run ----------
START=$(date +%s)

mpirun -np "${nbeads}" "$LMP" \
  -partition "${nbeads}x1" \
  -k on g "${ngpus}" -sf kk \
  -pk kokkos newton on neigh half \
  -v temp_K "${temp}" \
  -v press_bar "${PRESS_BAR}" \
  -v nsteps "${nsteps}" \
  -v seed "${seed}" \
  -v model_path "${MODEL_PATH}" \
  -log log.lammps \
  -screen screen.lammps \
  -in "$INFILE"

END=$(date +%s)
WALL=$((END - START))

echo "WALL_SECONDS=${WALL}" | tee -a timing.txt
echo "MODE=${MODE} NATOMS=${natoms} NSTEPS=${nsteps} NBEADS=${nbeads} NGPUS=${ngpus}" | tee -a timing.txt
python3 - <<PY | tee -a timing.txt
wall = ${WALL}
nsteps = ${nsteps}
ngpus = ${ngpus}
print(f"wall_s_per_step={wall/float(nsteps):.4f}")
print(f"wall_hours={wall/3600:.3f}")
print(f"gpu_hours={ngpus*wall/3600:.3f}")
print(f"su_est={ngpus*wall/3600:.3f}  # A100 weight=1")
PY
grep -E 'Performance|Loop time|ERROR|OutOfMemory' log.lammps.* 2>/dev/null | tee -a timing.txt || true

# ---------- archive this segment (next job overwrites log.lammps.*) ----------
mkdir -p analysis
SEG=$(ls -d logs/seg* 2>/dev/null | wc -l | tr -d ' ')
SEG=$((SEG + 1))
mkdir -p "logs/seg${SEG}"
shopt -s nullglob
for f in log.lammps.[0-9]* screen.lammps.[0-9]*; do
  cp -f "$f" "logs/seg${SEG}/"
done
shopt -u nullglob

python3 "${REPO_ROOT}/scripts/lammps_pimd_to_csv.py" . \
  --log-glob 'log.lammps.[0-9]*' \
  --n-atoms "${natoms}" \
  -o "analysis/lammps_pimd_thermo_seg${SEG}.csv" \
  | tee -a timing.txt

echo "Archived logs -> logs/seg${SEG}/"
echo "CSV           -> analysis/lammps_pimd_thermo_seg${SEG}.csv"
