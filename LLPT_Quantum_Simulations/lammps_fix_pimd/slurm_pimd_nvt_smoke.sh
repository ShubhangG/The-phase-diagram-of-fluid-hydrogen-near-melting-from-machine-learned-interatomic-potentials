#!/bin/bash
# Short smoke test for PIMD NVT — same modules/binary/input as production.
# Usage: run from the case directory with env vars set (or defaults below).
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/work/hdd/bcqo/shubhanggoswami/lammps-pimd-mace-delta}"
LMP_BUILD="${LMP_BUILD:-/work/hdd/bcqo/shubhanggoswami/lammps-mace-mliap-rh9-replica/build-rhel9-replica}"
LMP="${LMP_BUILD}/lmp"
MODEL_PATH="${MODEL_PATH:-/work/hdd/bcqo/isaitov/HYDROGEN/M29_elite_LLPT-07-29-2025.model-mliap_lammps.pt}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-lammps-mliap-rhel9}"
IPI_PYTHON_PATH="${IPI_PYTHON_PATH:-/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/python}"

temp="${temp:-2000}"
nbeads="${nbeads:-10}"
ngpus="${ngpus:-4}"
nsteps="${nsteps:-100}"          # smoke: 100 steps = 0.02 ps
seed="${seed:-2252000}"          # MUST be 1..900000000 for Marsaglia
natoms="${natoms:-360}"

# Sanity checks before launch
if (( seed < 1 || seed > 900000000 )); then
  echo "ERROR: seed=${seed} invalid for Marsaglia (need 1..900000000)"
  exit 1
fi
for b in $(seq -w 1 "$nbeads"); do
  f="data.bead${b}"
  if [[ ! -f "$f" ]]; then
    echo "ERROR: missing $f in $(pwd)"
    exit 1
  fi
done
if [[ ! -x "$LMP" ]]; then
  echo "ERROR: LMP not executable: $LMP"
  exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
  echo "ERROR: model missing: $MODEL_PATH"
  exit 1
fi
if [[ ! -f "${REPO_ROOT}/in.pimd_langevin.nvt.mliap" ]]; then
  echo "ERROR: missing NVT input"
  exit 1
fi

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

export OMPI_MCA_coll_hcoll_enable=0
export OMPI_MCA_coll_ucc_enable=0
export OMP_NUM_THREADS=1
export OMPI_MCA_pml=ucx
export UCX_TLS="${UCX_TLS:-sm,cuda_copy}"
export OMPI_MCA_hwloc_base_binding_policy=none

INFILE="${REPO_ROOT}/in.pimd_langevin.nvt.mliap"
echo "SMOKE PIMD NVT N=${natoms} T=${temp} beads=${nbeads} gpus=${ngpus} steps=${nsteps} seed=${seed}"
echo "LMP=${LMP}"
echo "MODEL=${MODEL_PATH}"
echo "cwd=$(pwd) host=$(hostname) date=$(date)"
nvidia-smi -L
which mpirun
"$LMP" -h 2>&1 | head -5 || true

START=$(date +%s)
mpirun -np "${nbeads}" "$LMP" \
  -partition "${nbeads}x1" \
  -k on g "${ngpus}" -sf kk \
  -pk kokkos newton on neigh half \
  -v temp_K "${temp}" \
  -v nsteps "${nsteps}" \
  -v seed "${seed}" \
  -v model_path "${MODEL_PATH}" \
  -log log.lammps \
  -screen screen.lammps \
  -in "$INFILE"
END=$(date +%s)
echo "WALL_SECONDS=$((END-START))" | tee smoke_timing.txt

# Verify success
if grep -q 'ERROR' log.lammps.0; then
  echo "SMOKE FAIL: ERROR in log.lammps.0"
  grep ERROR log.lammps.0
  exit 1
fi
if ! grep -q 'Loop time' log.lammps.0; then
  echo "SMOKE FAIL: no Loop time in log.lammps.0"
  exit 1
fi
# Last step should reach nsteps
last=$(awk '/^[[:space:]]*[0-9]+[[:space:]]/{s=$1} END{print s+0}' log.lammps.0)
echo "Last thermo step=${last} (expect ${nsteps})"
if (( last < nsteps )); then
  echo "SMOKE FAIL: incomplete run"
  exit 1
fi
echo "SMOKE OK"
