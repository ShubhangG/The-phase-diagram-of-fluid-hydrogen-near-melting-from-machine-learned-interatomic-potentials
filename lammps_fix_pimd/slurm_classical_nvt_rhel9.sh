#!/bin/bash
# Slurm body: classical LAMMPS NVT ML-IAP for pressure comparison.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/work/hdd/bcqo/shubhanggoswami/lammps-pimd-mace-delta}"
LMP_BUILD="${LMP_BUILD:-/work/hdd/bcqo/shubhanggoswami/lammps-mace-mliap-rh9-replica/build-rhel9-replica}"
LMP="${LMP_BUILD}/lmp"
MODEL_PATH="${MODEL_PATH:-/work/hdd/bcqo/isaitov/HYDROGEN/M29_elite_LLPT-07-29-2025.model-mliap_lammps.pt}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-lammps-mliap-rhel9}"
IPI_PYTHON_PATH="${IPI_PYTHON_PATH:-/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/python}"

temp="${temp:?set temp}"
ngpus="${ngpus:-1}"
nsteps="${nsteps:-25000}"
seed="${seed:-2000360}"
tdamp="${tdamp:-0.002}"   # 10 * dt (dt=0.0002 ps)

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

INFILE="${REPO_ROOT}/in.classical_nvt.mliap"
echo "Classical NVT  T=${temp} gpus=${ngpus} steps=${nsteps} tdamp=${tdamp}"
echo "LMP=${LMP} MODEL=${MODEL_PATH} cwd=$(pwd) host=$(hostname) date=$(date)"
nvidia-smi -L || true

START=$(date +%s)
# ML-IAP typically needs multiple ranks even for 1 GPU (same as classical 360 NPT)
ntasks="${ntasks:-4}"
mpirun -np "${ntasks}" "$LMP" \
  -k on g "${ngpus}" -sf kk \
  -pk kokkos newton on neigh half \
  -v temp_K "${temp}" \
  -v nsteps "${nsteps}" \
  -v seed "${seed}" \
  -v tdamp "${tdamp}" \
  -v model_path "${MODEL_PATH}" \
  -log log.lammps \
  -screen screen.lammps \
  -in "$INFILE"
END=$(date +%s)
echo "WALL_SECONDS=$((END-START))" | tee timing.txt
grep -E 'Loop time|Performance|ERROR' log.lammps | tee -a timing.txt || true
