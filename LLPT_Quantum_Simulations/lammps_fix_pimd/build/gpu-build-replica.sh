#!/bin/bash
# Build LAMMPS ML-IAP + Kokkos/CUDA with PKG_REPLICA=ON (for fix pimd).
# Default paths match Delta production; override with env vars.
set -euo pipefail

LAMMPS_SOURCE="${LAMMPS_SOURCE:-/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9}"
BUILD_ROOT="${BUILD_ROOT:-/work/hdd/bcqo/shubhanggoswami/lammps-mace-mliap-rh9-replica}"
BUILD_DIR="${BUILD_DIR:-${BUILD_ROOT}/build-rhel9-replica}"
CONDA_ENV_NAME="${LAMMPS_MLIAP_CONDA_ENV:-lammps-mliap-rhel9}"

HPCX_BASE="/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1"
HPCX_OMPI_BIN="${HPCX_BASE}/ompi/bin"
HPCX_OMPI_LIB="${HPCX_BASE}/ompi/lib"

unset VIRTUAL_ENV
unset PYTHONHOME
export PYTHONNOUSERSITE=1

module purge
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_NAME"

export PATH="${HPCX_OMPI_BIN}:${CONDA_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${HPCX_OMPI_LIB}:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

module load cuda/12.8
module load cmake/3.31.8
module load gcc-native/13.2
module load nvhpc-hpcx-cuda12/25.3
unset CC CXX FC
export PATH="${HPCX_OMPI_BIN}:${CONDA_PREFIX}/bin:${PATH}"

NVCC_WRAPPER="${LAMMPS_SOURCE}/lib/kokkos/bin/nvcc_wrapper"
PY_EXE="${CONDA_PREFIX}/bin/python"
CMAKE_PREFIX_PYTHON="$("$PY_EXE" -c 'import torch; print(torch.utils.cmake_prefix_path)')"

echo "MPI: $(which mpirun)"
echo "python: $PY_EXE ($("$PY_EXE" -V))"
echo "BUILD_DIR: $BUILD_DIR"

mkdir -p "$BUILD_ROOT"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

cd "$LAMMPS_SOURCE"
cmake -B "$BUILD_DIR" \
  -D CMAKE_INSTALL_PREFIX="${BUILD_DIR}" \
  -D CMAKE_PREFIX_PATH="$CMAKE_PREFIX_PYTHON" \
  -D CMAKE_CXX_COMPILER="$NVCC_WRAPPER" \
  -D BUILD_MPI=ON \
  -D BUILD_OMP=ON \
  -D PKG_ML-IAP=ON \
  -D PKG_ML-SNAP=ON \
  -D MLIAP_ENABLE_PYTHON=ON \
  -D PKG_PYTHON=ON \
  -D PKG_MISC=ON \
  -D PKG_REPLICA=ON \
  -D BUILD_SHARED_LIBS=ON \
  -D PKG_KOKKOS=ON \
  -D Kokkos_ENABLE_SERIAL=ON \
  -D Kokkos_ENABLE_CUDA=ON \
  -D Kokkos_ARCH_AMPERE80=ON \
  -D Kokkos_ARCH_ZEN3=ON \
  -D Kokkos_ENABLE_DEPRECATION_WARNINGS=OFF \
  -D Python_EXECUTABLE="$PY_EXE" \
  -D PYTHON_EXECUTABLE="$PY_EXE" \
  -D MPI_CXX_COMPILER="${HPCX_OMPI_BIN}/mpicxx" \
  -D MPI_C_COMPILER="${HPCX_OMPI_BIN}/mpicc" \
  cmake

cd "$BUILD_DIR"
NJOBS="${SLURM_CPUS_PER_TASK:-8}"
make -j "${NJOBS}"

echo ""
echo "Build finished: ${BUILD_DIR}/lmp"
if strings "${BUILD_DIR}/lmp" | grep -q 'pimd/langevin'; then
  echo "Verified: pimd/langevin present in binary"
else
  echo "WARNING: pimd/langevin string not found"
fi
grep -E '^PKG_REPLICA' "${BUILD_DIR}/CMakeCache.txt"
exit 0
