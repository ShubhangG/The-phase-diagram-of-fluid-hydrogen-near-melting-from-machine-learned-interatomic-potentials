#!/bin/sh
# Clausius-Clapeyron 5 ps NPT for solid / atomic-liquid (576 atoms, M29 MLIAP)
module purge
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate lammps-mliap-rhel9
module load cuda/12.8
module load gcc-native/13.2
module load nvhpc-hpcx-cuda12/25.3
export PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/ompi/bin:$PATH
export LD_LIBRARY_PATH=/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/hpcx/hpcx-2.22.1/ompi/lib:$LD_LIBRARY_PATH

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/build-rhel9
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/cuequivariance_ops/lib/:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib/libcublasLt.so.12
export PYTHONPATH=/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/python:$PYTHONPATH

LMP_EXEC=/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/build-rhel9/lmp
export OMPI_MCA_coll_hcoll_enable=0
export OMP_NUM_THREADS=1

if [ -z "$OMPI_FORCE_BTL_TCP_VADER" ]; then
  export OMPI_MCA_pml=ucx
  export UCX_TLS=sm,cuda_copy
else
  export OMPI_MCA_btl=self,tcp,vader
fi
export OMPI_MCA_hwloc_base_binding_policy=none

# press in GPa -> LAMMPS metal units (bar): 1 GPa = 10000 bar
if [[ $press == *.* ]]; then
    press_lmp=$(printf "%.0f" $(echo "$press * 10000" | bc -l))
else
    press_lmp=$((press * 10000))
fi

if [ "$phase" = "liquid" ]; then
  config_file=../../../data_liquid.txt
else
  config_file=../../../data_solid.txt
fi

input_file=../../../../in.mace.mlip.init.${phase}.txt

echo "CC NPT: P=${press} GPa (${press_lmp} bar) T=${temp} K phase=${phase}"
echo "cfg=${config_file}  input=${input_file}"

mpirun -np 1 "$LMP_EXEC" -k on g 1 -sf kk \
  -pk kokkos newton on neigh half -in "$input_file" \
  -v temp "$temp" -v pressure "$press_lmp" -v cfgfile "$config_file" \
  -log none \
  > lammps.out.init.txt
