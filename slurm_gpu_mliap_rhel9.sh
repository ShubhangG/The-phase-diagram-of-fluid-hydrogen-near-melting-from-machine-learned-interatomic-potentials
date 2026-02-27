#!/bin/sh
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
# PyTorch cuBLAS first; preload conda's libcublasLt so nvhpc's older one doesn't get loaded first
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH
export LD_PRELOAD=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cublas/lib/libcublasLt.so.12
export PYTHONPATH=/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/python:$PYTHONPATH

LMP_EXEC=/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/build-rhel9/lmp
echo $LD_LIBRARY_PATH
export OMPI_MCA_coll_hcoll_enable=0
export OMP_NUM_THREADS=1

if [ -z "$OMPI_FORCE_BTL_TCP_VADER" ]; then
  export OMPI_MCA_pml=ucx
  export UCX_TLS=sm,cuda_copy
  echo "UCX_TLS: $UCX_TLS"
else
  export OMPI_MCA_btl=self,tcp,vader
  echo "OMPI_MCA_btl: $OMPI_MCA_btl"
fi
export OMPI_MCA_hwloc_base_binding_policy=none
[ -z "$OMPI_FORCE_BTL_TCP_VADER" ] && echo "MPI: UCX (sm,cuda_copy) for intra-node GPU comm." || echo "MPI: fallback btl=tcp,vader."

node=$(hostname)
node=${node%%.*}
cur_time=$(date +%Y%m%d%H%M%S)
IPI=$(which i-pi)
config_file="data_${phase}.txt"

# # Copy input file to local folder and update mass line
# IN_MLIAP_SRC="/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms/in.mace.mliap.txt"
# cp "$IN_MLIAP_SRC" ./in.mace.mliap.txt
# mass_value=$(awk "BEGIN {printf \"%.6f\", $mass * 1.008}")
# sed -i "s/^mass 1 .*/mass 1 $mass_value/" ./in.mace.mliap.txt	

if [ -f simulation.restart ]
then
	python ../../../../../edit_xml.py -i ../../../../../input.restart.xml -o input_${phase}.xml -t $temp -a ${node}${cur_time} -p $pres -n $nbeads -m $mass
	python -u $IPI input_${phase}.xml > log.ipi.txt &
	IPI_PID=$!
	sleep 60
	mpirun -np $ngpus $LMP_EXEC -k on g $ngpus -sf kk \
	-pk kokkos newton on neigh half \
	-v address ${node}${cur_time} \
	-v config_file $config_file \
	-in ../../../../../in.mace.mliap.txt &
	LMP_PID=$!
	wait $LMP_PID
	LMP_EXIT=$?
	if [ $LMP_EXIT -ne 0 ]; then kill $IPI_PID 2>/dev/null; fi
	wait $IPI_PID 2>/dev/null
	exit $LMP_EXIT
else
	python ../../../../../edit_xml.py -i ../../../../../input_${phase}.xml -o input_${phase}.xml -v $temp -t $temp -a ${node}${cur_time} -p $pres -n $nbeads -m $mass
	python -u $IPI input_${phase}.xml > log.ipi.txt &
	IPI_PID=$!
	sleep 60
	mpirun -np $ngpus $LMP_EXEC -k on g $ngpus -sf kk \
	-pk kokkos newton on neigh half \
	-v address ${node}${cur_time} \
	-v config_file $config_file \
	-in ../../../../../in.mace.mliap.txt &
	LMP_PID=$!
	wait $LMP_PID
	LMP_EXIT=$?
	if [ $LMP_EXIT -ne 0 ]; then kill $IPI_PID 2>/dev/null; fi
	wait $IPI_PID 2>/dev/null
	exit $LMP_EXIT
fi
