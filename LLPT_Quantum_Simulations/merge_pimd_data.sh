#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --job-name=merge_results_PIMD
#SBATCH --output=PIMD_data_merge.%j.out
#SBATCH --error=PIMD_data_merge_error.%j.err
#SBATCH --account=bcqo-delta-cpu
#SBATCH --partition=cpu
source /projects/bcqo/shubhanggoswami/mace_physice/bin/activate
cd /work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms
declare -A temps_dic=([1800]=$(seq 180 2 188) [2000]=$(seq 162 2 174) [1700]=$(seq 186 2 198))
#nbeads_dict=([1800]=11 [1700]=12)
phases=(atomic molecular)
for temp in 1800 1700
do
	#for p in ${temps_dic[$temp]}
	for p in $(seq 140 5 170) 
	do
		for mass in $(seq 1 1 3)
		do
			for ph in ${phases[@]}
			do
			# if mass is 1, then use NPT_mliap_2 else use NPT_mliap_new
			# if [ $mass -eq 1 ]; then
			# 	case="NPT_mliap_2"
			# 	nbeads=${nbeads_dict[$temp]}
			# else
			# 	case="NPT_mliap_new"
			# 	nbeads=`echo 16000/$(($temp*$mass)) | bc -l | awk '{print ($0 == int($0)) ? int($0) : int($0)+1}'`
			# fi
			case="NPT_mliap_new"
			nbeads=`echo 16000/$(($temp*$mass)) | bc -l | awk '{print ($0 == int($0)) ? int($0) : int($0)+1}'`
			python merge_PIMD_results.py -p $p -t $temp -n $nbeads -f $ph -m $mass -c $case
			done
		done
	done
done