declare -A temps_dic=([1800]=$(seq 180 2 188) [2000]=$(seq 162 2 174) [1700]=$(seq 186 2 198))
declare -A temps_dic=([1800]=$(seq 172 3 179) [1700]="172 175 177 180 185")

phases=(atomic molecular)
ngpus=1
nbeads_dict=([1800]=11 [1700]=12)
for temp in 1800 1700
do
	for p in ${temps_dic[$temp]}
	#for p in $(seq 142 5 170) 
	do
		for mass in $(seq 1 1 3)
		do
			for ph in ${phases[@]}
			do
				numj=5
				jobname=$ph
				case="NPT_mliap_new"
				mkdir -p T$temp/p$p/mass${mass}/$jobname/$case/analysis
				cp T$temp/p$p/mass${mass}/data_$ph.txt T$temp/p$p/mass${mass}/$jobname/$case/data_$ph.txt
				cp T$temp/p$p/mass${mass}/init_$ph.xyz T$temp/p$p/mass${mass}/$jobname/$case/init_$ph.xyz
				cd T$temp/p$p/mass${mass}/$jobname/$case/
				nbeads=`echo 16000/$(($temp*$mass)) | bc -l | awk '{print ($0 == int($0)) ? int($0) : int($0)+1}'`
				#nbeads=${nbeads_dict[$temp]}
				ntasks=16
				JOB=$(sbatch \
				-p gpuA100x4 \
				--gpus=$ngpus \
				-N 1 \
					--ntasks=$ntasks \
					--account=bcqo-delta-gpu \
					--mem=5g \
				-t 01:00:00 \
				--export=ALL,temp=$temp,pres=$p,nbeads=$nbeads,mass=$mass,phase=$ph,ngpus=$ngpus \
				-J Isotop_mass${mass}_${jobname}_${p}_${temp}_576atoms \
				--mail-type=NONE \
				../../../../../slurm_gpu_mliap_rhel9.sh | tr -cd "[0-9]")
				for j in $(seq 1 1 $numj)
				do
					JOB=$(sbatch \
					-p gpuA100x4 \
					-N 1 \
					--gpus=$ngpus \
					--ntasks=$ntasks \
					-t 01:00:00 \
					--account=bcqo-delta-gpu \
					--export=ALL,temp=$temp,pres=$p,nbeads=$nbeads,mass=$mass,phase=$ph,ngpus=$ngpus \
					-J Isotop_mass${mass}_${jobname}_${p}_${temp}_576atoms \
					--mail-type=NONE \
					--dependency=afterany:$JOB \
					--mem=5g \
					../../../../../slurm_gpu_mliap_rhel9.sh | tr -cd "[0-9]")
				done
			cd ../../../../..
			done
		done
	done
done
