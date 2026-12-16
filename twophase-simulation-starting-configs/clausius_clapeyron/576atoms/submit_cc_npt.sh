#!/bin/bash
# Submit Clausius-Clapeyron solid/liquid NPT scans (576 atoms, M29 MLIAP)
# Triple point: P=185 GPa, T=1796 K; melting slope dP/dT = -0.217 GPa/K
set -euo pipefail
cd "$(dirname "$0")"

P_TP=185
T_TP=1796
DPDT=-0.217   # GPa/K

pressures=(200 220 240)
phases=(solid liquid)
ngpus=1
ntasks=16
partition=gpuA100x4
account=bcqo-delta-gpu
wall=01:00:00

# Write melting-line plan
{
  echo "# Clausius-Clapeyron NPT plan (576 atoms, M29 classical MLIAP)"
  echo "# Triple point: P_tp=${P_TP} GPa, T_tp=${T_TP} K"
  echo "# Melting slope: dP/dT = ${DPDT} GPa/K"
  echo "# Tm(P) = T_tp + (P - P_tp) / (dP/dT)"
  echo "# Window: Tm ± 50 K, step 20 K; runtime 5 ps NPT each"
  echo "# liquid seed: M29/576atoms/p225/liquid/NPT_mliap/2000/dump.100000.atom"
  echo "#"
  echo "# P_GPa  Tm_K  temperatures"
} > melting_line_plan.txt

submitted=0
for P in "${pressures[@]}"; do
  Tm=$(python3 -c "print(round(${T_TP} + (${P} - ${P_TP}) / (${DPDT})))")
  # Tm ± 50, step 20
  temps=()
  for ((t=Tm-50; t<=Tm+50; t+=20)); do
    temps+=("$t")
  done
  echo "${P}  ${Tm}  ${temps[*]}" | tee -a melting_line_plan.txt

  for phase in "${phases[@]}"; do
    for temp in "${temps[@]}"; do
      rundir="p${P}/${phase}/NPT_mliap/${temp}"
      mkdir -p "${rundir}/analysis"
      # skip if already finished
      if [[ -f "${rundir}/data.final" ]]; then
        echo "SKIP (done): ${rundir}"
        continue
      fi
      cd "${rundir}"
      JOB=$(sbatch \
        -p "${partition}" \
        --gpus="${ngpus}" \
        -N 1 \
        --mem=10g \
        --ntasks="${ntasks}" \
        --account="${account}" \
        -t "${wall}" \
        --export=ALL,temp="${temp}",press="${P}",phase="${phase}",ntasks="${ntasks}",ngpus="${ngpus}" \
        -J "CC576_M29_p${P}_T${temp}_${phase}" \
        --mail-type=NONE \
        ../../../../slurm_cc_npt.sh | tr -cd '0-9')
      echo "SUBMITTED job ${JOB}: p${P} T${temp} ${phase}"
      submitted=$((submitted + 1))
      cd ../../../..
    done
  done
done

echo "Submitted ${submitted} jobs."
echo "Plan written to melting_line_plan.txt"
