# 360 @ 1800 K — Stage A cubic `fix pimd` analysis

Burn-in **2.0 ps**, block length **0.5 ps**. All 13 pressures completed 50 000 steps (~10 ps).
Slurm marked FAILED (exit 2) after MD because post-run CSV helper failed; thermo logs are complete — CSVs regenerated here.

**Tanh fit:** $P_t = 161.52 \pm 0.13$ GPa, $D=0.0126$, $\alpha=0.530$, $\kappa=0.0016$, $\rho_t=0.4983$, RMSE=0.0014
- vs classical 360@1800 $P_t\approx184.6$: $\Delta P = -23.1$ GPa
- vs prior noncubic i-PI $P_t\sim161.7$: $\Delta = -0.2$ GPa

| P_nom | ⟨P⟩ ± SEM | ⟨ρ⟩ ± SEM | ⟨T_cv⟩ | bimod | n_blk |
|---:|---:|---:|---:|---:|---:|
| 150 | 150.07 ± 0.040 | 0.46772 ± 0.00015 | 2101 | 0.50 | 16 |
| 154 | 154.00 ± 0.042 | 0.47362 ± 0.00020 | 2099 | 0.76 | 16 |
| 156 | 155.96 ± 0.039 | 0.47725 ± 0.00029 | 2095 | 0.76 | 16 |
| 158 | 158.02 ± 0.033 | 0.48074 ± 0.00041 | 2092 | 0.53 | 16 |
| 160 | 160.03 ± 0.037 | 0.48700 ± 0.00115 | 2077 | 1.00 | 16 |
| 161 | 161.05 ± 0.032 | 0.49590 ± 0.00194 | 2048 | 1.00 | 16 |
| 162 | 162.03 ± 0.049 | 0.49788 ± 0.00215 | 2046 | 1.00 | 16 |
| 163 | 163.07 ± 0.046 | 0.51089 ± 0.00071 | 2000 | 1.00 | 16 |
| 164 | 163.98 ± 0.034 | 0.51261 ± 0.00035 | 1999 | 1.00 | 16 |
| 166 | 166.00 ± 0.029 | 0.51764 ± 0.00034 | 1990 | 0.75 | 16 |
| 168 | 167.97 ± 0.035 | 0.52111 ± 0.00020 | 1986 | 0.52 | 16 |
| 170 | 170.04 ± 0.036 | 0.52435 ± 0.00021 | 1984 | 0.51 | 16 |
| 172 | 171.99 ± 0.040 | 0.52745 ± 0.00021 | 1981 | 0.75 | 16 |

Plots: `eos_rho_vs_P.png`, `density_p*.png` (near transition).
Artifacts: `/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/stageA_llpt_line/analysis_360_T1800`
