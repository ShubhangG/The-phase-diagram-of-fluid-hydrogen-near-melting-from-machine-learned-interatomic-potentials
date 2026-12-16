# Stage A — updated cubic \(P_t\) table

LAMMPS fills replace i-PI only on 576@1600, 360@1800, 576@2000. 1200@1600 still missing.

| N | 1600 | 1700 | 1800 | 2000 |
|--:|-----:|-----:|-----:|-----:|
| 360 | 175.7 (i) | 167.7 (i) | 161.5 (L) | 149.5 (i) |
| 576 | 175.2 (L) | 168.1 (i) | 161.4 (i) | 149.1 (L) |
| 1200 | 174.5 (L) | 167.9 (i) | 161.1 (i) | — |

`(L)` = native LAMMPS cubic 10 ps; `(i)` = i-PI cubic-pref (Phase 1).

Plots in `M29-quantum/combined_plots/quantum_EoS_fits_mass1_{T}K.png` and `stageA_llpt_line/combined_tanh/`.
