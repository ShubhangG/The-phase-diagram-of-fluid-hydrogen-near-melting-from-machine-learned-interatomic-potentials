# Sharing package: M29 melting / two-phase → DeepMD (for Ricky)

This repo packages **starting configurations**, **submit/slurm scripts**, and **LAMMPS inputs**
for two workflows Shubhang ran with **MACE/MLIAP**, so Ricky can reproduce them with **DeepMD**.

```
M29_melting_share_ricky/
├── README.md                 (this file)
├── DEEPMD_SWAP.md            how to swap MACE → DeepMD
├── clausius_clapeyron/       solid + liquid separate NPT → latent heat / dP/dT
│   └── 576atoms/
└── twophase/                 2048-atom solid|liquid slab coexistence NPT
    ├── configs/data.twophase.relaxed.txt
    ├── submit_npt_twophase.sh
    ├── slurm_gpu_mliap_npt_twophase.sh
    └── lammps_inputs/
```

---

## 1. Clausius–Clapeyron (`clausius_clapeyron/576atoms`)

**Goal:** separate solid and liquid NPT at fixed P, extract ΔU, ΔV → latent heat and melting slope.

| Item | Path |
|------|------|
| Solid / liquid starters | `p{200,220,240}/data_solid.txt`, `data_liquid.txt` |
| Submit | `submit_cc_npt.sh` |
| Slurm | `slurm_cc_npt.sh` |
| LAMMPS inputs | `in.mace.mlip.init.solid.txt`, `in.mace.mlip.init.liquid.txt` |
| Melting window plan | `melting_line_plan.txt` |
| Analysis | `analyse_cc_latent_heat.py` |
| Example MACE results | `clausius_clapeyron_latent_heat.txt`, `576atoms_CC_input_P*.txt`, `p*/P*_U_V_vs_T.png` |

**Melting line used for the T window**
- Triple point: 185 GPa, 1796 K  
- Slope: \(dP/dT = -0.217\) GPa/K  
- Pressures: 200, 220, 240 GPa  
- Temps: \(T_m(P)\pm 50\) K, step 20 K; **5 ps** NPT each  

```bash
cd clausius_clapeyron/576atoms
bash submit_cc_npt.sh          # after DeepMD edits to slurm + pair_style
python analyse_cc_latent_heat.py
```

---

## 2. Two-phase coexistence (`twophase/`)

**Goal:** start from a **frozen-closed** solid+liquid slab (2048 atoms) and run anisotropic NPT
to see freeze vs melt vs T.

| Item | Path |
|------|------|
| Starting config | `configs/data.twophase.relaxed.txt` |
| Submit | `submit_npt_twophase.sh` |
| Slurm | `slurm_gpu_mliap_npt_twophase.sh` |
| LAMMPS input | `lammps_inputs/in.mace.mlip.NPT.twophase.txt` |

```bash
cd twophase
PRESS=225 TEMPS="$(seq 1400 100 1800)" bash submit_npt_twophase.sh
PRESS=200 TEMPS="$(seq 1500 100 1800)" bash submit_npt_twophase.sh
```

**Important:** do not warm-equilibrate the closed cell at coexistence T before NPT
(that biases liquid). Recreate velocities at the target T in the NPT input (already done).

---

## 3. What is *not* included

- Trajectory dumps / restarts from finished MACE runs (large; not needed to *start* DeepMD)
- Full two-phase *construction* pipeline (melt, tile, stack) — only the production start config
- DeepMD model files / DeepMD LAMMPS binary (Ricky provides those)

---

## 4. Cluster notes (Delta / MACE as shipped)

Scripts currently assume:
- Partition `gpuA100x4`, account `bcqo-delta-gpu`
- Conda env `lammps-mliap-rhel9`
- LAMMPS: `/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/build-rhel9/lmp`
- Model: `/work/hdd/bcqo/isaitov/HYDROGEN/M29_elite_LLPT-07-29-2025.model-mliap_lammps.pt`

Change these for DeepMD — see `DEEPMD_SWAP.md`.
