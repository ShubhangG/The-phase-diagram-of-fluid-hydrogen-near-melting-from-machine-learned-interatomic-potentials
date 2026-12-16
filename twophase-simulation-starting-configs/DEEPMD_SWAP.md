# Swapping MACE/MLIAP → DeepMD

Everything except the potential and the LAMMPS binary/env can stay the same.

## 1. LAMMPS inputs — replace `pair_style`

In these files:

- `clausius_clapeyron/576atoms/in.mace.mlip.init.solid.txt`
- `clausius_clapeyron/576atoms/in.mace.mlip.init.liquid.txt`
- `twophase/lammps_inputs/in.mace.mlip.NPT.twophase.txt`

Replace:

```lammps
pair_style mliap unified /path/to/M29_....model-mliap_lammps.pt 0
pair_coeff * * H
```

with your DeepMD pair style, e.g. (adjust to your build):

```lammps
pair_style deepmd /path/to/your.pb
pair_coeff * *
```

Keep the rest of the input (NPT fixes, dumps, thermo, run length).

Optional: rename inputs to `in.deepmd.init.solid.txt` etc. and point the slurm scripts at them.

## 2. Slurm scripts — DeepMD LAMMPS env

Edit:

- `clausius_clapeyron/576atoms/slurm_cc_npt.sh`
- `twophase/slurm_gpu_mliap_npt_twophase.sh`

Change:
1. `conda activate ...` / modules to your DeepMD+LAMMPS environment  
2. `LMP_EXEC=...` to your DeepMD-enabled `lmp`  
3. Remove MACE-specific `LD_PRELOAD` / cuequivariance paths if unused  
4. Launch flags: MLIAP used Kokkos (`-k on g 1 -sf kk`). DeepMD often uses a plain or GPU plugin launch — use whatever your DeepMD LAMMPS expects.

## 3. Submit scripts

- `submit_cc_npt.sh` — pressures / T window / job names  
- `twophase/submit_npt_twophase.sh` — `PRESS`, `TEMPS`, partition, account  

Update `ACCOUNT` / `PARTITION` if Ricky is not on `bcqo-delta-gpu`.

## 4. Rundir naming (optional)

MACE runs used `NPT_mliap/{T}/`. For DeepMD you may prefer `NPT_deepmd/{T}/`.
If you rename, also update the glob in `analyse_cc_latent_heat.py` (`NPT_mliap` → `NPT_deepmd`).

## 5. Sanity checks after first DeepMD run

- Thermo means near target T and P  
- For two-phase: solid still layered in \(\rho(z)\) at low T; melts at high T  
- For CC: solid and liquid \(\Delta V\), \(\Delta U\) same sign/order as MACE tables in this repo
