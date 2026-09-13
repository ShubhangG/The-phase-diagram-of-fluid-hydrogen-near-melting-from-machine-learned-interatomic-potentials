# LAMMPS native PIMD + MACE ML-IAP on NCSA Delta

Vendored into `M29_LLPT_Quantum_Simulations` for the paper Stage A (native PIMD) campaign.

Shareable production setup for **native** LAMMPS `fix pimd/langevin` (NPT, PILE_L + BZP) with **MACE ML-IAP** / Kokkos on Delta. Intended for Shubhang / Ricky / Ilnur production runs (no i-PI driver).

Folder / submit style mirrors the existing i-PI workflow under  
`/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/360atoms`  
(`submit_*.sh` + chained `sbatch --dependency=afterany` segments).

## Production defaults

| Setting | Default |
|---------|---------|
| Atoms | **360** (`NATOMS=360`; also 576 / 1200) |
| GPUs | **4× A100** (`gpuA100x4`) |
| Walltime | **3:00:00** |
| Host memory | **24g** |
| Beads | 10 (`mpirun -np 10 -partition 10x1`) |
| Timestep | 0.2 fs |
| Steps / segment | 50 000 (= **10 ps**) |
| Chained segments | **5** (= **50 ps** total) |
| Account | `bcqo-delta-gpu` |

360 atoms is the *smallest* system size in this campaign; use **≥4 GPUs** for memory headroom (1200 atoms will not fit on 2–3 A100s).

### System size (`NATOMS`)

```bash
NATOMS=360  ./submit_fix_pimd.sh
NATOMS=576  TEMPS="1700" PRES_LIST="155" ./submit_fix_pimd.sh
NATOMS=1200 TEMPS="1700" PRES_LIST="160" ./submit_fix_pimd.sh
```

Runs land in `runs/<N>atoms/T.../p.../mass.../<phase>/<case>/`.  
Job names look like `PIMD_mass1_170_1600_360atoms_fixpimd`.

### Slurm dependencies (job ID, not job name)

Same as `360atoms/submit_gpu_mliap.sh`: each segment captures the **numeric job ID** from `sbatch`, then the next uses `--dependency=afterany:<that_id>`. Optional `AFTER_JOBID=<id>` makes the first segment wait on an existing job.

### Initial bead conditions

Three bundled cubic LAMMPS data files (one per system size) live in `initial_conditions/`:

```text
initial_conditions/data_atomic_cubic_360.txt
initial_conditions/data_atomic_cubic_576.txt
initial_conditions/data_atomic_cubic_1200.txt
```

`submit_fix_pimd.sh` copies the file for `NATOMS` into every case as `data.bead01` … `data.bead10` (same snapshot on all beads at t=0, for every T/P). NPT then drives temperature and pressure. Later segments continue from `restart.pimd.*`.

## Production LAMMPS binary (Delta)

```text
/work/hdd/bcqo/shubhanggoswami/lammps-mace-mliap-rh9-replica/build-rhel9-replica/lmp
```

This is Ilnur’s MACE/ML-IAP Kokkos build **recompiled with `PKG_REPLICA=ON`** (required for `fix pimd/langevin`). Do **not** overwrite Ilnur’s original  
`/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/build-rhel9/lmp`.

Override with `LMP_BUILD=/path/to/build-dir` when submitting.

MACE model (default):

```text
/work/hdd/bcqo/isaitov/HYDROGEN/M29_elite_LLPT-07-29-2025.model-mliap_lammps.pt
```

Override with `MODEL_PATH=...`.

Conda env (shared on Delta): `lammps-mliap-rhel9`  
ML-IAP Python helpers: `/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9/python`

## What to enable when building LAMMPS

Minimum CMake flags (see `build/gpu-build-replica.sh`):

```bash
-D BUILD_MPI=ON
-D BUILD_OMP=ON
-D BUILD_SHARED_LIBS=ON
-D PKG_KOKKOS=ON
-D Kokkos_ENABLE_CUDA=ON
-D Kokkos_ENABLE_SERIAL=ON
-D Kokkos_ARCH_AMPERE80=ON          # A100
-D Kokkos_ARCH_ZEN3=ON              # Delta CPU
-D PKG_ML-IAP=ON
-D MLIAP_ENABLE_PYTHON=ON
-D PKG_ML-SNAP=ON                   # often pulled with ML-IAP stacks
-D PKG_PYTHON=ON
-D PKG_MISC=ON
-D PKG_REPLICA=ON                   # REQUIRED for fix pimd/langevin
```

Modules used on Delta (RHEL9) for **production Slurm jobs**: `cuda/12.9`, `gcc-native/13.2`, `nvhpc-hpcx-cuda12/26.5` (see `slurm_fix_pimd_rhel9.sh`). Older build scripts may still mention `cuda/12.8` / NVHPC 25.3 — prefer matching the current Slurm module stack.

Verify after build:

```bash
strings $LMP_BUILD/lmp | grep -q 'pimd/langevin' && echo OK
```

Rebuild on a GPU node: `sbatch build/sbatch_build_replica.sh` (edit paths inside if needed).

## Repo layout

```text
in.pimd_langevin.mliap            # fresh start
in.pimd_langevin.continue.mliap   # chained segment (read_restart)
slurm_fix_pimd_rhel9.sh           # job body (modules + mpirun)
submit_fix_pimd.sh                # loop T/p + chain NSEGS jobs
scripts/
  prepare_bead_ics.sh             # optional: build data.bead* by hand
  prepare_bead_data.py            # optional: i-PI extxyz → data.bead*
  lammps_pimd_to_csv.py           # thermo → i-PI-like CSV
  merge_segment_csvs.py           # stitch seg CSVs after a full chain
initial_conditions/
  data_atomic_cubic_360.txt       # bundled ICs (one per system size)
  data_atomic_cubic_576.txt
  data_atomic_cubic_1200.txt
build/
  gpu-build-replica.sh
  sbatch_build_replica.sh
docs/TROUBLESHOOTING.md
```

## Quick start (production)

From a clone on Delta (or the shared copy under `/work/hdd/bcqo/shubhanggoswami/lammps-pimd-mace-delta`):

```bash
cd /work/hdd/bcqo/shubhanggoswami/lammps-pimd-mace-delta   # or your clone
chmod +x submit_fix_pimd.sh slurm_fix_pimd_rhel9.sh scripts/*.sh

# Optional dry run (prints IC source + dependency chain, no sbatch)
DRY_RUN=1 NATOMS=360 TEMPS="1600" PRES_LIST="170" ./submit_fix_pimd.sh

# Submit: 360 atoms, T1600 / 170 GPa / atomic / 5×10 ps on 4 GPUs
NATOMS=360 TEMPS="1600" PRES_LIST="170" PHASE=atomic NSEGS=5 ./submit_fix_pimd.sh

# Several pressures
TEMPS="1600" PRES_LIST="170 180" NSEGS=5 ./submit_fix_pimd.sh
```

Case directories:

```text
runs/360atoms/T1600/p170/mass1/atomic/NPT_fix_pimd_mliap/
  data.bead01 … data.bead10   # from initial_conditions/data_atomic_cubic_360.txt
  data_atomic_cubic.txt
  case_meta.txt
  restart.pimd.*              # after first segment
  logs/seg1/ …
  analysis/lammps_pimd_thermo_seg*.csv
```

### Launch pattern (do not change casually)

```bash
mpirun -np 10 $LMP \
  -partition 10x1 \
  -k on g 4 -sf kk \
  -pk kokkos newton on neigh half \
  -v temp_K … -v press_bar … -v nsteps … -v seed … -v model_path … \
  -in in.pimd_langevin.mliap
```

Pressure in the input is **bars**: `P_bar = P_GPa × 10000`.

## Analysis

```bash
# After a segment (also run automatically at job end):
python3 scripts/lammps_pimd_to_csv.py /path/to/case \
  -o /path/to/case/analysis/lammps_pimd_thermo.csv

# After all segments finish:
python3 scripts/merge_segment_csvs.py /path/to/case/analysis
```

CSV columns match i-PI scalars:  
`step, time[ps], conserved[eV], potential[eV], kinetic_cv[eV], temperature[K], pressure_cv[MPa]`  
with `temperature = 2·kinetic_cv / (3 N k_B)`.

## Critical Delta gotchas

1. **Never** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — multi-GPU MACE-in-LAMMPS segfaults.
2. Keep the entire `fix pimd/langevin …` command on **one line** (or use `&` continuations, not `\`).
3. Single-node UCX: `UCX_TLS=sm,cuda_copy`. Multi-node: add `tcp` (`sm,self,cuda_copy,tcp`).
4. Keep `LD_PRELOAD=…/libcublasLt.so.12` from the conda PyTorch tree.
5. Memory: ~4–5 GiB/bead concurrent on A100; 10 beads need **≥2** A100s, prefer **4** for production / larger N.

More detail: [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).

## Contacts

- Production binary / this workflow: Shubhang (`ShubhangG`)
- Base MACE ML-IAP LAMMPS tree / conda: Ilnur (`/work/hdd/bcqo/isaitov/lammps-mace-mliap-rh9`)
