# M29 LLPT Quantum Simulations

Path-integral MD (PIMD) workflows used for the M29 hydrogen liquid–liquid phase transition (LLPT) paper results.

Two driver stacks are included:

1. **i-PI + LAMMPS ML-IAP** (legacy / early paper runs, mainly 576 atoms)
2. **Native LAMMPS `fix pimd/langevin`** (Stage A production: 360 / 576 / 1200 atoms, NPT and NVT)

## Layout

```text
.                                  # i-PI workflow (root)
lammps_fix_pimd/                   # native LAMMPS PIMD toolkit (Stage A)
stageA_analysis/                   # tanh EoS fits, Pt line, scaling tables
```

---

## 1. Native LAMMPS PIMD (`lammps_fix_pimd/`)

Production setup for **`fix pimd/langevin`** (PILE_L + BZP) with MACE ML-IAP / Kokkos on NCSA Delta. No i-PI driver.

See **`lammps_fix_pimd/README.md`** for full details. Short version:

| Setting | Default |
|---------|---------|
| Atoms | 360 / 576 / 1200 (`NATOMS=…`) |
| Beads | 10 |
| Timestep | 0.2 fs |
| Segment | 50 000 steps (= 10 ps), chained via Slurm dependencies |
| GPUs | ≥4× A100 for 360+; 1200 needs memory headroom |

```bash
cd lammps_fix_pimd
NATOMS=360 TEMPS="2000" PRES_LIST="150" ./submit_fix_pimd.sh
```

Key files:

- `in.pimd_langevin.mliap` / `in.pimd_langevin.continue.mliap` – NPT PIMD start / continue
- `in.pimd_langevin.nvt.mliap` / `in.classical_nvt.mliap` – NVT PIMD vs classical pressure compare
- `submit_fix_pimd.sh`, `slurm_fix_pimd_rhel9.sh` – NPT submission
- `slurm_pimd_nvt_*.sh`, `slurm_classical_nvt_rhel9.sh` – NVT jobs
- `initial_conditions/data_atomic_cubic_{360,576,1200}.txt` – cubic bead ICs
- `scripts/lammps_pimd_to_csv.py`, `merge_segment_csvs.py` – thermo → CSV for analysis

**LAMMPS binary** (Delta, `PKG_REPLICA=ON`):

```text
/work/hdd/bcqo/shubhanggoswami/lammps-mace-mliap-rh9-replica/build-rhel9-replica/lmp
```

Override with `LMP_BUILD=…`. Modules on Delta RHEL9 currently use `cuda/12.9` + `nvhpc-hpcx-cuda12/26.5` (see Slurm scripts). Marsaglia seeds must satisfy `1 ≤ seed ≤ 900000000` (submit script folds large seeds).

---

## 2. Stage A analysis (`stageA_analysis/`)

Tanh EoS fits and LLPT pressure line from native PIMD isotherms (mass=1 deuterium convention in tables).

- `analyze_fix_pimd_isotherm.py` – block-average density vs *P*, tanh fit → Pt, Δρ, α, κ
- `build_deuterium_llpt_line.py` – assemble `quantum_Pt_line.txt` across sizes / T
- `combined_tanh/quantum_Pt_line.txt` – paper Pt line
- `combined_tanh/Fit_table_1200_atoms_quantum.txt`, `scaling_Dalpha_over_Nkappa_mass1.txt`
- `analysis_*_{T}/` – example summaries (`summary.md`, `tanh_fit.json`, `eos_block_avg.csv`)

Typical flow after NPT PIMD segments finish:

```bash
source /projects/bcqo/shubhanggoswami/mace_physice/bin/activate
python stageA_analysis/analyze_fix_pimd_isotherm.py   # edit paths / CLI as needed
python stageA_analysis/build_deuterium_llpt_line.py
```

Scripts may still point at production trees under `LLPT_Scan/M29-quantum/`; adjust paths for your checkout.

---

## 3. i-PI workflow (repository root)

Earlier PIMD runs driven by i-PI with LAMMPS ML-IAP forces (576-atom campaign).

### Scripts

| File | Role |
|------|------|
| `gen_xyz.py` | Initial XYZ (atomic / molecular) |
| `edit_xml.py` | Edit i-PI XML (nbeads, T, P, mass, …) |
| `merge_PIMD_results.py` | Merge `simulation.out` / force / position across restarts |
| `PIMD_eos_for_plotting.py` | Reblock merged CSVs; plot EoS (synced from 576-atom production) |
| `quantum_correction.py` | Self-consistent quantum correction from PIMD fit params |
| `merge_pimd_data.sh` | Batch merge helper |
| `submit_gpu_mliap.sh` / `slurm_gpu_mliap_rhel9.sh` | Submit i-PI + LAMMPS GPU jobs |

### Inputs

- `input_atomic.xml`, `input_molecular.xml`, `input.restart.xml`
- `in.mace.mliap.txt` – LAMMPS ML-IAP force client

### Workflow

1. Generate XYZs with `gen_xyz.py`
2. Submit with `submit_gpu_mliap.sh`
3. Merge with `merge_pimd_data.sh` → `merge_PIMD_results.py`
4. Plot with `PIMD_eos_for_plotting.py` → `EoS_plots_quantum/`
5. Optional: `quantum_correction.py`

Many scripts still reference `/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/…`. Update paths for your environment.

---

## Environment

```bash
source /projects/bcqo/shubhanggoswami/mace_physice/bin/activate
```

Native PIMD Slurm jobs also use the shared `lammps-mliap-rhel9` conda stack on Delta (see `lammps_fix_pimd/README.md`).

## License

MIT (or as specified by the project)
