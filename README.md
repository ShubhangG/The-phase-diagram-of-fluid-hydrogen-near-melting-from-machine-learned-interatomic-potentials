# M29 LLPT Quantum Simulations

Path-integral molecular dynamics (PIMD) simulations for M29 hydrogen liquid–liquid phase transition (LLPT) at 576 atoms, using i-PI with MACE ML-IAP.

## Contents

- **Python scripts**
  - `gen_xyz.py` – Generate initial XYZ structures for atomic/molecular phases
  - `edit_xml.py` – Edit i-PI input XML (nbeads, temp, pressure, mass, etc.)
  - `merge_PIMD_results.py` – Merge simulation.out and force/position files across restarts
  - `PIMD_eos_for_plotting.py` – Load merged CSVs, reblock, and plot EoS (density, KE, volume vs pressure)
  - `quantum_correction.py` – Self-consistent quantum correction from PIMD fit parameters

- **Input files**
  - `input_atomic.xml`, `input_molecular.xml` – i-PI templates for atomic/molecular phases
  - `input.restart.xml` – Restart template
  - `in.mace.mliap.txt` – LAMMPS ML-IAP input

- **Slurm / shell**
  - `slurm_gpu_mliap_rhel9.sh` – SLURM job script for i-PI + LAMMPS on GPU
  - `submit_gpu_mliap.sh` – Submit jobs for multiple T, P, mass, phase
  - `merge_pimd_data.sh` – Batch merge PIMD results
  - `rsync_192atoms.sh` – Rsync helper for 192-atom runs

## Setup

1. **Environment**
   ```bash
   source /projects/bcqo/shubhanggoswami/mace_physice/bin/activate
   ```
   (Adjust path for your environment.)

2. **Paths**
   Scripts use hardcoded paths under `/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/`. Update these in:
   - `merge_PIMD_results.py` – `data_path()`
   - `PIMD_eos_for_plotting.py` – `gen_path()`, CSV paths
   - `quantum_correction.py` – `BASE`, `FIT_TABLE`, `DPDX_FILE`, `DELTA_F2_V_FILE`, `PIMD_FIT_PARAMS`

3. **External data**
   - `quantum_correction.py` expects:
     - `Fit_table_576_atoms.txt` – classical transition pressure Pt vs T
     - `576atoms_dpdx_all_newdata.txt` – dP/dx vs T
     - `EoS_plots_quantum/straight_line_fit_params.txt` – PIMD linear fit parameters (from `PIMD_eos_for_plotting.py`)

## Workflow

1. Generate XYZs with `gen_xyz.py`
2. Submit jobs with `submit_gpu_mliap.sh` (uses `slurm_gpu_mliap_rhel9.sh`)
3. Merge results with `merge_pimd_data.sh` (calls `merge_PIMD_results.py`)
4. Plot EoS with `PIMD_eos_for_plotting.py` → outputs in `EoS_plots_quantum/`
5. Run `quantum_correction.py` → outputs `quantum_correction_results.txt`

## License

MIT (or as specified by the project)
