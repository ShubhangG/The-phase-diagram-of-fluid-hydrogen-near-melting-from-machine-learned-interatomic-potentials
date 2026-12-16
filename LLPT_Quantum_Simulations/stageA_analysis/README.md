# Stage A analysis (native LAMMPS PIMD)

Scripts and tables for tanh EoS fits and the quantum LLPT pressure line from `fix pimd/langevin` NPT isotherms.

## Scripts

- `analyze_fix_pimd_isotherm.py` – block-average ⟨ρ⟩(P), tanh fit → Pt, Δ, α, κ
- `build_deuterium_llpt_line.py` – assemble multi-size / multi-T Pt line

Paths inside the scripts often point at production trees under  
`/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/`. Edit those before running.

## Tables

- `combined_tanh/quantum_Pt_line.txt` – primary Pt line for paper plots
- `combined_tanh/quantum_Pt_line_576_T2100.txt` – 576@2100 K refit entry
- `combined_tanh/Fit_table_1200_atoms_quantum.txt`
- `combined_tanh/scaling_Dalpha_over_Nkappa_mass1.txt`
- `combined_tanh/table.md`

Example per-isotherm summaries live under `analysis_*_T*/`.
