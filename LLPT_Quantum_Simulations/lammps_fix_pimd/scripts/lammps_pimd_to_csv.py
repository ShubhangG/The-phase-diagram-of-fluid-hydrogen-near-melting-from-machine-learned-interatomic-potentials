#!/usr/bin/env python3
"""Convert LAMMPS fix pimd/langevin thermo logs to an i-PI-like CSV.

i-PI simulation.out / merged_simulation.csv columns (scalars we can match):
  step, time{ps}, conserved{eV}, potential{eV}, kinetic_cv{eV},
  temperature{K}, pressure_cv{MPa}
plus optional volume / density helpers.

Stress tensor and cell_h are omitted (recoverable from dump files). Extra
LAMMPS estimators (primitive / virial / MD) are kept as optional columns.

Usage:
  python lammps_pimd_to_csv.py /path/to/case_dir
  python lammps_pimd_to_csv.py /path/to/case_dir --log-glob 'log.lammps.smoke2g.*'
  python lammps_pimd_to_csv.py /path/to/case_dir -o out.csv --dt 0.0002 --thermo-every 10
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

# metal units
KB_EV_PER_K = 8.617333262145e-5  # eV/K
BAR_TO_MPA = 0.1
N_ATOMS_DEFAULT = 360

# thermo_style custom step temp f_1[*] vol press
# f_1 indices (1-based in thermo) for NPT isotropic, from fix_pimd_langevin.cpp:
#  1 ke_bead, 2 se_bead, 3 pe_bead, 4 tote,
#  5 t_prim, 6 t_vir, 7 t_cv, 8 p_prim, 9 p_md, 10 p_cv,
#  11 vw, 12 barostat_ke, 13 Pext*V, 14 -kT ln V, 15 totenthalpy
COL = {
    "step": 0,
    "temp_md": 1,
    "ke_bead": 2,       # f_1[1]
    "spring": 3,        # f_1[2]
    "pe_bead": 4,       # f_1[3]
    "tote": 5,          # f_1[4]
    "kinetic_prim": 6,  # f_1[5]
    "kinetic_vir": 7,   # f_1[6]
    "kinetic_cv": 8,    # f_1[7]  <-- matches i-PI kinetic_cv (eV)
    "pressure_prim": 9, # f_1[8]  bars
    "pressure_md": 10,  # f_1[9]
    "pressure_cv": 11,  # f_1[10] <-- matches i-PI pressure_cv after bar→MPa
    "vw": 12,           # f_1[11]
    "barostat_ke": 13,  # f_1[12]
    "pext_v": 14,       # f_1[13]
    "pv_entropy": 15,   # f_1[14]
    "conserved": 16,    # f_1[15] totenthalpy
    "volume": 17,
    "press_raw": 18,
}


def _parse_thermo_block(lines: list[str]) -> np.ndarray | None:
    rows: list[list[float]] = []
    started = False
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("Step"):
            started = True
            continue
        if s.startswith("Loop time") or s.startswith("Performance"):
            break
        if not started:
            continue
        if s[0] in "#-" or s.startswith("WARNING") or s.startswith("ERROR"):
            continue
        toks = s.split()
        try:
            rows.append([float(x) for x in toks])
        except ValueError:
            if rows:
                break
            continue
    if not rows:
        return None
    ncol = min(len(r) for r in rows)
    return np.asarray([r[:ncol] for r in rows], dtype=float)


def load_bead_arrays(case_dir: Path, log_glob: str) -> list[np.ndarray]:
    logs = sorted(case_dir.glob(log_glob))
    if not logs:
        # fall back to production naming
        logs = sorted(case_dir.glob("log.lammps.[0-9]*"))
    if not logs and (case_dir / "log.lammps").is_file():
        logs = [case_dir / "log.lammps"]
    if not logs:
        raise FileNotFoundError(f"No logs matching {log_glob!r} (or log.lammps*) in {case_dir}")

    arrays: list[np.ndarray] = []
    for lp in logs:
        arr = _parse_thermo_block(lp.read_text(errors="replace").splitlines())
        if arr is None or arr.size == 0:
            print(f"WARNING: no thermo rows in {lp.name}", file=sys.stderr)
            continue
        if arr.shape[1] < 19:
            raise RuntimeError(
                f"{lp.name}: expected ≥19 thermo columns (NPT iso), got {arr.shape[1]}"
            )
        arrays.append(arr)
    if not arrays:
        raise RuntimeError(f"No thermo parsed under {case_dir}")
    return arrays


def to_ipi_like(
    arrays: list[np.ndarray],
    *,
    dt_ps: float,
    n_atoms: int,
) -> dict[str, np.ndarray]:
    n = min(a.shape[0] for a in arrays)
    arrays = [a[:n] for a in arrays]
    ref = arrays[0]

    step = ref[:, COL["step"]]
    time_ps = step * dt_ps

    # Potential: average over beads (same convention as compare_ipi_vs_lammps_pimd.py)
    pe = np.stack([a[:, COL["pe_bead"]] for a in arrays], axis=0).mean(axis=0)

    # Ring-polymer estimators are global (identical on every partition)
    kinetic_cv = ref[:, COL["kinetic_cv"]]
    pressure_cv_bar = ref[:, COL["pressure_cv"]]
    pressure_cv_mpa = pressure_cv_bar * BAR_TO_MPA
    conserved = ref[:, COL["conserved"]]
    volume = ref[:, COL["volume"]]

    # Instantaneous centroid-virial temperature from KE estimator
    # T = 2 * KE / (3 N kB)   [matches i-PI temperature column]
    temperature = 2.0 * kinetic_cv / (3.0 * n_atoms * KB_EV_PER_K)

    # Cubic cell edge from volume (xx=yy=zz); off-diagonals left as 0
    cell = np.cbrt(np.maximum(volume, 0.0))

    return {
        # i-PI-matched scalars
        "step": step,
        "time": time_ps,
        "conserved": conserved,
        "potential": pe,
        "kinetic_cv": kinetic_cv,
        "temperature": temperature,
        "pressure_cv": pressure_cv_mpa,
        # helpers (not in i-PI header, but useful)
        "volume": volume,
        "density": n_atoms / volume,
        "cell_xx": cell,
        "cell_yy": cell,
        "cell_zz": cell,
        # extra LAMMPS estimators (eV / MPa)
        "kinetic_prim": ref[:, COL["kinetic_prim"]],
        "kinetic_vir": ref[:, COL["kinetic_vir"]],
        "pressure_prim": ref[:, COL["pressure_prim"]] * BAR_TO_MPA,
        "pressure_md": ref[:, COL["pressure_md"]] * BAR_TO_MPA,
        "spring_energy": ref[:, COL["spring"]],
        "temp_md_raw": ref[:, COL["temp_md"]],  # P*T ring polymer MD temp
    }


IPI_COLUMNS = [
    "step",
    "time",
    "conserved",
    "potential",
    "kinetic_cv",
    "temperature",
    "pressure_cv",
]

EXTRA_COLUMNS = [
    "volume",
    "density",
    "cell_xx",
    "cell_yy",
    "cell_zz",
    "kinetic_prim",
    "kinetic_vir",
    "pressure_prim",
    "pressure_md",
    "spring_energy",
    "temp_md_raw",
]


def write_csv(path: Path, data: dict[str, np.ndarray], *, ipi_only: bool) -> None:
    cols = list(IPI_COLUMNS) if ipi_only else list(IPI_COLUMNS) + list(EXTRA_COLUMNS)
    n = len(data["step"])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            w.writerow([f"{data[c][i]:.10g}" for c in cols])


def write_ipi_numeric(path: Path, data: dict[str, np.ndarray]) -> None:
    """Headerless CSV matching your merged_simulation.csv layout for the 7 scalars.
    Stress (6) and cell_h (6) filled with NaN / cubic-cell estimate so column count is 19.
    """
    n = len(data["step"])
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        for i in range(n):
            row = [
                data["step"][i],
                data["time"][i],
                data["conserved"][i],
                data["potential"][i],
                data["kinetic_cv"][i],
                data["temperature"][i],
                data["pressure_cv"][i],
                # stress_cv placeholders (Pxx..Pyz) — not available from thermo
                *(float("nan"),) * 6,
                # cell_h: cubic estimate from V^{1/3}, off-diag 0
                data["cell_xx"][i],
                data["cell_yy"][i],
                data["cell_zz"][i],
                0.0,
                0.0,
                0.0,
            ]
            w.writerow([f"{x:.10g}" if x == x else "" for x in row])  # NaN → blank


def infer_dt(case_dir: Path) -> float:
    for name in ("in.pimd_langevin.mliap", "in.pimd_langevin.smoke2g", "in.pimd_langevin.smoke"):
        p = case_dir / name
        if p.is_file():
            m = re.search(r"^timestep\s+([0-9.eE+-]+)", p.read_text(), re.M)
            if m:
                return float(m.group(1))
    return 0.0002


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_dir", type=Path, help="Directory with log.lammps.* files")
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="Output CSV path (default: <case_dir>/analysis/lammps_pimd_thermo.csv)")
    ap.add_argument("--log-glob", default="log.lammps.[0-9]*",
                    help="Glob for per-bead logs (default: log.lammps.[0-9]*)")
    ap.add_argument("--dt", type=float, default=None, help="Timestep in ps (default: read from input or 0.0002)")
    ap.add_argument("--n-atoms", type=int, default=N_ATOMS_DEFAULT)
    ap.add_argument("--ipi-only", action="store_true",
                    help="Write only the 7 i-PI scalar columns")
    ap.add_argument("--ipi-numeric", type=Path, default=None,
                    help="Also write a headerless 19-col numeric CSV (i-PI merged layout)")
    args = ap.parse_args()

    case_dir = args.case_dir.resolve()
    dt = args.dt if args.dt is not None else infer_dt(case_dir)
    arrays = load_bead_arrays(case_dir, args.log_glob)
    data = to_ipi_like(arrays, dt_ps=dt, n_atoms=args.n_atoms)

    out = args.output
    if out is None:
        out_dir = case_dir / "analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "lammps_pimd_thermo.csv"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)

    write_csv(out, data, ipi_only=args.ipi_only)
    print(f"Wrote {out}  ({len(data['step'])} rows, dt={dt} ps)")
    print(
        "Columns match i-PI: step, time[ps], conserved[eV], potential[eV], "
        "kinetic_cv[eV], temperature[K], pressure_cv[MPa]"
    )

    if args.ipi_numeric is not None:
        args.ipi_numeric.parent.mkdir(parents=True, exist_ok=True)
        write_ipi_numeric(args.ipi_numeric, data)
        print(f"Wrote i-PI-layout numeric CSV: {args.ipi_numeric}")

    # Quick sanity vs first smoke values
    print(
        f"  t=[{data['time'][0]:.4g},{data['time'][-1]:.4g}] ps  "
        f"T_cv_mean={data['temperature'].mean():.1f} K  "
        f"P_cv_mean={data['pressure_cv'].mean()/1000:.1f} GPa  "
        f"V_mean={data['volume'].mean():.2f} Å^3"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
