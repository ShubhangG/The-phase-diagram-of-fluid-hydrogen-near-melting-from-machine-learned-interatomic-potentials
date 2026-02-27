"""
EoS plotting for i-PI quantum simulations (M29-quantum, 576 atoms).
Reads merged simulation CSV files and constructs Density vs Pressure,
KE vs Pressure, and Volume vs Pressure plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Base path for quantum simulations
BASE_PATH = "/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms"
N_ATOMS = 576

# Column names per simulation.out format (cols 1-19)
# step, time, conserved, potential, kinetic_cv, temperature, pressure_cv,
# stress_cv (Pxx,Pyy,Pzz,Pxy,Pxz,Pyz), cell_h (xx,yy,zz,xy,xz,yz)
COLUMN_NAMES = [
    "step", "time", "conserved", "potential", "kinetic_cv", "temperature",
    "pressure_cv", "Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz",
    "xx", "yy", "zz", "xy", "xz", "yz",
]

BLOCK_SIZE = 50  # Smaller block for shorter PIMD runs (many files have ~300-500 rows after skip)

# Pressure thresholds for linear fits: molecular P < P_MOL_MAX, atomic P > P_ATOM_MIN
P_MOL_MAX = 165
P_ATOM_MIN = 180


def reblock(trace, block_size, min_nblock=2):
    """
    Block scalar trace to remove autocorrelation.
    Args:
        trace: 1D array of scalars
        block_size: size of each block
        min_nblock: minimum number of blocks for meaningful statistics
    Returns:
        np.array: block-averaged trace (mean of each block)
    """
    trace = np.asarray(trace)
    if trace.ndim > 1:
        trace = trace.flatten()
    nblock = len(trace) // block_size
    nkeep = nblock * block_size
    if nblock < min_nblock:
        raise RuntimeError("only %d blocks left after reblock" % nblock)
    blocked_trace = trace[:nkeep].reshape(nblock, block_size)
    return np.mean(blocked_trace, axis=1)

def gen_path(temp: int, press: int, mass: int, phase: str, case: str) -> str:
    """
    Generate the analysis directory path for a given simulation.
    Path: BASE_PATH/T{temp}/p{press}/mass{mass}/{phase}/{case}/analysis/
    """
    return os.path.join(BASE_PATH, f"T{temp}", f"p{press}", f"mass{mass}", phase, case, "analysis")


def get_csv_path(temp: int, press: int, mass: int, phase: str, case: str) -> str:
    """Return full path to the merged simulations CSV file."""
    analysis_dir = gen_path(temp, press, mass, phase, case)
    # Try both merged_simulation.csv and merged_simulations.csv
    for fname in [f"P{press}T{temp}isotope{mass}merged_simulations.csv",
                  f"P{press}T{temp}isotope{mass}merged_simulation.csv"]:
        path = os.path.join(analysis_dir, fname)
        if os.path.exists(path):
            return path
    return os.path.join(analysis_dir, f"P{press}T{temp}isotope{mass}merged_simulations.csv")


def load_quantum_csv(temp: int, press: int, mass: int, phase: str, case: str):
    """
    Load the merged simulation CSV, rename columns, drop duplicates.
    Returns DataFrame or None if file not found.
    """
    csv_path = get_csv_path(temp, press, mass, phase, case)
    if not os.path.exists(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path, header=None)
        # Assign column names (only for columns we have)
        n_cols = min(len(COLUMN_NAMES), len(df.columns))
        df.columns = list(COLUMN_NAMES[:n_cols]) + [f"col_{i}" for i in range(n_cols, len(df.columns))]
        df = df.drop_duplicates()
        return df
    except Exception as e:
        print(f"Error loading {csv_path}: {e}")
        return None


def compute_volume(df: pd.DataFrame) -> np.ndarray:
    """
    Compute volume from cell_h (xx, yy, zz, xy, xz, yz).
    For orthorhombic cell: V = xx * yy * zz.
    """
    xx = df["xx"].values
    yy = df["yy"].values
    zz = df["zz"].values
    return xx * yy * zz


def plot_ke_histogram_per_simulation(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    skip_rows: int = 100,
    bins: int | str = "auto",
) -> None:
    """
    For each simulation, construct a histogram of KE (kinetic_cv) and save it
    in the analysis folder where the CSV file lives.
    """
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    for temp, press, mass, phase, case in sims:
        df = load_quantum_csv(temp, press, mass, phase, case)
        if df is None or len(df) <= skip_rows:
            continue
        df = df.iloc[skip_rows:]
        if "kinetic_cv" not in df.columns:
            continue
        ke = df["kinetic_cv"].values
        analysis_dir = gen_path(temp, press, mass, phase, case)
        fig, ax = plt.subplots()
        ax.hist(ke, bins=bins, edgecolor="black", alpha=0.7)
        ax.set_xlabel("Kinetic energy (eV)", fontsize=14)
        ax.set_ylabel("Count", fontsize=14)
        ax.set_title(f"P={press} GPa, T={temp} K, mass={mass}, {phase}", fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_name = f"P{press}T{temp}isotope{mass}_{phase}_KE_histogram.png"
        out_path = os.path.join(analysis_dir, out_name)
        plt.savefig(out_path, dpi=300)
        plt.close()
    print(f"KE histograms saved to respective analysis folders.")


def build_sims_from_dict(
    temp_press_dict: dict[int, list | np.ndarray],
    mass: int = 1,
    phases: list[str] | None = None,
    cases: list[str] | None = None,
) -> list[tuple[int, int, int, str, str]]:
    """
    Build simulation list from dict: {temp: [press1, press2, ...]}.
    Similar to LLPT_Tdict in the classical eos_plotting_forLLPT.py.
    """
    if phases is None:
        phases = ["atomic", "molecular"]
    if cases is None:
        cases = ["NPT_mliap_new", "NPT_mliap_2"]
    sims = []
    for temp, prange in temp_press_dict.items():
        for p in np.atleast_1d(prange):
            press = int(np.round(p))
            for phase in phases:
                for case in cases:
                    sims.append((temp, press, mass, phase, case))
    return sims


def discover_simulations(
    base_path: str = BASE_PATH,
    phases: list[str] | None = None,
    cases: list[str] | None = None,
) -> list[tuple[int, int, int, str, str]]:
    """
    Discover available (temp, press, mass, phase, case) from directory structure.
    Returns list of tuples.
    """
    if phases is None:
        phases = ["atomic", "molecular"]
    if cases is None:
        cases = ["NPT_mliap_new", "NPT_mliap_2"]  # common case names
    results = []
    base = Path(base_path)
    if not base.exists():
        return results
    for tdir in sorted(base.iterdir()):
        if not tdir.is_dir() or not tdir.name.startswith("T"):
            continue
        try:
            temp = int(tdir.name[1:]) 
        except ValueError:
            continue
        for pdir in sorted(tdir.iterdir()):
            if not pdir.is_dir() or not pdir.name.startswith("p"):
                continue
            try:
                press = int(pdir.name[1:])
            except ValueError:
                continue
            for mdir in sorted(pdir.iterdir()):
                if not mdir.is_dir() or not mdir.name.startswith("mass"):
                    continue
                try:
                    mass = int(mdir.name[4:])
                except ValueError:
                    continue
                for phase in phases:
                    phase_dir = mdir / phase
                    if not phase_dir.is_dir():
                        continue
                    for case in cases:
                        case_dir = phase_dir / case
                        if not case_dir.is_dir():
                            continue
                        analysis = case_dir / "analysis"
                        if not analysis.is_dir():
                            continue
                        csv_name1 = f"P{press}T{temp}isotope{mass}merged_simulations.csv"
                        csv_name2 = f"P{press}T{temp}isotope{mass}merged_simulation.csv"
                        if (analysis / csv_name1).exists() or (analysis / csv_name2).exists():
                            results.append((temp, press, mass, phase, case))
    return results


def _aggregate_data(
    sims: list[tuple[int, int, int, str, str]],
    skip_steps: int = 100,
    min_points: int = 150,
    block_size: int = BLOCK_SIZE,
) -> dict[tuple[int, str], dict]:
    """
    Aggregate data from simulations. Groups by (temp, phase).
    Uses reblock for mean and standard error; falls back to simple mean if reblock fails.
    """
    MPa_to_GPa = 1.0 / 1000.0
    data_by_tp = {}
    for temp, press, mass, phase, case in sims:
        df = load_quantum_csv(temp, press, mass, phase, case)
        if df is None or len(df) < min_points:
            continue
        df = df.iloc[skip_steps:]
        if len(df) < min_points:
            continue
        vol = compute_volume(df)
        density = N_ATOMS / vol
        pressure_GPa = df["pressure_cv"].values * MPa_to_GPa
        ke = df["kinetic_cv"].values
        try:
            press_blocked = reblock(pressure_GPa, block_size)
            vol_blocked = reblock(vol, block_size)
            density_blocked = reblock(density, block_size)
            ke_blocked = reblock(ke, block_size)
        except RuntimeError:
            press_blocked = pressure_GPa
            vol_blocked = vol
            density_blocked = density
            ke_blocked = ke
        key = (temp, phase)
        if key not in data_by_tp:
            data_by_tp[key] = {"press": [], "density": [], "density_err": [], "ke": [], "ke_err": [],
                              "vol": [], "vol_err": [], "press_err": []}
        data_by_tp[key]["press"].append(np.mean(press_blocked))
        data_by_tp[key]["press_err"].append(np.std(press_blocked) / np.sqrt(len(press_blocked)))
        data_by_tp[key]["density"].append(np.mean(density_blocked))
        data_by_tp[key]["density_err"].append(np.std(density_blocked) / np.sqrt(len(density_blocked)))
        data_by_tp[key]["ke"].append(np.mean(ke_blocked))
        data_by_tp[key]["ke_err"].append(np.std(ke_blocked) / np.sqrt(len(ke_blocked)))
        data_by_tp[key]["vol"].append(np.mean(vol_blocked))
        data_by_tp[key]["vol_err"].append(np.std(vol_blocked) / np.sqrt(len(vol_blocked)))
    return data_by_tp


def _aggregate_data_by_mass(
    sims: list[tuple[int, int, int, str, str]],
    skip_steps: int = 100,
    min_points: int = 150,
    block_size: int = BLOCK_SIZE,
) -> dict[tuple[int, int, str], dict]:
    """
    Aggregate data from simulations. Groups by (mass, temp, phase).
    Uses reblock for mean and standard error; falls back to simple mean if reblock fails.
    """
    MPa_to_GPa = 1.0 / 1000.0
    data_by_mtp = {}
    for temp, press, mass, phase, case in sims:
        df = load_quantum_csv(temp, press, mass, phase, case)
        if df is None or len(df) < min_points:
            continue
        df = df.iloc[skip_steps:]
        if len(df) < min_points:
            continue
        vol = compute_volume(df)
        density = N_ATOMS / vol
        pressure_GPa = df["pressure_cv"].values * MPa_to_GPa
        ke = df["kinetic_cv"].values
        try:
            press_blocked = reblock(pressure_GPa, block_size)
            vol_blocked = reblock(vol, block_size)
            density_blocked = reblock(density, block_size)
            ke_blocked = reblock(ke, block_size)
        except RuntimeError:
            press_blocked = pressure_GPa
            vol_blocked = vol
            density_blocked = density
            ke_blocked = ke
        key = (mass, temp, phase)
        if key not in data_by_mtp:
            data_by_mtp[key] = {"press": [], "press_err": [], "density": [], "density_err": [],
                                "ke": [], "ke_err": [], "vol": [], "vol_err": []}
        data_by_mtp[key]["press"].append(np.mean(press_blocked))
        data_by_mtp[key]["press_err"].append(np.std(press_blocked) / np.sqrt(len(press_blocked)))
        data_by_mtp[key]["density"].append(np.mean(density_blocked))
        data_by_mtp[key]["density_err"].append(np.std(density_blocked) / np.sqrt(len(density_blocked)))
        data_by_mtp[key]["ke"].append(np.mean(ke_blocked))
        data_by_mtp[key]["ke_err"].append(np.std(ke_blocked) / np.sqrt(len(ke_blocked)))
        data_by_mtp[key]["vol"].append(np.mean(vol_blocked))
        data_by_mtp[key]["vol_err"].append(np.std(vol_blocked) / np.sqrt(len(vol_blocked)))
    return data_by_mtp


def plot_density_vs_pressure(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    output_dir: str = "EoS_plots_quantum",
) -> None:
    """
    Plot Density vs Pressure. One plot per (mass, temperature).
    Shows both molecular and atomic phases. Density = N/V (atoms per Angstrom^3).
    """
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    os.makedirs(output_dir, exist_ok=True)
    data = _aggregate_data_by_mass(sims)
    if not data:
        print("No valid data to plot.")
        return
    mass_temp_pairs = sorted(set((k[0], k[1]) for k in data.keys()))
    for mass, temp in mass_temp_pairs:
        fig, ax = plt.subplots()
        for ph in sorted(set(k[2] for k in data.keys() if k[0] == mass and k[1] == temp)):
            key = (mass, temp, ph)
            if key not in data:
                continue
            d = data[key]
            idx = np.argsort(d["press"])
            p = np.array(d["press"])[idx]
            pe = np.array(d["press_err"])[idx]
            rho = np.array(d["density"])[idx]
            re = np.array(d["density_err"])[idx]
            ax.errorbar(p, rho, xerr=pe, yerr=re, fmt="o", capsize=4,
                        label=ph, markersize=8)
        ax.set_xlabel("Pressure (GPa)", fontsize=14)
        ax.set_ylabel(r"Density (atoms/Å$^3$)", fontsize=14)
        ax.set_title(f"mass = {mass}, T = {temp} K", fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"density_vs_pressure_mass{mass}_{temp}K.png"), dpi=300)
        plt.close()
    print(f"Density vs Pressure plots saved to {output_dir}/")


def plot_ke_vs_pressure(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    output_dir: str = "EoS_plots_quantum",
) -> None:
    """Plot KE (kinetic_cv, eV) vs Pressure. One plot per (mass, temperature)."""
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    os.makedirs(output_dir, exist_ok=True)
    data = _aggregate_data_by_mass(sims)
    if not data:
        print("No valid data to plot.")
        return
    plotted = set()
    for mass, temp, phase in data.keys():
        if (mass, temp) in plotted:
            continue
        plotted.add((mass, temp))
        fig, ax = plt.subplots()
        for ph in sorted(set(k[2] for k in data.keys() if k[0] == mass and k[1] == temp)):
            key = (mass, temp, ph)
            if key not in data:
                continue
            d = data[key]
            idx = np.argsort(d["press"])
            p = np.array(d["press"])[idx]
            pe = np.array(d["press_err"])[idx]
            ke = np.array(d["ke"])[idx]
            ke_err = np.array(d["ke_err"])[idx]
            # Molecular: P < 170 GPa only; Atomic: P > 170 GPa only
            if ph == "molecular":
                mask = p < 170
            else:
                mask = p > 170
            if not np.any(mask):
                continue
            p, pe, ke, ke_err = p[mask], pe[mask], ke[mask], ke_err[mask]
            ax.errorbar(p, ke, xerr=pe, yerr=ke_err, fmt="o", capsize=4,
                        label=ph, markersize=8)
        ax.set_xlabel("Pressure (GPa)", fontsize=14)
        ax.set_ylabel("Kinetic energy (eV)", fontsize=14)
        ax.set_title(f"mass = {mass}, T = {temp} K", fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"ke_vs_pressure_mass{mass}_{temp}K.png"), dpi=300)
        plt.close()
    print(f"KE vs Pressure plots saved to {output_dir}/")


def _fit_linear(x, y):
    """Fit y = slope*x + intercept. Returns (slope, intercept) or (None, None) if insufficient points."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2 or len(y) < 2:
        return None, None
    coeffs = np.polyfit(x, y, 1)
    return float(coeffs[0]), float(coeffs[1])


def plot_ke_and_volume_vs_pressure_wfit(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    output_dir: str = "EoS_plots_quantum",
    params_file: str = "straight_line_fit_params.txt",
) -> None:
    """
    Plot KE and Volume vs Pressure with linear fits.
    Molecular: P < 165 GPa; Atomic: P > 180 GPa.
    Saves fit parameters: mass, temp, slope_mol_V, intercept_mol_V, slope_atom_V, intercept_atom_V,
    slope_mol_KE, intercept_mol_KE, slope_atom_KE, intercept_atom_KE.
    """
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    os.makedirs(output_dir, exist_ok=True)
    data = _aggregate_data_by_mass(sims)
    if not data:
        print("No valid data to plot.")
        return
    all_params = []
    mass_temp_pairs = sorted(set((k[0], k[1]) for k in data.keys()))
    for mass, temp in mass_temp_pairs:
        # Collect molecular (P < 165) and atomic (P > 180) data for KE and Volume
        p_mol, ke_mol, v_mol = np.array([]), np.array([]), np.array([])
        p_atom, ke_atom, v_atom = np.array([]), np.array([]), np.array([])
        for ph in ["molecular", "atomic"]:
            key = (mass, temp, ph)
            if key not in data:
                continue
            d = data[key]
            p = np.array(d["press"])
            ke = np.array(d["ke"])
            v = np.array(d["vol"])
            if ph == "molecular":
                mask = p < P_MOL_MAX
            else:
                mask = p > P_ATOM_MIN
            if not np.any(mask):
                continue
            p_m, ke_m, v_m = p[mask], ke[mask], v[mask]
            if ph == "molecular":
                p_mol, ke_mol, v_mol = p_m, ke_m, v_m
            else:
                p_atom, ke_atom, v_atom = p_m, ke_m, v_m
        # Fit linear
        slope_mol_V, intercept_mol_V = _fit_linear(p_mol, v_mol)
        slope_atom_V, intercept_atom_V = _fit_linear(p_atom, v_atom)
        slope_mol_KE, intercept_mol_KE = _fit_linear(p_mol, ke_mol)
        slope_atom_KE, intercept_atom_KE = _fit_linear(p_atom, ke_atom)
        all_params.append([
            mass, temp,
            slope_mol_V or np.nan, intercept_mol_V or np.nan,
            slope_atom_V or np.nan, intercept_atom_V or np.nan,
            slope_mol_KE or np.nan, intercept_mol_KE or np.nan,
            slope_atom_KE or np.nan, intercept_atom_KE or np.nan,
        ])
        # KE plot with fits
        fig, ax = plt.subplots()
        for ph in sorted(set(k[2] for k in data.keys() if k[0] == mass and k[1] == temp)):
            key = (mass, temp, ph)
            if key not in data:
                continue
            d = data[key]
            idx = np.argsort(d["press"])
            p = np.array(d["press"])[idx]
            pe = np.array(d["press_err"])[idx]
            ke = np.array(d["ke"])[idx]
            ke_err = np.array(d["ke_err"])[idx]
            if ph == "molecular":
                mask = p < P_MOL_MAX
            else:
                mask = p > P_ATOM_MIN
            if not np.any(mask):
                continue
            p, pe, ke, ke_err = p[mask], pe[mask], ke[mask], ke_err[mask]
            ax.errorbar(p, ke, xerr=pe, yerr=ke_err, fmt="o", capsize=4, label=ph, markersize=8)
        p_all = np.concatenate([p_mol, p_atom]) if len(p_mol) and len(p_atom) else (p_mol if len(p_mol) else p_atom)
        p_lo = float(np.min(p_all)) if len(p_all) else 100
        p_hi = float(np.max(p_all)) if len(p_all) else 200
        p_fit = np.linspace(p_lo, p_hi, 50)
        if slope_mol_KE is not None:
            ax.plot(p_fit, slope_mol_KE * p_fit + intercept_mol_KE, "orange",linestyle="--")
        if slope_atom_KE is not None:
            ax.plot(p_fit, slope_atom_KE * p_fit + intercept_atom_KE, "blue", linestyle="--")
        ax.set_xlabel("Pressure (GPa)", fontsize=14)
        ax.set_ylabel("Kinetic energy (eV)", fontsize=14)
        ax.set_title(f"mass = {mass}, T = {temp} K", fontsize=14)
        ax.legend(fontsize=12,frameon=False)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"ke_vs_pressure_mass{mass}_{temp}K_wfit.png"), dpi=300)
        plt.close()
        # Volume plot with fits
        fig, ax = plt.subplots()
        for ph in sorted(set(k[2] for k in data.keys() if k[0] == mass and k[1] == temp)):
            key = (mass, temp, ph)
            if key not in data:
                continue
            d = data[key]
            idx = np.argsort(d["press"])
            p = np.array(d["press"])[idx]
            pe = np.array(d["press_err"])[idx]
            v = np.array(d["vol"])[idx]
            ve = np.array(d["vol_err"])[idx]
            if ph == "molecular":
                mask = p < P_MOL_MAX
            else:
                mask = p > P_ATOM_MIN
            if not np.any(mask):
                continue
            p, pe, v, ve = p[mask], pe[mask], v[mask], ve[mask]
            ax.errorbar(p, v, xerr=pe, yerr=ve, fmt="o", capsize=4, label=ph, markersize=8)
        if slope_mol_V is not None:
            ax.plot(p_fit, slope_mol_V * p_fit + intercept_mol_V,"orange", linestyle="--")
        if slope_atom_V is not None:
            ax.plot(p_fit, slope_atom_V * p_fit + intercept_atom_V, "b", linestyle="--")
        ax.set_xlabel("Pressure (GPa)", fontsize=14)
        ax.set_ylabel(r"Volume (Å$^3$)", fontsize=14)
        ax.set_title(f"mass = {mass}, T = {temp} K", fontsize=14)
        ax.legend(fontsize=12,frameon=False)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"volume_vs_pressure_mass{mass}_{temp}K_wfit.png"), dpi=300)
        plt.close()
    # Save fit parameters
    out_path = os.path.join(output_dir, params_file)
    header = "mass  temp  slope_mol_V  intercept_mol_V  slope_atom_V  intercept_atom_V  slope_mol_KE  intercept_mol_KE  slope_atom_KE  intercept_atom_KE"
    np.savetxt(out_path, np.array(all_params), header=header, fmt="%.10e")
    print(f"KE and Volume vs Pressure plots with fits saved to {output_dir}/")
    print(f"Fit parameters saved to {out_path}")


def plot_volume_vs_pressure(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    output_dir: str = "EoS_plots_quantum",
) -> None:
    """Plot Volume (Å³) vs Pressure. One plot per (mass, temperature)."""
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    os.makedirs(output_dir, exist_ok=True)
    data = _aggregate_data_by_mass(sims)
    if not data:
        print("No valid data to plot.")
        return
    plotted = set()
    for mass, temp, phase in data.keys():
        if (mass, temp) in plotted:
            continue
        plotted.add((mass, temp))
        fig, ax = plt.subplots()
        for ph in sorted(set(k[2] for k in data.keys() if k[0] == mass and k[1] == temp)):
            key = (mass, temp, ph)
            if key not in data:
                continue
            d = data[key]
            idx = np.argsort(d["press"])
            p = np.array(d["press"])[idx]
            pe = np.array(d["press_err"])[idx]
            v = np.array(d["vol"])[idx]
            ve = np.array(d["vol_err"])[idx]
            # Molecular: P < 170 GPa only; Atomic: P > 170 GPa only
            if ph == "molecular":
                mask = p < 170
            else:
                mask = p > 170
            if not np.any(mask):
                continue
            p, pe, v, ve = p[mask], pe[mask], v[mask], ve[mask]
            ax.errorbar(p, v, xerr=pe, yerr=ve, fmt="o", capsize=4,
                        label=ph, markersize=8)
        ax.set_xlabel("Pressure (GPa)", fontsize=14)
        ax.set_ylabel(r"Volume (Å$^3$)", fontsize=14)
        ax.set_title(f"mass = {mass}, T = {temp} K", fontsize=14)
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"volume_vs_pressure_mass{mass}_{temp}K.png"), dpi=300)
        plt.close()
    print(f"Volume vs Pressure plots saved to {output_dir}/")


def main():
    """Generate all plots."""
    sims = discover_simulations()
    print(f"Discovered {len(sims)} simulations")
    if not sims:
        return
    plot_density_vs_pressure(sims)
    plot_ke_vs_pressure(sims)
    plot_volume_vs_pressure(sims)
    plot_ke_and_volume_vs_pressure_wfit(sims)
    # plot_ke_histogram_per_simulation(sims)


if __name__ == "__main__":
    main()
