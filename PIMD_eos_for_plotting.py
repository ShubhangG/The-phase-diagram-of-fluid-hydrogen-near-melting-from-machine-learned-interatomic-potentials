"""
EoS plotting for i-PI quantum simulations (M29-quantum, 576 atoms).
Reads merged simulation CSV files and constructs Density vs Pressure,
KE vs Pressure, and Volume vs Pressure plots.
"""

import os
import glob
import re
import argparse
from typing import Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
sys.path.insert(0, "/projects/bcqo/shubhanggoswami")
from shubhang_builds.mpl_utils import MPLAdjutant
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from functools import lru_cache

mpla = MPLAdjutant()
mpla.set_defaults()
# Faster redraws for many figures
plt.rcParams["path.simplify"] = True
plt.rcParams["path.simplify_threshold"] = 0.5
# Process-local caches (same CSV read many times across discover/aggregate/plots)
_CSV_CACHE: dict[tuple[int, int, int, str, str], pd.DataFrame | None] = {}
_DISCOVER_CACHE: dict[tuple[str, tuple[str, ...], tuple[str, ...]], list] = {}
_AGG_BY_MASS_CACHE: dict[tuple, dict] = {}

# Base path for quantum simulations
BASE_PATH = "/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms"
N_ATOMS = 576

# Folder naming prefixes used when scanning and building paths.
TEMP_PREFIX = "T"
CASE_PREFIX = "NPT"


def temp_folder_name(temp: int, temp_prefix: str = TEMP_PREFIX) -> str:
    """Directory name for a temperature folder, e.g. T1800."""
    return f"{temp_prefix}{temp}"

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

# Trajectory source for g(r) / molecular-% plots: merged extxyz in analysis/ (default).
_PREFER_MERGED_EXTXYZ = True


def configure_trajectory_source(*, prefer_extxyz: bool = True) -> None:
    """Use merged extxyz when True (default); raw simulation.pos_*.xyz when False."""
    global _PREFER_MERGED_EXTXYZ
    _PREFER_MERGED_EXTXYZ = bool(prefer_extxyz)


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
    return os.path.join(
        BASE_PATH, temp_folder_name(temp), f"p{press}", f"mass{mass}", phase, case, "analysis"
    )


def gen_sim_dir(temp: int, press: int, mass: int, phase: str, case: str) -> str:
    """
    Generate the simulation directory path (where simulation.pos_*.xyz live).
    Path: BASE_PATH/T{temp}/p{press}/mass{mass}/{phase}/{case}/
    """
    return os.path.join(
        BASE_PATH, temp_folder_name(temp), f"p{press}", f"mass{mass}", phase, case
    )


# --- Molecular percentage from g(r) (same definition as classical eos_plotting_forLLPT.py) ---
# Uses qharv_db (ipi_md, grsk) when available, following PIMD_gofrsofk_updated.py

def _get_gofr_norm(axes, bin_edges, n1, n2=None):
    """Normalization for g(r) histogram. From gofr_from_data."""
    ndim = axes.shape[0]
    vnorm = np.diff(2 * (ndim - 1) / ndim * np.pi * bin_edges**ndim)
    if n2 is None:
        npair = n1 * (n1 - 1) / 2
    else:
        npair = n1 * n2
    det = abs(np.linalg.det(axes))
    if det <= 0:
        return np.nan * np.ones_like(vnorm)
    rho = npair / det
    return 1.0 / (rho * vnorm)


def _ase_gofr(atoms, bin_edges):
    """Compute g(r) for H-H pairs. Returns dict with (Z,Z) -> g(r) array."""
    from ase.geometry import get_distances
    axes = np.array(atoms.get_cell())
    if np.linalg.det(axes) <= 0:
        return {}
    ias = np.unique(atoms.get_atomic_numbers())
    gr1_map = {}
    for i in range(len(ias)):
        for j in range(i, len(ias)):
            ia, ja = ias[i], ias[j]
            idx1 = [a.index for a in atoms if a.number == ia]
            idx2 = [a.index for a in atoms if a.number == ja]
            ni = len(idx1)
            gr_norm = _get_gofr_norm(axes, bin_edges, ni)
            if np.any(np.isnan(gr_norm)):
                continue
            drij, rij = get_distances(
                atoms[idx1].get_positions(),
                p2=atoms[idx2].get_positions(),
                cell=atoms.get_cell(),
                pbc=True,
            )
            offset = 1 if ia == ja else 0
            idx = np.triu_indices_from(rij, offset)
            dists = rij[idx]
            hist, _ = np.histogram(dists, bin_edges)
            gr1_map[(ia, ja)] = hist * gr_norm
    return gr1_map


GOFR_BIN_EDGES = np.linspace(0.0, 4.5, 101)  # Match background binning


@lru_cache(maxsize=1)
def _background_gofr_integration():
    """Background integral for r<=1.0 Å (same as classical)."""
    bg_path = "/work/nvme/bcqo/shubhanggoswami/PIMD/isentrope_calculation/360atoms/rs1.3935/liquid/NVT/2400/analysis/rs1.3935T2400gofr_info_LAMMPS_liquid.npy"
    data = np.loadtxt(bg_path)
    bins = data[:, 0]
    g_r = data[:, 1]
    mol_idx = bins <= 1.0
    delta_x = np.diff(bins)[mol_idx[:-1]]
    g_r_mol = g_r[mol_idx]
    return np.sum(g_r_mol * delta_x)


def _gofr_filename(temp: int, press: int, mass: int, phase: str) -> str:
    """Base filename for saved g(r) data and plot."""
    return f"P{press}T{temp}isotope{mass}_{phase}_gofr_pimd"


def load_gofr(temp: int, press: int, mass: int, phase: str, case: str = "NPT_mliap_new") -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Load saved g(r) from analysis folder if it exists.
    Returns (r, g_r, g_r_err) or None if not found.
    """
    analysis_dir = gen_path(temp, press, mass, phase, case)
    fname = _gofr_filename(temp, press, mass, phase) + ".npz"
    path = os.path.join(analysis_dir, fname)
    if not os.path.exists(path):
        return None
    try:
        data = np.load(path)
        return data["r"], data["g_r"], data["g_r_err"]
    except Exception:
        return None


def _get_bead0_pos_files(sim_dir: str, max_files: int = 50) -> list[str]:
    """Return paths to bead 0 position files (pos_0.xyz or pos_00.xyz)."""
    out = []
    for name in ["simulation.pos_0.xyz", "simulation.pos_00.xyz"]:
        p = os.path.join(sim_dir, name)
        if os.path.exists(p):
            out.append(p)
    for pat in ["simulation.pos_0.*.xyz", "simulation.pos_00.*.xyz"]:
        for p in sorted(glob.glob(os.path.join(sim_dir, pat))):
            if p not in out:
                out.append(p)
    return out[:max_files]


def _get_bead0_merged_extxyz(analysis_dir: str, temp: int, press: int, mass: int) -> str | None:
    """Return the path to the merged bead-0 super extxyz if it exists."""
    for stem in (
        f"P{press}T{temp}isotope{mass}merged_00.extxyz",
        f"P{press}T{temp}isotope{mass}merged_0.extxyz",
    ):
        p = os.path.join(analysis_dir, stem)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def _load_merged_extxyz_atoms(path: str, max_frames: int | None = None) -> list:
    """Load an ase.Atoms list from a merged super extxyz file."""
    from ase.io import read as ase_read
    try:
        atoms_list = ase_read(path, index=":", format="extxyz")
    except Exception:
        return []
    if not isinstance(atoms_list, list):
        atoms_list = [atoms_list]
    if max_frames is not None and len(atoms_list) > max_frames:
        stride = max(1, len(atoms_list) // max_frames)
        atoms_list = atoms_list[::stride]
    return atoms_list


def _compute_gofr_qharv_from_atoms(atoms_list: list) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute g(r) via qharv_db from an in-memory ase.Atoms list."""
    if not atoms_list:
        return None
    try:
        sys.path.insert(0, "/projects/bcqo/shubhanggoswami/paul_ricky_codes/solid_hydrogen")
        sys.path.insert(0, "/projects/bcqo/shubhanggoswami/paul_ricky_codes/harvest_qmcpack")
        from qharv_db import grsk
        from qharv.inspect import axes_pos
    except ImportError:
        return None
    axesl = [atoms.get_cell() for atoms in atoms_list]
    posl = [atoms.get_positions() for atoms in atoms_list]
    rmax = axes_pos.rwsc(axesl[-1])
    bin_edges = grsk.gofr_bin_edges(0, rmax, 101)
    grm, gre = grsk.calc_gofr(bin_edges, axesl, posl)
    r = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return r, grm, gre


def _compute_gofr_qharv_db(pos_files: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute g(r) using qharv_db (ipi_md, grsk) from raw i-PI xyz chunks."""
    try:
        sys.path.insert(0, "/projects/bcqo/shubhanggoswami/paul_ricky_codes/solid_hydrogen")
        sys.path.insert(0, "/projects/bcqo/shubhanggoswami/paul_ricky_codes/harvest_qmcpack")
        from qharv_db import ipi_md
    except ImportError:
        return None
    atoms_list = []
    for fpath in pos_files:
        try:
            atoms_list.extend(ipi_md.read_ipi_xyz(fpath))
        except Exception:
            continue
    return _compute_gofr_qharv_from_atoms(atoms_list)


def _read_xyz_with_cell(fpath: str, bead_index: int = 0):
    """Read i-PI xyz with cell from comment. Only include frames for bead_index (default 0)."""
    from ase import Atoms
    result = []
    with open(fpath) as f:
        while True:
            line = f.readline()
            if not line:
                break
            n = int(line.strip())
            comment = f.readline().strip()
            bead = None
            if "Bead:" in comment:
                parts = comment.split()
                for i, p in enumerate(parts):
                    if p == "Bead:" and i + 1 < len(parts):
                        try:
                            bead = int(parts[i + 1])
                        except ValueError:
                            pass
                        break
            if bead is not None and bead != bead_index:
                for _ in range(n):
                    f.readline()
                continue
            cell = None
            if "CELL" in comment:
                parts = comment.split()
                for i, p in enumerate(parts):
                    if p == "CELL(abcABC):" and i + 3 <= len(parts):
                        a, b, c = float(parts[i + 1]), float(parts[i + 2]), float(parts[i + 3])
                        cell = np.diag([a, b, c])
                        break
            symbols, positions = [], []
            for _ in range(n):
                parts = f.readline().split()
                if len(parts) >= 4:
                    symbols.append(parts[0])
                    positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(positions) != n or cell is None:
                continue
            at = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
            result.append(at)
    return result


def _compute_gofr_from_trajectory(
    temp: int,
    press: int,
    mass: int,
    phase: str,
    case: str,
    max_pos_files: int = 50,
    bead_index: int = 0,
    max_frames: int | None = None,
    use_extxyz: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute g(r) for bead ``bead_index`` (default 0).

    Default: merged extxyz in ``analysis/``. Set ``use_extxyz=False`` or call
    ``configure_trajectory_source(prefer_extxyz=False)`` to use raw pos chunks.
    """
    analysis_dir = gen_path(temp, press, mass, phase, case)
    prefer_extxyz = _PREFER_MERGED_EXTXYZ if use_extxyz is None else use_extxyz
    if bead_index == 0:
        extxyz_path = _get_bead0_merged_extxyz(analysis_dir, temp, press, mass)
    else:
        extxyz_path = None
    if prefer_extxyz and extxyz_path is not None:
        atoms_list = _load_merged_extxyz_atoms(extxyz_path, max_frames=max_frames)
        if atoms_list:
            qres = _compute_gofr_qharv_from_atoms(atoms_list)
            if qres is not None:
                return qres
            all_gr, bin_edges = [], GOFR_BIN_EDGES
            for atoms in atoms_list:
                gr_map = _ase_gofr(atoms, bin_edges)
                if (1, 1) in gr_map:
                    all_gr.append(gr_map[(1, 1)])
            if all_gr:
                mean_gr = np.mean(all_gr, axis=0)
                std_gr = (
                    np.std(all_gr, axis=0, ddof=1)
                    if len(all_gr) > 1
                    else np.zeros_like(mean_gr)
                )
                r = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                return r, mean_gr, std_gr

    sim_dir = gen_sim_dir(temp, press, mass, phase, case)
    bead0_files = _get_bead0_pos_files(sim_dir, max_pos_files)
    if bead0_files:
        result = _compute_gofr_qharv_db(bead0_files)
        if result is not None:
            return result
    pos_files = bead0_files or sorted(glob.glob(os.path.join(sim_dir, "simulation.pos*.xyz")))[:max_pos_files]
    if not pos_files:
        return None
    all_gr, bin_edges = [], GOFR_BIN_EDGES
    for fpath in pos_files:
        try:
            traj = _read_xyz_with_cell(fpath, bead_index=bead_index)
            for frame in traj:
                if frame is None:
                    continue
                gr_map = _ase_gofr(frame, bin_edges)
                if (1, 1) in gr_map:
                    all_gr.append(gr_map[(1, 1)])
        except Exception:
            continue
    if not all_gr:
        return None
    mean_gr = np.mean(all_gr, axis=0)
    std_gr = np.std(all_gr, axis=0, ddof=1) if len(all_gr) > 1 else np.zeros_like(mean_gr)
    r = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return r, mean_gr, std_gr


def compute_and_save_gofr(temp: int, press: int, mass: int, phase: str, case: str = "NPT_mliap_new") -> bool:
    """
    Compute g(r) from trajectory, save .npz and .png to analysis folder.
    Returns True if successful.
    """
    result = _compute_gofr_from_trajectory(temp, press, mass, phase, case)
    if result is None:
        return False
    r, g_r, g_r_err = result
    analysis_dir = gen_path(temp, press, mass, phase, case)
    os.makedirs(analysis_dir, exist_ok=True)
    base = _gofr_filename(temp, press, mass, phase)
    npz_path = os.path.join(analysis_dir, base + ".npz")
    np.savez_compressed(npz_path, r=r, g_r=g_r, g_r_err=g_r_err)
    # Plot
    fig, ax = plt.subplots()
    ax.errorbar(r, g_r, yerr=g_r_err, fmt="o", markersize=3, capsize=2, alpha=0.8)
    ax.axvline(1.0, color="gray", linestyle="--", alpha=0.7, label="r = 1.0 Å (mol. region)")
    ax.set_xlabel("r (Å)", fontsize=14)
    ax.set_ylabel("g(r)", fontsize=14)
    ax.set_title(f"P = {press} GPa, T = {temp} K, mass = {mass}, {phase}", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(analysis_dir, base + ".png"), dpi=200)
    plt.close()
    return True


def compute_and_save_gofr_for_all_simulations(
    sims: list[tuple[int, int, int, str, str]] | None = None,
) -> None:
    """Compute and save g(r) for all simulations that have trajectory files."""
    if sims is None:
        sims = discover_simulations()
    n_ok, n_fail = 0, 0
    for temp, press, mass, phase, case in sims:
        if compute_and_save_gofr(temp, press, mass, phase, case):
            n_ok += 1
            print(f"  Saved g(r): T{temp} p{press} mass{mass} {phase} {case}")
        else:
            n_fail += 1
    print(f"g(r) saved: {n_ok} ok, {n_fail} skipped (no trajectory)")


def get_pimd_mol_percent(temp: int, press: int, mass: int, phase: str, case: str = "NPT_mliap_new") -> float | None:
    """
    Compute molecular percentage from g(r) for r<=1.0 Å.
    Same formula as classical: (integr - bg_integ) / bg_integ.
    Loads from saved .npz if available; otherwise computes from trajectory.
    Returns None if no g(r) data (saved or from trajectory).
    """
    loaded = load_gofr(temp, press, mass, phase, case)
    if loaded is not None:
        r, g_r, _ = loaded
    else:
        result = _compute_gofr_from_trajectory(temp, press, mass, phase, case, max_pos_files=20)
        if result is None:
            return None
        r, g_r, _ = result
    mol_idx = r <= 1.0
    delta_x = np.diff(r)[mol_idx[:-1]]
    g_r_mol = g_r[mol_idx]
    integr = np.sum(g_r_mol * delta_x)
    bg_integ = _background_gofr_integration()
    return (integr - bg_integ) / bg_integ


ATOMICITY_DATA_FNAME = "mol_percent_atomicity_data.txt"


def get_all_pimd_atomicity_data(
    sims: list[tuple[int, int, int, str, str]],
) -> tuple[dict[tuple[int, int, int, str, str], float], np.ndarray]:
    """
    Collect molecular percentage for all simulations.
    Returns (dict mapping (temp,press,mass,phase,case)->mol_percent, array of all values).
    Uses phase proxy (1.0 molecular, 0.0 atomic) when g(r) unavailable.
    """
    molperc_dict = {}
    molperc_list = []
    for temp, press, mass, phase, case in sims:
        molp = get_pimd_mol_percent(temp, press, mass, phase, case)
        if molp is None:
            molp = 1.0 if phase == "molecular" else 0.0
        molperc_dict[(temp, press, mass, phase, case)] = molp
        molperc_list.append(molp)
    return molperc_dict, np.array(molperc_list) if molperc_list else np.array([])


def save_atomicity_data(
    molperc_dict: dict[tuple[int, int, int, str, str], float],
    output_dir: str = "EoS_plots_quantum",
) -> str:
    """Save atomicity data to file. Returns path."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, ATOMICITY_DATA_FNAME)
    with open(path, "w") as f:
        f.write("# temp press mass phase case mol_percent\n")
        for (temp, press, mass, phase, case), molp in molperc_dict.items():
            f.write(f"{int(temp)} {int(press)} {int(mass)} {phase} {case} {float(molp):.6f}\n")
    return path


def load_atomicity_data(output_dir: str = "EoS_plots_quantum") -> tuple[dict[tuple[int, int, int, str, str], float], np.ndarray] | None:
    """Load atomicity data from file. Returns (dict, array) or None if not found.
    Checks output_dir first, then EoS_plots_quantum under BASE_PATH for global cache."""
    path = os.path.join(output_dir, ATOMICITY_DATA_FNAME)
    if not os.path.exists(path):
        path = os.path.join(BASE_PATH, "EoS_plots_quantum", ATOMICITY_DATA_FNAME)
    if not os.path.exists(path):
        return None
    try:
        data = np.loadtxt(path, dtype=str, ndmin=2)
        molperc_dict = {}
        molperc_list = []
        for row in data:
            if row[0].startswith("#"):
                continue
            temp, press, mass = int(row[0]), int(row[1]), int(row[2])
            phase, case = str(row[3]), str(row[4])
            molp = float(row[5])
            molperc_dict[(temp, press, mass, phase, case)] = molp
            molperc_list.append(molp)
        return molperc_dict, np.array(molperc_list, dtype=float)
    except Exception:
        return None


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
    Returns DataFrame or None if file not found. Results are cached per (T,P,mass,phase,case).
    """
    key = (temp, press, mass, phase, case)
    if key in _CSV_CACHE:
        return _CSV_CACHE[key]
    csv_path = get_csv_path(temp, press, mass, phase, case)
    if not os.path.exists(csv_path):
        _CSV_CACHE[key] = None
        return None
    try:
        use_mmap = os.path.getsize(csv_path) > 512_000
        df = pd.read_csv(csv_path, header=None, engine="c", memory_map=use_mmap)
        n_cols = min(len(COLUMN_NAMES), len(df.columns))
        df.columns = list(COLUMN_NAMES[:n_cols]) + [f"col_{i}" for i in range(n_cols, len(df.columns))]
        if df.duplicated().any():
            df = df.drop_duplicates()
        _CSV_CACHE[key] = df
        return df
    except Exception as e:
        print(f"Error loading {csv_path}: {e}")
        _CSV_CACHE[key] = None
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


def plot_density_vs_time_per_simulation(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    min_points: int = 50,
) -> None:
    """
    For each simulation, plot density vs time and save in the analysis folder.
    Density = N/V (atoms per Angstrom^3).
    """
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    n_ok = 0
    for temp, press, mass, phase, case in sims:
        df = load_quantum_csv(temp, press, mass, phase, case)
        if df is None or len(df) < min_points:
            continue
        if "xx" not in df.columns or "yy" not in df.columns or "zz" not in df.columns:
            continue
        vol = compute_volume(df)
        density = N_ATOMS / vol
        if "time" in df.columns:
            x = df["time"].values
        else:
            x = np.arange(len(density)) * 1e-3
        analysis_dir = gen_path(temp, press, mass, phase, case)
        os.makedirs(analysis_dir, exist_ok=True)
        fig, ax = plt.subplots()
        ax.plot(x, density, "b-", alpha=0.8, linewidth=0.5)
        ax.set_xlabel("Time (ps)", fontsize=14)
        ax.set_ylabel(r"Density (atoms/Å$^3$)", fontsize=14)
        ax.set_title(f"P={press} GPa, T={temp} K, mass={mass}, {phase}", fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_name = f"P{press}T{temp}isotope{mass}_{phase}_density_vs_time.png"
        plt.savefig(os.path.join(analysis_dir, out_name), dpi=200)
        plt.close()
        n_ok += 1
    print(f"Density vs time plots saved: {n_ok} simulations.")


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
    n_ok = 0
    for temp, press, mass, phase, case in sims:
        df = load_quantum_csv(temp, press, mass, phase, case)
        if df is None or len(df) <= skip_rows:
            continue
        df = df.iloc[skip_rows:]
        if "kinetic_cv" not in df.columns:
            continue
        ke = df["kinetic_cv"].values
        analysis_dir = gen_path(temp, press, mass, phase, case)
        os.makedirs(analysis_dir, exist_ok=True)
        fig, ax = plt.subplots()
        ax.hist(ke, bins=bins, edgecolor="black", alpha=0.7)
        ax.set_xlabel("Kinetic energy (eV)", fontsize=14)
        ax.set_ylabel("Count", fontsize=14)
        ax.set_title(f"P={press} GPa, T={temp} K, mass={mass}, {phase}", fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_name = f"P{press}T{temp}isotope{mass}_{phase}_KE_histogram.png"
        plt.savefig(os.path.join(analysis_dir, out_name), dpi=200)
        plt.close()
        n_ok += 1
    print(f"KE histograms saved: {n_ok} simulations.")


def plot_density_histogram_per_simulation(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    skip_rows: int = 100,
    bins: int | str = "auto",
) -> None:
    """
    For each simulation, construct a histogram of density (N/V from cell axes)
    and save it in the analysis folder where the CSV file lives.
    """
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    n_ok = 0
    for temp, press, mass, phase, case in sims:
        df = load_quantum_csv(temp, press, mass, phase, case)
        if df is None or len(df) <= skip_rows:
            continue
        df = df.iloc[skip_rows:]
        if "xx" not in df.columns or "yy" not in df.columns or "zz" not in df.columns:
            continue
        vol = compute_volume(df)
        density = N_ATOMS / vol
        analysis_dir = gen_path(temp, press, mass, phase, case)
        os.makedirs(analysis_dir, exist_ok=True)
        fig, ax = plt.subplots()
        ax.hist(density, bins=bins, edgecolor="black", alpha=0.7)
        ax.set_xlabel(r"Density (atoms/Å$^3$)", fontsize=14)
        ax.set_ylabel("Count", fontsize=14)
        ax.set_title(f"P={press} GPa, T={temp} K, mass={mass}, {phase}", fontsize=12)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        out_name = f"P{press}T{temp}isotope{mass}_{phase}_density_histogram.png"
        plt.savefig(os.path.join(analysis_dir, out_name), dpi=200)
        plt.close()
        n_ok += 1
    print(f"Density histograms saved: {n_ok} simulations.")


def plot_density_and_ke_per_simulation(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    skip_rows: int = 100,
    ke_bins: int | str = "auto",
) -> None:
    """Plot density vs time, KE histogram, and density histogram for each simulation."""
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    print("Creating density vs time plots...")
    plot_density_vs_time_per_simulation(sims)
    print("Creating KE histograms...")
    plot_ke_histogram_per_simulation(sims, skip_rows=skip_rows, bins=ke_bins)
    print("Creating density histograms...")
    plot_density_histogram_per_simulation(sims, skip_rows=skip_rows, bins=ke_bins)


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


def _temp_folder_pattern(temp_prefix: str = TEMP_PREFIX) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(temp_prefix)}(\d+)$", re.IGNORECASE)


def parse_temp_folder_arg(arg: str, temp_prefix: str = TEMP_PREFIX) -> int:
    """
    Parse a user-supplied temperature specifier into an integer temperature (K).

    Accepts:
      - bare integer string: "1500"
      - folder name: "T1500" (or ``{temp_prefix}1500``)
      - absolute or relative path containing a temperature folder component
    """
    if arg is None:
        raise ValueError("temperature argument is None")
    s = str(arg).strip().rstrip("/")
    if s.isdigit():
        return int(s)
    name = os.path.basename(s) or s
    pat = _temp_folder_pattern(temp_prefix)
    m = pat.match(name)
    if m:
        return int(m.group(1))
    for part in reversed(Path(s).parts):
        m = pat.match(part)
        if m:
            return int(m.group(1))
    raise ValueError(
        f"Cannot parse temperature from '{arg}'. Expected an int (e.g. 1500), "
        f"a folder name like '{temp_prefix}1500', or a path containing such a folder."
    )


def discover_simulations(
    base_path: str = BASE_PATH,
    phases: list[str] | None = None,
    cases: list[str] | None = None,
    temp_filter: int | Sequence[int] | None = None,
    temp_prefix: str = TEMP_PREFIX,
    case_prefix: str = CASE_PREFIX,
) -> list[tuple[int, int, int, str, str]]:
    """
    Discover available (temp, press, mass, phase, case) from directory structure.
    Returns list of tuples. Result is cached per
    (base_path, phases, cases, temp_filter, temp_prefix, case_prefix).

    If ``cases`` is None, every subdirectory of each ``phase`` folder whose name
    starts with ``case_prefix`` (default "NPT") is considered.

    If ``temp_filter`` is given (int or sequence of ints), only simulations whose
    temperature is in ``temp_filter`` are returned.
    """
    if phases is None:
        phases = ["atomic", "molecular"]
    auto_cases = cases is None
    cases_tuple: tuple[str, ...] = tuple(cases) if cases is not None else ()
    if temp_filter is None:
        temps_allowed: tuple[int, ...] | None = None
    elif isinstance(temp_filter, (int, np.integer)):
        temps_allowed = (int(temp_filter),)
    else:
        temps_allowed = tuple(int(t) for t in temp_filter)
    dkey = (
        str(base_path),
        tuple(phases),
        cases_tuple if not auto_cases else (f"__auto__:{case_prefix}",),
        temps_allowed,
        temp_prefix,
    )
    if dkey in _DISCOVER_CACHE:
        return list(_DISCOVER_CACHE[dkey])
    results = []
    base = Path(base_path)
    if not base.exists():
        return results
    for tdir in sorted(base.iterdir()):
        if not tdir.is_dir() or not tdir.name.startswith(temp_prefix):
            continue
        try:
            temp = int(tdir.name[len(temp_prefix):])
        except ValueError:
            continue
        if temps_allowed is not None and temp not in temps_allowed:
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
                    if auto_cases:
                        case_names = sorted(
                            d.name for d in phase_dir.iterdir()
                            if d.is_dir() and d.name.startswith(case_prefix)
                        )
                    else:
                        case_names = list(cases_tuple)
                    for case in case_names:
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
    _DISCOVER_CACHE[dkey] = results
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
    compute_mol_percent: bool = False,
) -> dict[tuple[int, int, str], dict]:
    """
    Aggregate data from simulations. Groups by (mass, temp, phase).
    Uses reblock for mean and standard error; falls back to simple mean if reblock fails.
    If compute_mol_percent=True, adds mol_percent per point (from g(r) or phase proxy).
    """
    cache_key = (tuple(sims), skip_steps, min_points, block_size, compute_mol_percent)
    if cache_key in _AGG_BY_MASS_CACHE:
        return _AGG_BY_MASS_CACHE[cache_key]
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
            if compute_mol_percent:
                data_by_mtp[key]["mol_percent"] = []
        data_by_mtp[key]["press"].append(np.mean(press_blocked))
        data_by_mtp[key]["press_err"].append(np.std(press_blocked) / np.sqrt(len(press_blocked)))
        data_by_mtp[key]["density"].append(np.mean(density_blocked))
        data_by_mtp[key]["density_err"].append(np.std(density_blocked) / np.sqrt(len(density_blocked)))
        data_by_mtp[key]["ke"].append(np.mean(ke_blocked))
        data_by_mtp[key]["ke_err"].append(np.std(ke_blocked) / np.sqrt(len(ke_blocked)))
        data_by_mtp[key]["vol"].append(np.mean(vol_blocked))
        data_by_mtp[key]["vol_err"].append(np.std(vol_blocked) / np.sqrt(len(vol_blocked)))
        if compute_mol_percent:
            molp = get_pimd_mol_percent(temp, press, mass, phase, case)
            if molp is None:
                molp = 1.0 if phase == "molecular" else 0.0  # phase proxy
            data_by_mtp[key]["mol_percent"].append(molp)
    _AGG_BY_MASS_CACHE[cache_key] = data_by_mtp
    return data_by_mtp


def plot_density_vs_pressure(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    output_dir: str = "EoS_plots_quantum",
    colored_by_mol_percent: bool = False,
    recompute_atomicity: bool = False,
) -> None:
    """
    Plot Density vs Pressure. One plot per (mass, temperature).
    Shows both molecular and atomic phases. Density = N/V (atoms per Angstrom^3).
    If colored_by_mol_percent=True, scatter points are colored by molecular percentage
    (from g(r) integral for r<=1.0 Å, or phase proxy if no trajectory available).
    Atomicity data is collected for ALL simulations first and saved; the colorbar uses
    the full global range so colors span atomic->molecular across all plots.
    """
    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return
    os.makedirs(output_dir, exist_ok=True)
    data = _aggregate_data_by_mass(sims, compute_mol_percent=colored_by_mol_percent)
    if not data:
        print("No valid data to plot.")
        return
    # Get global atomicity range for colorbar (like classical eos_plotting_forLLPT.py)
    molperc_all = np.array([])
    if colored_by_mol_percent:
        loaded = None if recompute_atomicity else load_atomicity_data(output_dir)
        if loaded is not None:
            _, molperc_all = loaded
            print(f"Loaded atomicity data from {output_dir}/{ATOMICITY_DATA_FNAME}")
        else:
            molperc_all = np.array([])
        if len(molperc_all) == 0:
            molperc_dict, molperc_all = get_all_pimd_atomicity_data(sims)
            save_atomicity_data(molperc_dict, output_dir)
            print(f"Saved atomicity data to {output_dir}/{ATOMICITY_DATA_FNAME}")
        if len(molperc_all) > 0:
            mol_min, mol_max = float(np.min(molperc_all)), float(np.max(molperc_all))
            if mol_min == mol_max:
                mol_min, mol_max = mol_min - 0.01, mol_max + 0.01
        else:
            mol_min, mol_max = 0.0, 1.0
    mass_temp_pairs = sorted(set((k[0], k[1]) for k in data.keys()))
    for mass, temp in mass_temp_pairs:
        fig, ax = plt.subplots()
        if colored_by_mol_percent:
            all_p, all_rho, all_pe, all_re, all_mol = [], [], [], [], []
            for ph in sorted(set(k[2] for k in data.keys() if k[0] == mass and k[1] == temp)):
                key = (mass, temp, ph)
                if key not in data or "mol_percent" not in data[key]:
                    continue
                d = data[key]
                all_p.extend(d["press"])
                all_rho.extend(d["density"])
                all_pe.extend(d["press_err"])
                all_re.extend(d["density_err"])
                all_mol.extend(d["mol_percent"])
            if all_mol:
                all_p = np.array(all_p)
                all_rho = np.array(all_rho)
                all_pe = np.array(all_pe)
                all_re = np.array(all_re)
                all_mol = np.array(all_mol)
                norm = Normalize(vmin=mol_min, vmax=mol_max)
                sm = ScalarMappable(cmap="cool", norm=norm)
                sm.set_array([])
                colors = sm.to_rgba(all_mol)
                ax.errorbar(all_p, all_rho, xerr=all_pe, yerr=all_re, fmt="none", ecolor="k", capsize=4, alpha=0.5)
                ax.scatter(all_p, all_rho, c=colors, s=80)
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="3.5%", pad=0.05)
                cbar = plt.colorbar(sm, cax=cax)
                cbar.set_ticks([mol_min, mol_max])
                cbar.set_ticklabels(["atomic", "molec."])
                cbar.ax.tick_params(labelsize=12)
        else:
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
            ax.legend(fontsize=12)
        ax.set_xlabel("Pressure (GPa)", fontsize=14)
        ax.set_ylabel(r"Density (atoms/Å$^3$)", fontsize=14)
        ax.set_title(f"mass = {mass}, T = {temp} K", fontsize=14)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        suffix = "_mol_percent" if colored_by_mol_percent else ""
        plt.savefig(os.path.join(output_dir, f"density_vs_pressure_mass{mass}_{temp}K{suffix}.png"), dpi=300)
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
    fit_data = np.loadtxt("/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms/quantum_correction_results.txt", skiprows=1)
    fit_data = fit_data[:, [0, 1, -1]]  # mass, temp, Pc
    qc_dict = {(int(r[0]), int(r[1])): r[2] for r in fit_data}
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
            has_pc = (mass, temp) in qc_dict or (mass, int(temp)) in qc_dict
            if has_pc:
                Pc = qc_dict.get((mass, temp), qc_dict.get((mass, int(temp))))
                if ph == "molecular":
                    mask = p < Pc
                else:
                    mask = p > Pc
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


def rho_of_P(P, D, alpha, Pt, kappa, rho_t):
    """EoS: rho(P) = D*tanh(alpha*(P-Pt)) + kappa*(P-Pt) + rho_t (same as fitting_EOS_curves.py)."""
    return D * np.tanh(alpha * (P - Pt)) + kappa * (P - Pt) + rho_t


def _fit_linear(x, y):
    """Fit y = slope*x + intercept. Returns (slope, intercept) or (None, None) if insufficient points."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2 or len(y) < 2:
        return None, None
    coeffs = np.polyfit(x, y, 1)
    return float(coeffs[0]), float(coeffs[1])


def _pc_from_quantum_fit_table(
    fit_data: np.ndarray,
    mass: int,
    temp: int | float,
    default: float = 170.0,
) -> float:
    """Scalar Pc from columns [mass, temp, Pc]; `default` if no row matches (avoids empty-array bugs)."""
    col_m = np.asarray(fit_data[:, 0], dtype=float)
    col_t = np.asarray(fit_data[:, 1], dtype=float)
    col_pc = np.asarray(fit_data[:, 2], dtype=float)
    mask = (col_m == float(mass)) & np.isclose(col_t, float(temp), rtol=0.0, atol=0.51)
    sel = col_pc[mask]
    if sel.size == 0:
        mask = (col_m == float(mass)) & (np.round(col_t).astype(int) == int(round(float(temp))))
        sel = col_pc[mask]
    if sel.size == 0:
        return float(default)
    return float(sel.flat[0])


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
    fit_data = np.loadtxt("/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms/quantum_correction_results.txt",skiprows=1)
    fit_data = fit_data[:,[0,1,-1]] # mass, temp, Pc
    if not data:
        print("No valid data to plot.")
        return
    all_params = []
    mass_temp_pairs = sorted(set((k[0], k[1]) for k in data.keys()))
    for mass, temp in mass_temp_pairs:
        Pc = _pc_from_quantum_fit_table(fit_data, mass, temp)
        # Collect molecular (P < Pc) and atomic (P > Pc) data for KE and Volume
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
                mask = p < Pc
            else:
                mask = p > Pc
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
                mask = p < Pc
            else:
                mask = p > Pc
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
                mask = p < Pc
            else:
                mask = p > Pc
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
    fit_data = np.loadtxt("/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms/quantum_correction_results.txt", skiprows=1)
    fit_data = fit_data[:, [0, 1, -1]]  # mass, temp, Pc
    qc_dict = {(int(r[0]), int(r[1])): r[2] for r in fit_data}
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
            has_pc = (mass, temp) in qc_dict or (mass, int(temp)) in qc_dict
            if has_pc:
                Pc = qc_dict.get((mass, temp), qc_dict.get((mass, int(temp))))
                if ph == "molecular":
                    mask = p < Pc
                else:
                    mask = p > Pc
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


def plot_atomic_density_tanh_fit(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    output_dir: str = "EoS_plots_quantum",
) -> None:
    """
    Fit PIMD atomic density vs pressure to rho(P) = D*tanh(alpha*(P-Pt)) + kappa*(P-Pt) + rho_t.
    Uses P0 + P1/mass (first-order correction) as initial guess for Pt.
    Uses density closest to P0+P1/mass as initial guess for rho_t.
    One plot per (mass, temp) with scatter + fit.
    """
    from scipy.optimize import curve_fit

    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return

    qc_path = os.path.join(BASE_PATH, "quantum_correction_results.txt")
    qc_data = np.loadtxt(qc_path, skiprows=1)
    # Columns: mass, temp, P0, P1, K0, K1, V0, V1, P2, Pc
    qc_dict = {}
    for row in qc_data:
        m, t = int(row[0]), float(row[1])
        qc_dict[(m, t)] = {"P0": row[2], "P1": row[3]}
        qc_dict[(m, int(t))] = {"P0": row[2], "P1": row[3]}

    os.makedirs(output_dir, exist_ok=True)
    data = _aggregate_data_by_mass(sims)
    if not data:
        print("No valid data to plot.")
        return

    mass_temp_pairs = sorted(set((k[0], k[1]) for k in data.keys()))
    all_params = []
    for mass, temp in mass_temp_pairs:
        key_atom = (mass, temp, "atomic")
        if key_atom not in data:
            print(f"No atomic data for mass={mass}, temp={temp}, skipping.")
            continue

        qc = qc_dict.get((mass, temp)) or qc_dict.get((mass, int(temp)))
        P0 = qc["P0"] if qc else 184.0
        P1 = qc["P1"] if qc else -30.0
        P0_plus_xP1 = P0 + P1 * (1.0 / mass)

        d = data[key_atom]
        idx = np.argsort(d["press"])
        p = np.array(d["press"])[idx]
        pe = np.array(d["press_err"])[idx]
        vol = np.array(d["vol"])[idx]
        ve = np.array(d["vol_err"])[idx]
        rho = N_ATOMS / vol
        rho_err = ve * (N_ATOMS / vol**2)

        if len(p) < 5:
            print(f"Too few atomic points for mass={mass}, temp={temp}, skipping.")
            continue

        i_closest = np.argmin(np.abs(p - P0_plus_xP1))
        initial_rho_t = rho[i_closest]
        initial_Pt = P0_plus_xP1
        initial_D = 0.01 * initial_rho_t
        initial_guess = [initial_D, 1.0, initial_Pt, 0.001, initial_rho_t]
        bounds = ([0, 0, -np.inf, -np.inf, 0], [np.inf, np.inf, np.inf, np.inf, np.inf])

        rho_sigma = np.where(rho_err <= 0, np.min(rho_err[rho_err > 0]) * 1e-3, rho_err)

        try:
            popt, pcov = curve_fit(
                rho_of_P, p, rho, p0=initial_guess, bounds=bounds,
                sigma=rho_sigma, absolute_sigma=True, maxfev=50000
            )
        except Exception as e:
            print(f"Fit failed for mass={mass}, temp={temp}: {e}")
            continue

        all_params.append([mass, temp, popt[0], popt[1], popt[2], popt[3], popt[4]])
        np.savetxt(
            os.path.join(output_dir, f"atomic_density_tanh_fit_pcov_mass{mass}_{int(temp)}K.txt"),
            pcov, fmt="%.10e"
        )
        np.savetxt(
            os.path.join(output_dir, f"atomic_density_tanh_fit_popt_mass{mass}_{int(temp)}K.txt"),
            np.atleast_2d(popt),
            header="D  alpha  Pt  kappa  rho_t",
            fmt="%.10e",
        )

        fig, ax = plt.subplots()
        ax.errorbar(p, rho, xerr=pe, yerr=rho_err, fmt="o", capsize=4, label="Atomic data", markersize=8)

        prange = (max(140, p.min() - 5), min(210, p.max() + 5))
        p_fit = np.linspace(prange[0], prange[1], 100)
        rho_fit = rho_of_P(p_fit, *popt)
        J = np.zeros((len(p_fit), len(popt)))
        eps = 1e-6
        for i in range(len(popt)):
            dtheta = np.zeros_like(popt)
            dtheta[i] = eps
            J[:, i] = (rho_of_P(p_fit, *(popt + dtheta)) - rho_of_P(p_fit, *(popt - dtheta))) / (2 * eps)
        rho_var = np.sum(J @ pcov * J, axis=1)
        rho_err_band = np.sqrt(np.maximum(rho_var, 0))
        ax.fill_between(p_fit, rho_fit - rho_err_band, rho_fit + rho_err_band, color="red", alpha=0.4)
        ax.plot(p_fit, rho_fit, "r-", lw=2, label="Tanh fit")

        sigma_Pt = np.sqrt(np.maximum(pcov[2, 2], 0))
        ax.axvspan(popt[2] - sigma_Pt, popt[2] + sigma_Pt, color="red", alpha=0.4)
        ax.axvline(popt[2], color="k", ls="--", lw=1.5, alpha=0.8, label=f"Pt (fit)={popt[2]:.1f} ± {sigma_Pt:.1f}")
        ax.axvline(P0_plus_xP1, color="C1", ls="--", lw=1.5, alpha=0.8, label=f"P0+P1/m={P0_plus_xP1:.1f}")

        ax.set_xlabel("Pressure (GPa)")
        ax.set_ylabel(r"Density (atoms/Å$^3$)")
        ax.set_title(f"Atomic density fit: mass={mass}, T={int(temp)} K")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        outpath = os.path.join(output_dir, f"atomic_density_tanh_fit_mass{mass}_{int(temp)}K.png")
        plt.savefig(outpath, dpi=300)
        plt.close()
        print(f"Saved {outpath} (Pt={popt[2]:.2f} GPa, rho_t={popt[4]:.4f})")

    if all_params:
        params_path = os.path.join(output_dir, "atomic_density_tanh_fit_params.txt")
        header = "mass  temp  D  alpha  Pt  kappa  rho_t"
        np.savetxt(params_path, np.array(all_params), header=header, fmt="%.10e")
        print(f"Fit parameters saved to {params_path}")

    print(f"Atomic density tanh fits saved to {output_dir}/")


def plot_molecular_density_tanh_fit(
    sims: list[tuple[int, int, int, str, str]] | None = None,
    output_dir: str = "EoS_plots_quantum",
) -> None:
    """
    Fit PIMD molecular density vs pressure to rho(P) = D*tanh(alpha*(P-Pt)) + kappa*(P-Pt) + rho_t.
    Uses P0 + P1/mass (first-order correction) as initial guess for Pt.
    Uses density closest to P0+P1/mass as initial guess for rho_t.
    One plot per (mass, temp) with scatter + fit.
    """
    from scipy.optimize import curve_fit

    if sims is None:
        sims = discover_simulations()
    if not sims:
        print("No simulations found.")
        return

    qc_path = os.path.join(BASE_PATH, "quantum_correction_results.txt")
    qc_data = np.loadtxt(qc_path, skiprows=1)
    qc_dict = {}
    for row in qc_data:
        m, t = int(row[0]), float(row[1])
        qc_dict[(m, t)] = {"P0": row[2], "P1": row[3]}
        qc_dict[(m, int(t))] = {"P0": row[2], "P1": row[3]}

    os.makedirs(output_dir, exist_ok=True)
    data = _aggregate_data_by_mass(sims)
    if not data:
        print("No valid data to plot.")
        return

    mass_temp_pairs = sorted(set((k[0], k[1]) for k in data.keys()))
    all_params = []
    for mass, temp in mass_temp_pairs:
        key_mol = (mass, temp, "molecular")
        if key_mol not in data:
            print(f"No molecular data for mass={mass}, temp={temp}, skipping.")
            continue

        qc = qc_dict.get((mass, temp)) or qc_dict.get((mass, int(temp)))
        P0 = qc["P0"] if qc else 184.0
        P1 = qc["P1"] if qc else -30.0
        P0_plus_xP1 = P0 + P1 * (1.0 / mass)

        d = data[key_mol]
        idx = np.argsort(d["press"])
        p = np.array(d["press"])[idx]
        pe = np.array(d["press_err"])[idx]
        vol = np.array(d["vol"])[idx]
        ve = np.array(d["vol_err"])[idx]
        rho = N_ATOMS / vol
        rho_err = ve * (N_ATOMS / vol**2)

        if len(p) < 5:
            print(f"Too few molecular points for mass={mass}, temp={temp}, skipping.")
            continue

        i_closest = np.argmin(np.abs(p - P0_plus_xP1))
        initial_rho_t = rho[i_closest]
        initial_Pt = P0_plus_xP1
        initial_D = 0.01 * initial_rho_t
        initial_guess = [initial_D, 1.0, initial_Pt, 0.001, initial_rho_t]
        bounds = ([0, 0, -np.inf, -np.inf, 0], [np.inf, np.inf, np.inf, np.inf, np.inf])

        rho_sigma = np.where(rho_err <= 0, np.min(rho_err[rho_err > 0]) * 1e-3, rho_err)

        try:
            popt, pcov = curve_fit(
                rho_of_P, p, rho, p0=initial_guess, bounds=bounds,
                sigma=rho_sigma, absolute_sigma=True, maxfev=50000
            )
        except Exception as e:
            print(f"Fit failed for mass={mass}, temp={temp}: {e}")
            continue

        all_params.append([mass, temp, popt[0], popt[1], popt[2], popt[3], popt[4]])
        np.savetxt(
            os.path.join(output_dir, f"molecular_density_tanh_fit_pcov_mass{mass}_{int(temp)}K.txt"),
            pcov, fmt="%.10e"
        )
        np.savetxt(
            os.path.join(output_dir, f"molecular_density_tanh_fit_popt_mass{mass}_{int(temp)}K.txt"),
            np.atleast_2d(popt),
            header="D  alpha  Pt  kappa  rho_t",
            fmt="%.10e",
        )

        fig, ax = plt.subplots()
        ax.errorbar(p, rho, xerr=pe, yerr=rho_err, fmt="o", capsize=4, label="Molecular data", markersize=8)

        prange = (max(140, p.min() - 5), min(210, p.max() + 5))
        p_fit = np.linspace(prange[0], prange[1], 100)
        rho_fit = rho_of_P(p_fit, *popt)
        J = np.zeros((len(p_fit), len(popt)))
        eps = 1e-6
        for i in range(len(popt)):
            dtheta = np.zeros_like(popt)
            dtheta[i] = eps
            J[:, i] = (rho_of_P(p_fit, *(popt + dtheta)) - rho_of_P(p_fit, *(popt - dtheta))) / (2 * eps)
        rho_var = np.sum(J @ pcov * J, axis=1)
        rho_err_band = np.sqrt(np.maximum(rho_var, 0))
        ax.fill_between(p_fit, rho_fit - rho_err_band, rho_fit + rho_err_band, color="red", alpha=0.4)
        ax.plot(p_fit, rho_fit, "r-", lw=2, label="Tanh fit")

        sigma_Pt = np.sqrt(np.maximum(pcov[2, 2], 0))
        ax.axvspan(popt[2] - sigma_Pt, popt[2] + sigma_Pt, color="red", alpha=0.4)
        ax.axvline(popt[2], color="k", ls="--", lw=1.5, alpha=0.8, label=f"Pt (fit)={popt[2]:.1f} ± {sigma_Pt:.1f}")
        ax.axvline(P0_plus_xP1, color="C1", ls="--", lw=1.5, alpha=0.8, label=f"P0+P1/m={P0_plus_xP1:.1f}")

        ax.set_xlabel("Pressure (GPa)")
        ax.set_ylabel(r"Density (atoms/Å$^3$)")
        ax.set_title(f"Molecular density fit: mass={mass}, T={int(temp)} K")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        outpath = os.path.join(output_dir, f"molecular_density_tanh_fit_mass{mass}_{int(temp)}K.png")
        plt.savefig(outpath, dpi=300)
        plt.close()
        print(f"Saved {outpath} (Pt={popt[2]:.2f} GPa, rho_t={popt[4]:.4f})")

    if all_params:
        params_path = os.path.join(output_dir, "molecular_density_tanh_fit_params.txt")
        header = "mass  temp  D  alpha  Pt  kappa  rho_t"
        np.savetxt(params_path, np.array(all_params), header=header, fmt="%.10e")
        print(f"Fit parameters saved to {params_path}")

    print(f"Molecular density tanh fits saved to {output_dir}/")


def classical_forces_eos_plot():
    eos_path = "/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29/576atoms/EoS_plots/pf_eos_liquid_576atoms_1800K_for_finalplotting.txt"
    fit_path = "/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/Fit_table_576_atoms.txt"

    # EoS: Pressure(GPa)  c_total_force_sq/N  P_err  pf_err  Volume(A3)  Volume_err(A3)
    data = np.loadtxt(eos_path)
    P = data[:, 0]
    F = data[:, 1]
    V = data[:, 4]

    # Fit table: Temp  D  alpha  Pt  kappa  rho_t  -> get Pt for 1800 K
    fit_table = np.loadtxt(fit_path, skiprows=1)
    T_vals = fit_table[:, 0]
    Pt_vals = fit_table[:, 3]
    # 1800 K = 1.8e3 in the file
    i_1800 = np.argmin(np.abs(T_vals - 1800.0))
    Pt = Pt_vals[i_1800]

    # Split at Pt
    mask_lo = P < Pt
    mask_hi = P >= Pt
    P_lo, F_lo, V_lo = P[mask_lo], F[mask_lo], V[mask_lo]
    P_hi, F_hi, V_hi = P[mask_hi], F[mask_hi], V[mask_hi]

    # Linear fits: y = a*x + b
    def fit_line(x, y):
        A = np.vstack([x, np.ones_like(x)]).T
        coeff, *_ = np.linalg.lstsq(A, y, rcond=None)
        return coeff[0], coeff[1]

    a_F_lo, b_F_lo = fit_line(P_lo, F_lo)
    a_F_hi, b_F_hi = fit_line(P_hi, F_hi)
    a_V_lo, b_V_lo = fit_line(P_lo, V_lo)
    a_V_hi, b_V_hi = fit_line(P_hi, V_hi)

    # Plot domain for fit lines
    P_plot = np.linspace(P.min(), P.max(), 200)
    P_lo_plot = P_plot[P_plot < Pt]
    P_hi_plot = P_plot[P_plot >= Pt]

    DeltaF = a_F_lo*Pt + b_F_lo - (a_F_hi*Pt + b_F_hi)
    DeltaV = a_V_lo*Pt + b_V_lo - (a_V_hi*Pt + b_V_hi)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    # Add subplot labels "(a)" and "(b)" to ax1 and ax2 respectively
    ax1.text(188, 6.7, "(a)", fontsize=16, fontweight="bold", va="top", ha="left")
    ax2.text(188, 1.97, "(b)", fontsize=16, fontweight="bold", va="top", ha="left")


    # Left: F vs P
    ax1.scatter(P, F, color="k", s=30, zorder=3)
    ax1.axvline(Pt, color="gray", ls="--", lw=1.5, label=f"$P_t$ = {Pt:.1f} GPa")
    ax1.plot(P_lo_plot, a_F_lo * P_lo_plot + b_F_lo, "b-", lw=1.5)
    ax1.plot(P_hi_plot, a_F_hi * P_hi_plot + b_F_hi, "r-", lw=1.5)
    ax1.set_xlabel("P (GPa)")
    ax1.set_ylabel(r'$\langle F^2 \rangle$ (eV$^2$/A$^2$)')
    ax1.legend(title=rf'$\Delta F$ = {DeltaF:.2f} eV/A$^2$',fontsize=12,frameon=False,title_fontsize=12,loc="lower left")
    ax1.grid(True, alpha=0.3)
    mpla.set_grids(ax1)
    # Right: V vs P
    ax2.scatter(P, V, color="k", s=30, zorder=3)
    ax2.axvline(Pt, color="gray", ls="--", lw=1.5, label=f"$P_t$ = {Pt:.1f} GPa")
    ax2.plot(P_lo_plot, a_V_lo * P_lo_plot + b_V_lo, "r-", lw=1.5)
    ax2.plot(P_hi_plot, a_V_hi * P_hi_plot + b_V_hi, "r-", lw=1.5)
    ax2.set_xlabel("P (GPa)")
    ax2.set_ylabel("V (Å³)")
    ax2.legend(title=rf'$\Delta V$ = {DeltaV:.2f} Å³',fontsize=12,frameon=False,title_fontsize=12,loc="lower left")
    ax2.grid(True, alpha=0.3)
    mpla.set_grids(ax2)

    #plt.suptitle("576 atoms, 1800 K liquid EoS")
    plt.savefig("./combined_plots/576atoms_1800K_liquid_EoS_DeltaF_DeltaV.svg",dpi=300)


def four_panel_classical_pimd_plot(
    temp: int = 1800,
    mass: int = 1,
    n_mol_fit: int = 7,
    n_atom_fit: int = 9,
    output_path: str = None,
) -> None:
    """
    Four-panel plot: left column classical (forces, volume), right column PIMD (KE, volume).
    All at 1800 K. Left column shares x-axis. Right column: mass=1 PIMD with fits to Pc.
    """
    if output_path is None:
        output_path = os.path.join(BASE_PATH, "EoS_plots_quantum", "four_panel_classical_pimd_1800K.png")

    color_mol, color_atom = "C1", "C0"  # molecular, atomic scatter
    color_fit = "red"

    # --- Classical data ---
    eos_path = "/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29/576atoms/EoS_plots/pf_eos_liquid_576atoms_1800K_for_finalplotting.txt"
    fit_path = "/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/Fit_table_576_atoms.txt"
    data = np.loadtxt(eos_path)
    P_cl = data[:, 0]
    F_cl = data[:, 1]
    V_cl = data[:, 4]

    fit_table = np.loadtxt(fit_path, skiprows=1)
    T_vals = fit_table[:, 0]
    Pt_vals = fit_table[:, 3]
    i_T = np.argmin(np.abs(T_vals - float(temp)))
    P0 = Pt_vals[i_T]

    def fit_line(x, y):
        x, y = np.asarray(x), np.asarray(y)
        A = np.vstack([x, np.ones_like(x)]).T
        coeff, *_ = np.linalg.lstsq(A, y, rcond=None)
        return coeff[0], coeff[1]

    mask_lo = P_cl < P0
    mask_hi = P_cl >= P0
    a_F_lo, b_F_lo = fit_line(P_cl[mask_lo], F_cl[mask_lo])
    a_F_hi, b_F_hi = fit_line(P_cl[mask_hi], F_cl[mask_hi])
    a_V_lo, b_V_lo = fit_line(P_cl[mask_lo], V_cl[mask_lo])
    a_V_hi, b_V_hi = fit_line(P_cl[mask_hi], V_cl[mask_hi])

    DeltaF_cl = (a_F_lo * P0 + b_F_lo) - (a_F_hi * P0 + b_F_hi)
    DeltaV_cl = (a_V_lo * P0 + b_V_lo) - (a_V_hi * P0 + b_V_hi)

    P_lo_plot = np.linspace(P_cl.min(), P0, 100)
    P_hi_plot = np.linspace(P0, P_cl.max(), 100)

    # --- PIMD data ---
    qc_data = np.loadtxt(os.path.join(BASE_PATH, "quantum_correction_results.txt"), skiprows=1)
    row = qc_data[(qc_data[:, 0] == mass) & (np.abs(qc_data[:, 1] - temp) < 1)]
    Pc = float(row[0, 9]) if len(row) > 0 else 168.0

    # Use discover_simulations for quantum (same as plot_volume_vs_pressure)
    sims_quantum = discover_simulations()
    sims_quantum = [(t, p, m, ph, c) for (t, p, m, ph, c) in sims_quantum if t == temp and m == mass]
    data_pimd = _aggregate_data_by_mass(sims_quantum)

    key_mol = (mass, temp, "molecular")
    key_atom = (mass, temp, "atomic")
    if key_mol not in data_pimd or key_atom not in data_pimd:
        print("Missing PIMD data for mass=%d, temp=%d" % (mass, temp))
        return

    p_mol = np.array(data_pimd[key_mol]["press"])
    ke_mol = np.array(data_pimd[key_mol]["ke"])
    v_mol = np.array(data_pimd[key_mol]["vol"])
    pe_mol = np.array(data_pimd[key_mol]["press_err"])
    ke_err_mol = np.array(data_pimd[key_mol]["ke_err"])
    ve_mol = np.array(data_pimd[key_mol]["vol_err"])

    p_atom = np.array(data_pimd[key_atom]["press"])
    ke_atom = np.array(data_pimd[key_atom]["ke"])
    v_atom = np.array(data_pimd[key_atom]["vol"])
    pe_atom = np.array(data_pimd[key_atom]["press_err"])
    ke_err_atom = np.array(data_pimd[key_atom]["ke_err"])
    ve_atom = np.array(data_pimd[key_atom]["vol_err"])

    mask_mol = p_mol < Pc
    mask_atom = p_atom > Pc
    p_mol, ke_mol, v_mol = p_mol[mask_mol], ke_mol[mask_mol], v_mol[mask_mol]
    pe_mol, ke_err_mol, ve_mol = pe_mol[mask_mol], ke_err_mol[mask_mol], ve_mol[mask_mol]
    p_atom, ke_atom, v_atom = p_atom[mask_atom], ke_atom[mask_atom], v_atom[mask_atom]
    pe_atom, ke_err_atom, ve_atom = pe_atom[mask_atom], ke_err_atom[mask_atom], ve_atom[mask_atom]

    idx_mol = np.argsort(p_mol)
    idx_atom = np.argsort(p_atom)
    p_mol = p_mol[idx_mol]
    ke_mol = ke_mol[idx_mol] / N_ATOMS
    v_mol = v_mol[idx_mol] / N_ATOMS
    pe_mol = pe_mol[idx_mol]
    ke_err_mol = ke_err_mol[idx_mol] / N_ATOMS
    ve_mol = ve_mol[idx_mol] / N_ATOMS
    p_atom = p_atom[idx_atom]
    ke_atom = ke_atom[idx_atom] / N_ATOMS
    v_atom = v_atom[idx_atom] / N_ATOMS
    pe_atom = pe_atom[idx_atom]
    ke_err_atom = ke_err_atom[idx_atom] / N_ATOMS
    ve_atom = ve_atom[idx_atom] / N_ATOMS

    # Fit: first 7 molecular, last 9 atomic
    p_mol_fit = p_mol[:n_mol_fit]
    ke_mol_fit = ke_mol[:n_mol_fit]
    v_mol_fit = v_mol[:n_mol_fit]
    p_atom_fit = p_atom[-n_atom_fit:]
    ke_atom_fit = ke_atom[-n_atom_fit:]
    v_atom_fit = v_atom[-n_atom_fit:]

    slope_ke_mol, int_ke_mol = _fit_linear(p_mol_fit, ke_mol_fit)
    slope_ke_atom, int_ke_atom = _fit_linear(p_atom_fit, ke_atom_fit)
    slope_v_mol, int_v_mol = _fit_linear(p_mol_fit, v_mol_fit)
    slope_v_atom, int_v_atom = _fit_linear(p_atom_fit, v_atom_fit)

    DeltaKE = (slope_ke_mol * Pc + int_ke_mol) - (slope_ke_atom * Pc + int_ke_atom)  # per atom
    DeltaV_pimd = (slope_v_mol * Pc + int_v_mol) - (slope_v_atom * Pc + int_v_atom)  # per atom

    P_MIN, P_MAX = 140, 200
    p_mol_line = np.linspace(P_MIN, Pc, 50)
    p_atom_line = np.linspace(Pc, P_MAX, 50)

    # --- Build figure ---
    fig, axes = plt.subplots(2, 2, figsize=(8, 5), sharex="col")
    ax_tl, ax_tr = axes[0, 0], axes[0, 1]
    ax_bl, ax_br = axes[1, 0], axes[1, 1]

    # Top left: classical forces
    ax_tl.scatter(P_cl[mask_lo], F_cl[mask_lo], color=color_mol, s=30, zorder=3)
    ax_tl.scatter(P_cl[mask_hi], F_cl[mask_hi], color=color_atom, s=30, zorder=3)
    ax_tl.axvline(P0, color="k", ls="--", lw=1.5)
    ax_tl.plot(P_lo_plot, a_F_lo * P_lo_plot + b_F_lo, color=color_fit, lw=1.5)
    ax_tl.plot(P_hi_plot, a_F_hi * P_hi_plot + b_F_hi, color=color_fit, lw=1.5)
    ax_tl.set_ylabel(r'$\langle F^2 \rangle$ (eV$^2$/Å$^2$)',fontsize=14)
    ax_tl.text(0.05, 0.05, r"$\Delta F^2$ = %.2f eV$^2$/$\AA^2$" % DeltaF_cl, transform=ax_tl.transAxes, fontsize=12, va="bottom")
    ax_tl.text(0.85, 0.85, r"(a)", transform=ax_tl.transAxes, fontsize=12, va="bottom")

    mpla.set_grids(ax_tl)

    # Bottom left: classical volume
    ax_bl.scatter(P_cl[mask_lo], V_cl[mask_lo], color=color_mol, s=30, zorder=3)
    ax_bl.scatter(P_cl[mask_hi], V_cl[mask_hi], color=color_atom, s=30, zorder=3)
    ax_bl.axvline(P0, color="k", ls="--", lw=1.5)
    ax_bl.plot(P_lo_plot, a_V_lo * P_lo_plot + b_V_lo, color=color_fit, lw=1.5)
    ax_bl.plot(P_hi_plot, a_V_hi * P_hi_plot + b_V_hi, color=color_fit, lw=1.5)
    ax_bl.set_xlabel("P (GPa)", fontsize=14)
    ax_bl.set_ylabel("V (Å³)", fontsize=14)
    ax_bl.text(0.05, 0.05, r"$\Delta V$ = %.2f Å³" % DeltaV_cl, transform=ax_bl.transAxes, fontsize=12, va="bottom")
    ax_bl.text(0.85, 0.85, r"(c)", transform=ax_bl.transAxes, fontsize=12, va="bottom")

    mpla.set_grids(ax_bl)

    # Top right: PIMD KE (first 7 molecular points only; KE per atom)
    ax_tr.errorbar(p_mol[:n_mol_fit], ke_mol[:n_mol_fit], xerr=pe_mol[:n_mol_fit], yerr=ke_err_mol[:n_mol_fit], fmt="o", color=color_mol, capsize=3, markersize=6)
    ax_tr.errorbar(p_atom, ke_atom, xerr=pe_atom, yerr=ke_err_atom, fmt="o", color=color_atom, capsize=3, markersize=6)
    ax_tr.axvline(Pc, color="k", ls="--", lw=1.5)
    if slope_ke_mol is not None:
        ax_tr.plot(p_mol_line, slope_ke_mol * p_mol_line + int_ke_mol, color=color_fit, lw=1.5)
    if slope_ke_atom is not None:
        ax_tr.plot(p_atom_line, slope_ke_atom * p_atom_line + int_ke_atom, color=color_fit, lw=1.5)
    ax_tr.yaxis.set_label_position("right")
    ax_tr.yaxis.tick_right()
    ax_tr.set_ylabel("Kinetic energy (eV)", fontsize=14)
    ax_tr.text(0.05, 0.05, r"$\Delta K$ = %.4f eV" % DeltaKE, transform=ax_tr.transAxes, fontsize=12, va="bottom")
    ax_tr.text(0.85, 0.85, r"(b)", transform=ax_tr.transAxes, fontsize=12, va="bottom")

    mpla.set_grids(ax_tr)

    # Bottom right: PIMD volume (first 7 molecular points only; V per atom)
    ax_br.errorbar(p_mol[:n_mol_fit], v_mol[:n_mol_fit], xerr=pe_mol[:n_mol_fit], yerr=ve_mol[:n_mol_fit], fmt="o", color=color_mol, capsize=3, markersize=6)
    ax_br.errorbar(p_atom, v_atom, xerr=pe_atom, yerr=ve_atom, fmt="o", color=color_atom, capsize=3, markersize=6)
    ax_br.axvline(Pc, color="k", ls="--", lw=1.5)
    if slope_v_mol is not None:
        ax_br.plot(p_mol_line, slope_v_mol * p_mol_line + int_v_mol, color=color_fit, lw=1.5)
    if slope_v_atom is not None:
        ax_br.plot(p_atom_line, slope_v_atom * p_atom_line + int_v_atom, color=color_fit, lw=1.5)
    ax_br.set_xlabel("P (GPa)", fontsize=14)
    ax_br.yaxis.set_label_position("right")
    ax_br.yaxis.tick_right()
    ax_br.set_ylabel(r"V (Å³)")
    ax_br.text(0.05, 0.05, r"$\Delta V$ = %.2f Å³" % DeltaV_pimd, transform=ax_br.transAxes, fontsize=12, va="bottom")
    ax_br.text(0.85, 0.85, r"(d)", transform=ax_br.transAxes, fontsize=12, va="bottom")

    mpla.set_grids(ax_br)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved {output_path}")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate PIMD EoS plots for 576-atom quantum simulations. "
            "If a temperature folder is supplied, only simulations under that "
            "temperature folder are processed."
        ),
    )
    parser.add_argument(
        "temp_folder",
        nargs="?",
        default=None,
        help=(
            "Temperature to process. May be given as an integer (e.g. 1800), "
            f"a folder name (e.g. {TEMP_PREFIX}1800), or a path containing a "
            f"{TEMP_PREFIX}<int> component."
        ),
    )
    parser.add_argument(
        "--temp",
        "-T",
        dest="temp_flag",
        default=None,
        help="Same as the positional temp_folder argument (kept for convenience).",
    )
    parser.add_argument(
        "--base-path",
        default=BASE_PATH,
        help=f"Override the base path containing temperature folders (default: {BASE_PATH}).",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help=(
            "Comma-separated list of case folder names to include "
            "(e.g. 'NPT_mliap_new,NPT_mliap_2'). "
            "If omitted, every subdirectory matching --case-prefix is auto-discovered."
        ),
    )
    parser.add_argument(
        "--case-prefix",
        default=CASE_PREFIX,
        help=(
            f"Prefix used to auto-discover case folders when --cases is not given "
            f"(default: {CASE_PREFIX!r})."
        ),
    )
    parser.add_argument(
        "--temp-prefix",
        default=TEMP_PREFIX,
        help=(
            f"Prefix for temperature folders when scanning --base-path "
            f"(default: {TEMP_PREFIX!r})."
        ),
    )
    parser.add_argument(
        "--use-raw-pos",
        action="store_true",
        help=(
            "Use raw simulation.pos_*.xyz chunks for g(r)/atomicity instead of "
            "merged extxyz in analysis/ (default: extxyz when present)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Generate per-simulation plots for discovered simulations."""
    args = _build_arg_parser().parse_args(argv)
    configure_trajectory_source(prefer_extxyz=not args.use_raw_pos)
    if args.use_raw_pos:
        print("Trajectory source: raw simulation.pos_*.xyz (merged extxyz skipped)")
    else:
        print("Trajectory source: merged extxyz in analysis/ (fallback: raw pos chunks)")

    temp_arg = args.temp_folder if args.temp_folder is not None else args.temp_flag
    temp_filter: int | None = None
    if temp_arg is not None:
        temp_filter = parse_temp_folder_arg(temp_arg, temp_prefix=args.temp_prefix)
        tdir = Path(args.base_path) / temp_folder_name(temp_filter, args.temp_prefix)
        if not tdir.is_dir():
            print(f"Temperature folder not found: {tdir}")
            return
        print(f"Restricting to temperature T={temp_filter} K ({tdir})")

    cases_arg: list[str] | None = None
    if args.cases is not None:
        cases_arg = [c.strip() for c in args.cases.split(",") if c.strip()]
        print(f"Restricting to cases: {cases_arg}")
    else:
        print(f"Auto-discovering cases with prefix '{args.case_prefix}'")

    sims = discover_simulations(
        base_path=args.base_path,
        temp_filter=temp_filter,
        temp_prefix=args.temp_prefix,
        cases=cases_arg,
        case_prefix=args.case_prefix,
    )
    if temp_filter is not None:
        print(f"Discovered {len(sims)} simulations for T={temp_filter} K")
    else:
        print(f"Discovered {len(sims)} simulations")
    if not sims:
        return

    plot_density_histogram_per_simulation(sims)
    plot_density_vs_time_per_simulation(sims)


if __name__ == "__main__":
    main()
