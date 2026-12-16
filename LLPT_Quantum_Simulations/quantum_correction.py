"""
Self-consistent quantum correction calculation from PIMD fit parameters.

Location: /work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum/576atoms/quantum_correction.py
Run with: source /projects/bcqo/shubhanggoswami/mace_physice/bin/activate && python quantum_correction.py

x = 1/mass_factor; x=0 is classical, x=1 is PIMD (mass=1).
P0 = transition pressure Pt (classical) from Fit_table_576_atoms.txt
P1 = dP/dx (classical) from 576atoms_dpdx_all_newdata.txt
P2 = quantum correction from iterative solution of:
    P1 + 2*P2 = - (K0 + (P1+P2)*K1) / (V0 + (P1+P2)*V1)

K0, K1, V0, V1 from PIMD fits: ΔK(P)=K0+(P-P0)*K1, Δv(P)=V0+(P-P0)*V1.
Fit molecular (P<165) and atomic (P>180) phases separately, subtract coefficients.

Pc(x,T) = P0 + P1*x + P2*x^2 + ... with x = 1/mass.
"""

import os
import numpy as np

# Paths to classical data
BASE = "/work/hdd/bcqo/shubhanggoswami/LLPT_Scan"
FIT_TABLE = os.path.join(BASE, "Fit_table_576_atoms.txt")
DPDX_FILE = os.path.join(BASE, "M29/576atoms/576atoms_dpdx_all_newdata.txt")
DELTA_F2_V_FILE = os.path.join(BASE, "M29/576atoms/EoS_plots/delta_F2_and_V_all.txt")
PIMD_FIT_PARAMS = os.path.join(BASE, "M29-quantum/576atoms/EoS_plots_quantum/straight_line_fit_params.txt")


def load_fit_table(path: str = FIT_TABLE) -> dict:
    """Load Pt (transition pressure) vs temperature. Returns {temp: Pt}."""
    data = np.loadtxt(path, skiprows=1)
    return {float(row[0]): float(row[3]) for row in data}


def load_dpdx(path: str = DPDX_FILE) -> dict:
    """Load dP/dx (P1) vs temperature. Returns {temp: P1}."""
    data = np.loadtxt(path, skiprows=1)
    return {float(row[0]): float(row[1]) for row in data}


def load_delta_F2_V(path: str = DELTA_F2_V_FILE) -> dict:
    """Load delta_F2, delta_V vs temperature. Returns {temp: (delta_F2, delta_V)}."""
    data = np.loadtxt(path, skiprows=1)
    return {float(row[0]): (float(row[1]), float(row[2])) for row in data}


def load_pimd_fit_params(path: str = PIMD_FIT_PARAMS) -> list:
    """
    Load PIMD fit parameters. Returns list of dicts with keys:
    mass, temp, slope_mol_V, intercept_mol_V, slope_atom_V, intercept_atom_V,
    slope_mol_KE, intercept_mol_KE, slope_atom_KE, intercept_atom_KE.
    """
    data = np.loadtxt(path, skiprows=1)
    rows = []
    for row in data:
        rows.append({
            "mass": int(row[0]),
            "temp": float(row[1]),
            "slope_mol_V": row[2], "intercept_mol_V": row[3],
            "slope_atom_V": row[4], "intercept_atom_V": row[5],
            "slope_mol_KE": row[6], "intercept_mol_KE": row[7],
            "slope_atom_KE": row[8], "intercept_atom_KE": row[9],
        })
    return rows


def compute_K0_K1_V0_V1(row: dict, P0: float) -> tuple:
    """
    From fit params: ΔK(P) = K0 + (P - P0)*K1, Δv(P) = V0 + (P - P0)*V1.
    Raw fits: ΔK(P) = a_KE + b_KE*P, Δv(P) = a_V + b_V*P.
    So K1 = b_KE, K0 = a_KE - b_KE*P0; V1 = b_V, V0 = a_V - b_V*P0.
    """
    a_KE = row["intercept_mol_KE"] - row["intercept_atom_KE"]
    b_KE = row["slope_mol_KE"] - row["slope_atom_KE"]
    a_V = row["intercept_mol_V"] - row["intercept_atom_V"]
    b_V = row["slope_mol_V"] - row["slope_atom_V"]
    K0 = a_KE - b_KE * P0
    K1 = b_KE
    V0 = a_V - b_V * P0
    V1 = b_V
    return K0, K1, V0, V1


def solve_P2_iterative(P0: float, P1: float, K0: float, K1: float, V0: float, V1: float,
                       max_iter: int = 100, tol: float = 1e-10) -> float:
    """
    Solve P1 + 2*P2 = - (K0 + (P1+P2)*K1) / (V0 + (P1+P2)*V1) for P2.
    Start with P2=0, compute RHS, solve P2 = (RHS - P1)/2, iterate.
    """
    P2 = 0.0
    for _ in range(max_iter):
        Pc = P1 + P2
        denom = V0 + Pc * V1
        if abs(denom) < 1e-20:
            return np.nan
        rhs = -(K0 + Pc * K1) / denom
        P2_new = (rhs - P1) / 2.0
        if abs(P2_new - P2) < tol:
            return P2_new
        P2 = P2_new
    return P2


def run_quantum_correction(
    fit_params_path: str = PIMD_FIT_PARAMS,
    output_path: str = None,
) -> np.ndarray:
    """
    Compute P2 (quantum correction) for each (mass, temp) in the fit params.
    Returns array with columns: mass, temp, P0, P1, K0, K1, V0, V1, P2, Pc.
    Pc = P0 + P1*x + P2*x^2 with x = 1/mass.
    """
    if output_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(script_dir, "quantum_correction_results.txt")
    Pt_dict = load_fit_table()
    P1_dict = load_dpdx()
    pimd_rows = load_pimd_fit_params(fit_params_path)
    results = []
    for row in pimd_rows:
        temp = row["temp"]
        mass = row["mass"]
        P0 = Pt_dict.get(temp, np.nan)
        P1 = P1_dict.get(temp, np.nan)
        if np.isnan(P0) or np.isnan(P1):
            results.append([mass, temp, P0, P1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])
            continue
        K0, K1, V0, V1 = compute_K0_K1_V0_V1(row, P0)
        P2 = solve_P2_iterative(P0, P1, K0, K1, V0, V1)
        # x = 1/mass; Pc(x,T) = P0 + P1*x + P2*x^2 + ...
        x = 1.0 / mass
        Pc = P0 + P1 * x + P2 * x**2
        results.append([mass, temp, P0, P1, K0, K1, V0, V1, P2, Pc])
    arr = np.array(results)
    header = "mass  temp  P0  P1  K0  K1  V0  V1  P2  Pc"
    np.savetxt(output_path, arr, header=header, fmt="%.10e")
    print(f"Quantum correction results saved to {output_path}")
    return arr


def delta_v_at_Pc(row: dict, Pc: float, P0: float) -> float:
    """Compute Δv(Pc) = V0 + (Pc-P0)*V1."""
    K0, K1, V0, V1 = compute_K0_K1_V0_V1(row, P0)
    return V0 + (Pc - P0) * V1


def delta_K_at_Pc(row: dict, Pc: float, P0: float) -> float:
    """Compute ΔK(Pc) = K0 + (Pc-P0)*K1."""
    K0, K1, V0, V1 = compute_K0_K1_V0_V1(row, P0)
    return K0 + (Pc - P0) * K1


def main():
    arr = run_quantum_correction()
    print("\nResults (mass, temp, P0, P1, K0, K1, V0, V1, P2, Pc):")
    print(arr)


if __name__ == "__main__":
    main()
