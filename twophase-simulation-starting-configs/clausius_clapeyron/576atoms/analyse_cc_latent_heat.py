#!/usr/bin/env python3
"""
Analyse Clausius-Clapeyron solid / atomic-liquid NPT runs (576 atoms, M29).

For each pressure:
  - Block-average P, U, V, T with SEMs from lammps.out.init.txt
  - Write 576atoms_CC_input_P{P}.txt  (Tm header + solid/liquid rows)
  - Plot V(T) and U(T) like the CC latent-heat figure
  - Fit lines per phase, evaluate ΔH and ΔV at Tm
  - Append (P, Tm, L, dP/dT) to clausius_clapeyron_latent_heat.txt

Inspired by PIMD/M18/latent_heat_calc/360atoms/plotting_CC_stuff.py
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
N_ATOMS = 576
P_TP = 185.0
T_TP = 1796.0
DPDT_MELT = -0.217  # GPa/K (input melting-line slope)
EV_PER_A3_TO_GPA = 160.21766208
SKIP_FRAC = 0.2  # discard first 20% as equilibration
N_BLOCKS = 10

# LAMMPS thermo_style custom:
# step time temp pe ke etotal vol density lx ly lz xy xz yz press ...
COL = {
    "step": 0,
    "time": 1,
    "temp": 2,
    "pe": 3,
    "ke": 4,
    "etotal": 5,
    "vol": 6,
    "density": 7,
    "press": 14,  # after lx ly lz xy xz yz (8-13)
}


def Tm_of_P(P: float) -> float:
    return T_TP + (P - P_TP) / DPDT_MELT


def parse_lammps_thermo(path: str) -> np.ndarray | None:
    """Parse thermo lines from lammps.out*.txt into float array (nrows, ncols)."""
    rows = []
    if not os.path.isfile(path):
        # try any lammps.out*.txt
        cands = sorted(glob.glob(os.path.join(os.path.dirname(path) or ".", "lammps.out*.txt")))
        if not cands:
            return None
        path = cands[-1]
    with open(path) as f:
        for line in f:
            raw = line.rstrip("\n")
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            # Skip header / prose; thermo rows are whitespace-padded numerics
            if line[0].isalpha() or line.startswith("-----"):
                continue
            parts = line.split()
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                continue
            if len(vals) < 15:
                continue
            # Step column should be a non-negative integer (or near-int)
            if abs(vals[0] - round(vals[0])) > 1e-6 or vals[0] < 0:
                continue
            rows.append(vals)
    if len(rows) < N_BLOCKS * 2:
        return None
    return np.asarray(rows, dtype=float)


def block_mean_sem(trace: np.ndarray, n_blocks: int = N_BLOCKS):
    trace = np.asarray(trace, dtype=float).ravel()
    bs = len(trace) // n_blocks
    if bs < 1:
        raise RuntimeError(f"too few samples ({len(trace)}) for {n_blocks} blocks")
    means = np.array(
        [
            trace[k * bs : (k + 1) * bs if k < n_blocks - 1 else len(trace)].mean()
            for k in range(n_blocks)
        ]
    )
    return float(np.mean(means)), float(stats.sem(means))


def phase_still_ok(vol: np.ndarray, phase: str, P: int) -> tuple[bool, str]:
    """
    Heuristic: compare late vs early mean volume.
    Solid melting -> volume jump up; liquid freezing -> volume drop.
    Returns (ok, note). Analysis can still truncate post-transition data.
    """
    n = len(vol)
    early = vol[: n // 5].mean()
    late = vol[-n // 5 :].mean()
    # typical ΔV_melt / V ~ few %; use 1.5% threshold
    rel = (late - early) / early
    if phase == "solid" and rel > 0.015:
        return False, f"possible melt (ΔV/V={rel:.3f})"
    if phase == "liquid" and rel < -0.015:
        return False, f"possible freeze (ΔV/V={rel:.3f})"
    return True, "ok"


def truncate_if_transition(vol: np.ndarray, data: np.ndarray, phase: str) -> np.ndarray:
    """
    If volume drifts across a threshold mid-run, keep only the prefix that
    remained in the starting phase (simple changepoint on rolling mean).
    """
    n = len(vol)
    if n < 50:
        return data
    win = max(10, n // 20)
    roll = np.convolve(vol, np.ones(win) / win, mode="valid")
    early = roll[: max(1, len(roll) // 5)].mean()
    # find first index where rolling mean departs by >1.5%
    thr = 0.015 * early
    if phase == "solid":
        bad = np.where(roll > early + thr)[0]
    else:
        bad = np.where(roll < early - thr)[0]
    if len(bad) == 0:
        return data
    cut = int(bad[0])  # in roll index space
    # map to original; keep only before transition (+ small margin)
    keep = max(N_BLOCKS * 5, cut)
    if keep < N_BLOCKS * 5:
        return data
    if keep >= n - N_BLOCKS:
        return data  # transition too early — keep all, flag elsewhere
    return data[:keep]


def analyse_pressure(P: int, make_plots: bool = True) -> dict | None:
    Tm = Tm_of_P(P)
    Tm_r = int(round(Tm))
    out = {
        "P": P,
        "Tm": Tm,
        "solid": defaultdict(list),
        "liquid": defaultdict(list),
        "flags": [],
    }

    for phase in ("solid", "liquid"):
        pattern = os.path.join(BASE, f"p{P}", phase, "NPT_mliap", "*")
        temps = sorted(
            int(os.path.basename(d))
            for d in glob.glob(pattern)
            if os.path.isdir(d) and os.path.basename(d).isdigit()
        )
        for T in temps:
            rundir = os.path.join(BASE, f"p{P}", phase, "NPT_mliap", str(T))
            thermo_path = os.path.join(rundir, "lammps.out.init.txt")
            data = parse_lammps_thermo(thermo_path)
            if data is None:
                out["flags"].append(f"missing thermo p{P} {phase} T{T}")
                continue
            # equilibration skip
            i0 = int(SKIP_FRAC * len(data))
            data = data[i0:]
            vol = data[:, COL["vol"]]
            ok, note = phase_still_ok(vol, phase, P)
            if not ok:
                data2 = truncate_if_transition(vol, data, phase)
                if len(data2) < len(data):
                    out["flags"].append(
                        f"TRUNCATED p{P} {phase} T{T}: {note}; kept {len(data2)}/{len(data)+i0} post-skip frames"
                    )
                    data = data2
                    vol = data[:, COL["vol"]]
                else:
                    out["flags"].append(f"WARN p{P} {phase} T{T}: {note} (no safe truncate)")

            U = data[:, COL["pe"]] + data[:, COL["ke"]]  # total internal energy
            T_tr = data[:, COL["temp"]]
            # LAMMPS metal pressure is bar; convert to GPa
            P_gpa = data[:, COL["press"]] / 10000.0

            Pm, Pse = block_mean_sem(P_gpa)
            Um, Use = block_mean_sem(U)
            Vm, Vse = block_mean_sem(vol)
            Tm_, Tse = block_mean_sem(T_tr)

            d = out[phase]
            d["P"].append(Pm)
            d["P_se"].append(Pse)
            d["U"].append(Um)
            d["U_se"].append(Use)
            d["V"].append(Vm)
            d["V_se"].append(Vse)
            d["T"].append(Tm_)
            d["T_se"].append(Tse)
            d["T_set"].append(T)

    # Need both phases
    if not out["solid"]["T"] or not out["liquid"]["T"]:
        print(f"P={P}: incomplete (solid={len(out['solid']['T'])}, liquid={len(out['liquid']['T'])})")
        return None

    # ---- write per-pressure CC input txt ----
    txt_path = os.path.join(BASE, f"576atoms_CC_input_P{P}.txt")
    with open(txt_path, "w") as FO:
        FO.write(f"{Tm:.6f}\n")  # calculated melting temperature
        for phase in ("solid", "liquid"):
            FO.write(f"{phase}\n")
            d = out[phase]
            # sort by temperature
            order = np.argsort(d["T"])
            for i in order:
                FO.write(
                    f"{d['P'][i]},{d['P_se'][i]},{d['U'][i]},{d['U_se'][i]},"
                    f"{d['V'][i]},{d['V_se'][i]},{d['T'][i]},{d['T_se'][i]}\n"
                )
    print(f"Wrote {txt_path}")

    # ---- linear fits at Tm: U(T), V(T); H = U + P V / eVinP ----
    results_phase = {}
    for phase in ("solid", "liquid"):
        d = out[phase]
        T_arr = np.asarray(d["T"], dtype=float)
        U_arr = np.asarray(d["U"], dtype=float)
        V_arr = np.asarray(d["V"], dtype=float)
        P_arr = np.asarray(d["P"], dtype=float)
        H_arr = U_arr + P_arr / EV_PER_A3_TO_GPA * V_arr

        sU, iU = np.polyfit(T_arr, U_arr, 1)
        sV, iV = np.polyfit(T_arr, V_arr, 1)
        sH, iH = np.polyfit(T_arr, H_arr, 1)
        results_phase[phase] = {
            "T": T_arr,
            "U": U_arr,
            "U_se": np.asarray(d["U_se"]),
            "V": V_arr,
            "V_se": np.asarray(d["V_se"]),
            "T_se": np.asarray(d["T_se"]),
            "H": H_arr,
            "U_fit": (sU, iU),
            "V_fit": (sV, iV),
            "H_fit": (sH, iH),
            "U_Tm": sU * Tm + iU,
            "V_Tm": sV * Tm + iV,
            "H_Tm": sH * Tm + iH,
        }

    dV = results_phase["liquid"]["V_Tm"] - results_phase["solid"]["V_Tm"]
    dH = results_phase["liquid"]["H_Tm"] - results_phase["solid"]["H_Tm"]  # L (total eV)
    # Clausius-Clapeyron: dP/dT = L / (T ΔV) with unit conversion eV/Å^3 -> GPa
    dPdT = (dH / (Tm * dV)) * EV_PER_A3_TO_GPA  # GPa/K

    out["deltaV_A3"] = float(dV)
    out["deltaV_per_atom"] = float(dV / N_ATOMS)
    out["L_eV"] = float(dH)
    out["L_eV_per_atom"] = float(dH / N_ATOMS)
    out["dPdT_GPa_per_K"] = float(dPdT)
    out["phase_fits"] = results_phase

    # ---- save linear fits (total and per-atom) ----
    fit_path = os.path.join(BASE, f"p{P}", f"P{P}_linear_fits.txt")
    with open(fit_path, "w") as ff:
        ff.write(f"# Linear fits at P = {P} GPa, Tm = {Tm:.6f} K\n")
        ff.write("# Quantity = slope * T + intercept  (T in K)\n")
        ff.write("# U,V,H totals for N=576; also reported per-atom\n")
        ff.write(
            "# phase  quantity  slope  intercept  value_at_Tm  "
            "slope_per_atom  intercept_per_atom  value_at_Tm_per_atom\n"
        )
        for phase in ("solid", "liquid"):
            r = results_phase[phase]
            for qty, (s, i), val in (
                ("U_eV", r["U_fit"], r["U_Tm"]),
                ("V_A3", r["V_fit"], r["V_Tm"]),
                ("H_eV", r["H_fit"], r["H_Tm"]),
            ):
                ff.write(
                    f"{phase}  {qty}  {s:.10e}  {i:.10e}  {val:.10e}  "
                    f"{s/N_ATOMS:.10e}  {i/N_ATOMS:.10e}  {val/N_ATOMS:.10e}\n"
                )
        ff.write(f"# At Tm: DeltaV_A3 = {dV:.10e}  ({dV/N_ATOMS:.10e} /atom)\n")
        ff.write(f"# At Tm: L_eV = {dH:.10e}  ({dH/N_ATOMS:.10e} /atom)\n")
        ff.write(f"# At Tm: dP/dT_GPa_per_K = {dPdT:.10e}\n")
        ff.write(f"# Input melting-line slope for comparison: {DPDT_MELT} GPa/K\n")
    print(f"Wrote {fit_path}")

    if make_plots:
        plot_UV_vs_T(P, Tm, results_phase)

    for fl in out["flags"]:
        print(" ", fl)
    print(
        f"P={P} GPa  Tm={Tm:.2f} K  L={dH/N_ATOMS*1000:.3f} meV/atom  "
        f"ΔV={dV/N_ATOMS:.5f} Å³/atom  dP/dT={dPdT:.4f} GPa/K"
    )
    return out


def plot_UV_vs_T(P: int, Tm: float, results_phase: dict) -> None:
    """Two-panel V(T) and U(T) plot matching the attached CC figure style (per-atom)."""
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(5.5, 6.5))
    colors = {"solid": "#1f77b4", "liquid": "#ff7f0e"}
    markers = {"solid": "o", "liquid": "o"}
    fillstyles = {"solid": "full", "liquid": "none"}

    T_line = np.linspace(
        min(results_phase["solid"]["T"].min(), results_phase["liquid"]["T"].min()) - 10,
        max(results_phase["solid"]["T"].max(), results_phase["liquid"]["T"].max()) + 10,
        100,
    )

    for phase in ("solid", "liquid"):
        r = results_phase[phase]
        c = colors[phase]
        V_pa = r["V"] / N_ATOMS
        V_se_pa = r["V_se"] / N_ATOMS
        U_pa = r["U"] / N_ATOMS
        U_se_pa = r["U_se"] / N_ATOMS
        sV, iV = r["V_fit"]
        sU, iU = r["U_fit"]

        axs[0].errorbar(
            r["T"], V_pa, xerr=r["T_se"], yerr=V_se_pa,
            fmt=markers[phase], color=c, mfc=c if fillstyles[phase] == "full" else "none",
            mec=c, capsize=3, label=phase, markersize=7,
        )
        axs[0].plot(T_line, (sV * T_line + iV) / N_ATOMS, "--", color=c, lw=1.5)

        axs[1].errorbar(
            r["T"], U_pa, xerr=r["T_se"], yerr=U_se_pa,
            fmt=markers[phase], color=c, mfc=c if fillstyles[phase] == "full" else "none",
            mec=c, capsize=3, label=phase, markersize=7,
        )
        axs[1].plot(T_line, (sU * T_line + iU) / N_ATOMS, "--", color=c, lw=1.5)

    for ax in axs:
        ax.axvline(Tm, color="k", ls=":", lw=1.2)
        ax.tick_params(direction="in", top=True, right=True)
    axs[0].set_ylabel(r"$V$ (Å$^3$/atom)")
    axs[1].set_ylabel(r"$U$ (eV/atom)")
    axs[1].set_xlabel(r"$T$ (K)")
    axs[0].set_title(f"P = {P} GPa   $T_m$ = {Tm:.1f} K")
    axs[0].legend(loc="best", frameon=False, fontsize=9)
    fig.tight_layout()
    png = os.path.join(BASE, f"p{P}", f"P{P}_U_V_vs_T.png")
    fig.savefig(png, dpi=300)
    fig.savefig(png.replace(".png", ".pdf"))
    plt.close(fig)
    print(f"Wrote {png}")


def write_summary(all_results: list[dict]) -> None:
    path = os.path.join(BASE, "clausius_clapeyron_latent_heat.txt")
    with open(path, "w") as f:
        f.write("# Clausius-Clapeyron latent heat from solid/liquid NPT (576 atoms, M29)\n")
        f.write("# Melting line used for Tm: Tm = 1796 + (P-185)/(-0.217)  [K, GPa]\n")
        f.write("# L = H_liquid(Tm) - H_solid(Tm),  H = U + P V / (160.21766208 eV/Å^3 per GPa)\n")
        f.write("# dP/dT = L / (Tm * ΔV) * 160.21766208   [GPa/K]\n")
        f.write("# Linear fits also saved to p{P}/P{P}_linear_fits.txt\n")
        f.write("# columns: P_GPa  Tm_K  L_eV_per_atom  dPdT_GPa_per_K  deltaV_A3_per_atom  L_eV_total\n")
        for r in all_results:
            f.write(
                f"{r['P']:.1f}  {r['Tm']:.6f}  {r['L_eV_per_atom']:.8e}  "
                f"{r['dPdT_GPa_per_K']:.8e}  {r['deltaV_per_atom']:.8e}  {r['L_eV']:.8e}\n"
            )
    print(f"Wrote {path}")

    # Compact JSON for reporting / canvas
    report = []
    for r in all_results:
        entry = {
            "P": r["P"],
            "Tm": r["Tm"],
            "L_meV_per_atom": r["L_eV_per_atom"] * 1000,
            "L_eV_per_atom": r["L_eV_per_atom"],
            "dPdT_GPa_per_K": r["dPdT_GPa_per_K"],
            "deltaV_per_atom": r["deltaV_per_atom"],
            "flags": r["flags"],
            "phases": {},
        }
        for phase in ("solid", "liquid"):
            pf = r["phase_fits"][phase]
            entry["phases"][phase] = {
                "T": pf["T"].tolist(),
                "T_se": pf["T_se"].tolist(),
                "U_per_atom": (pf["U"] / N_ATOMS).tolist(),
                "U_se_per_atom": (pf["U_se"] / N_ATOMS).tolist(),
                "V_per_atom": (pf["V"] / N_ATOMS).tolist(),
                "V_se_per_atom": (pf["V_se"] / N_ATOMS).tolist(),
                "U_fit_per_atom": [pf["U_fit"][0] / N_ATOMS, pf["U_fit"][1] / N_ATOMS],
                "V_fit_per_atom": [pf["V_fit"][0] / N_ATOMS, pf["V_fit"][1] / N_ATOMS],
                "H_fit_per_atom": [pf["H_fit"][0] / N_ATOMS, pf["H_fit"][1] / N_ATOMS],
                "U_Tm_per_atom": pf["U_Tm"] / N_ATOMS,
                "V_Tm_per_atom": pf["V_Tm"] / N_ATOMS,
                "H_Tm_per_atom": pf["H_Tm"] / N_ATOMS,
            }
        report.append(entry)
    import json
    jpath = os.path.join(BASE, "cc_analysis_report.json")
    with open(jpath, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {jpath}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--pressures", type=int, nargs="+", default=[200, 220, 240])
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    results = []
    for P in args.pressures:
        r = analyse_pressure(P, make_plots=not args.no_plot)
        if r is not None:
            results.append(r)
    if results:
        write_summary(results)
    else:
        print("No pressures had complete solid+liquid data yet.")


if __name__ == "__main__":
    main()
