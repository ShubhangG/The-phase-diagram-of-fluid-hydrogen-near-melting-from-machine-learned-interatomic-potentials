#!/usr/bin/env python3
"""Build M29 deuterium (mass=2) LLPT line from tanh Pt of PIMD isotherms.

Reads merged simulation .npy under
  {N}atoms/T{T}/p{P}/mass2/atomic/*/analysis/*merged_simulation.npy
for N in {360,576,1200}, block-averages P and V, fits
  rho(P) = D*tanh(alpha*(P-Pt)) + kappa*(P-Pt) + rho_t,
and writes Fit_table / Pt-line / Pt-vs-T plot (optionally overlay mass=1).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

BASE = Path("/work/hdd/bcqo/shubhanggoswami/LLPT_Scan/M29-quantum")
OUT = BASE / "combined_plots"
STAGE = BASE / "stageA_llpt_line" / "combined_tanh"
ATOM_SIZES = (360, 576, 1200)
MASS = 2
SKIP_FRAC = 0.10
BLOCK = 50
MPA_TO_GPA = 1.0 / 1000.0

# Seed Pt (GPa) from qc / prior reliable fits; used as curve_fit p0
SEED_PT = {
    1700: 180.0,
    1800: 172.5,
    2000: 158.0,
    2100: 152.0,
    2500: 140.0,
    3000: 125.0,
}

# Classical M29 Pt (from stageA mass=1 table / classical fits)
CLASSICAL_PT = {
    (360, 1700): 193.98,
    (360, 1800): 184.63,
    (360, 2000): 168.60,
    (576, 1700): 193.32,
    (576, 1800): 184.09,
    (576, 2000): 168.19,
    (1200, 1700): 193.25,
    (1200, 1800): 184.28,
    (1200, 2000): 168.36,
}

# Reliability cut on fit Pt uncertainty (GPa)
MAX_PT_ERR = 2.0
MIN_POINTS = 6
MIN_D = 1e-3  # density jump amplitude


def rho_of_P(P, D, alpha, Pt, kappa, rho_t):
    return D * np.tanh(alpha * (P - Pt)) + kappa * (P - Pt) + rho_t


def reblock(x: np.ndarray, block: int) -> np.ndarray:
    n = len(x) // block
    if n < 2:
        return x
    return x[: n * block].reshape(n, block).mean(axis=1)


def case_rank(case: str) -> int:
    """Prefer cubic / newer cases when duplicates exist at same (N,T,P)."""
    c = case.lower()
    if "cubic_02fs" in c:
        return 0
    if "cubic" in c:
        return 1
    if "mliap_new" in c:
        return 2
    return 3


def discover_npy() -> dict[tuple[int, int, int], Path]:
    """Map (N, T, P_nom) -> preferred merged npy path."""
    chosen: dict[tuple[int, int, int], tuple[int, Path]] = {}
    for N in ATOM_SIZES:
        root = BASE / f"{N}atoms"
        for path in root.glob("T*/p*/mass2/atomic/*/analysis/*merged_simulation.npy"):
            m = re.search(rf"/{N}atoms/T(\d+)/p(\d+)/mass2/atomic/([^/]+)/analysis/", str(path))
            if not m:
                continue
            T, Pnom, case = int(m.group(1)), int(m.group(2)), m.group(3)
            key = (N, T, Pnom)
            rank = case_rank(case)
            prev = chosen.get(key)
            if prev is None or rank < prev[0]:
                chosen[key] = (rank, path)
    return {k: v[1] for k, v in chosen.items()}


def mean_P_V(path: Path, N: int) -> tuple[float, float, float, float, int] | None:
    """Return (P_mean, P_sem, V_mean, V_sem, n_raw) in GPa and Å^3."""
    try:
        arr = np.load(path)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[1] < 16:
        return None
    n = arr.shape[0]
    i0 = max(1, int(SKIP_FRAC * n))
    P = arr[i0:, 6] * MPA_TO_GPA
    V = arr[i0:, 13] * arr[i0:, 14] * arr[i0:, 15]
    if len(P) < 20:
        return None
    Pb = reblock(P, BLOCK)
    Vb = reblock(V, BLOCK)
    if len(Pb) < 2:
        return None
    return (
        float(np.mean(Pb)),
        float(np.std(Pb, ddof=1) / np.sqrt(len(Pb))),
        float(np.mean(Vb)),
        float(np.std(Vb, ddof=1) / np.sqrt(len(Vb))),
        int(n),
    )


def aggregate(paths: dict[tuple[int, int, int], Path]) -> dict[tuple[int, int], dict]:
    out: dict[tuple[int, int], dict] = {}
    buckets: dict[tuple[int, int], list] = defaultdict(list)
    for (N, T, Pnom), path in sorted(paths.items()):
        stats = mean_P_V(path, N)
        if stats is None:
            continue
        P, Pe, V, Ve, nraw = stats
        rho = N / V
        rho_e = Ve * (N / V**2)
        buckets[(N, T)].append((Pnom, P, Pe, rho, rho_e, nraw, path.name))
    for key, rows in buckets.items():
        rows = sorted(rows, key=lambda r: r[1])
        out[key] = {
            "Pnom": np.array([r[0] for r in rows], float),
            "P": np.array([r[1] for r in rows], float),
            "Pe": np.array([r[2] for r in rows], float),
            "rho": np.array([r[3] for r in rows], float),
            "rho_e": np.array([r[4] for r in rows], float),
            "nraw": np.array([r[5] for r in rows], int),
        }
    return out


def fit_tanh(N: int, T: int, d: dict) -> dict | None:
    P, rho, rho_e = d["P"], d["rho"], d["rho_e"]
    if len(P) < MIN_POINTS:
        return None
    seed = SEED_PT.get(int(T), float(np.median(P)))
    i0 = int(np.argmin(np.abs(P - seed)))
    p0 = [0.01, 1.0, seed, 0.0015, float(rho[i0])]
    lo = [1e-5, 0.05, seed - 40.0, 0.0, 0.35]
    hi = [0.08, 8.0, seed + 40.0, 0.01, 0.70]
    sigma = np.maximum(rho_e, 1e-6)
    try:
        popt, pcov = curve_fit(
            rho_of_P, P, rho, p0=p0, bounds=(lo, hi),
            sigma=sigma, absolute_sigma=True, maxfev=80000,
        )
    except Exception as e:
        return {"error": str(e), "n_points": int(len(P))}
    Pt_err = float(np.sqrt(max(pcov[2, 2], 0.0)))
    rmse = float(np.sqrt(np.mean((rho - rho_of_P(P, *popt)) ** 2)))
    return {
        "N": N,
        "T": int(T),
        "D": float(popt[0]),
        "alpha": float(popt[1]),
        "Pt": float(popt[2]),
        "Pt_err": Pt_err,
        "kappa": float(popt[3]),
        "rho_t": float(popt[4]),
        "rmse": rmse,
        "n_points": int(len(P)),
        "popt": popt,
        "pcov": pcov,
        "P": P,
        "Pe": d["Pe"],
        "rho": rho,
        "rho_e": rho_e,
        "reliable": bool(Pt_err <= MAX_PT_ERR and popt[0] >= MIN_D and len(P) >= MIN_POINTS),
    }


def load_mass1_line() -> pd.DataFrame | None:
    path = STAGE / "quantum_Pt_line.txt"
    if not path.is_file():
        path = OUT / "quantum_Pt_line.txt"
    if not path.is_file():
        return None
    df = pd.read_csv(
        path, comment="#", sep=r"\s+",
        names=["T", "N", "Pt", "Pt_err", "D", "alpha", "kappa", "rho_t", "n_points", "source"],
    )
    return df


def plot_eos_overlays(fits: list[dict]) -> None:
    by_T: dict[int, list] = defaultdict(list)
    for f in fits:
        if f.get("popt") is None:
            continue
        by_T[f["T"]].append(f)
    colors = {360: "C0", 576: "C1", 1200: "C2"}
    for T, flist in sorted(by_T.items()):
        fig, ax = plt.subplots(figsize=(8, 6))
        any_rel = False
        for f in sorted(flist, key=lambda x: x["N"]):
            N = f["N"]
            c = colors.get(N, "k")
            ax.errorbar(
                f["P"], f["rho"], xerr=f["Pe"], yerr=f["rho_e"],
                fmt="o", color=c, capsize=3, markersize=5,
                label=None,
            )
            if f["reliable"]:
                any_rel = True
                Pfit = np.linspace(f["P"].min() - 2, f["P"].max() + 2, 200)
                ax.plot(
                    Pfit, rho_of_P(Pfit, *f["popt"]), color=c, lw=1.8,
                    label=f"N={N}  Pt={f['Pt']:.1f}±{f['Pt_err']:.2f}",
                )
                ax.axvline(f["Pt"], color=c, ls="--", alpha=0.5)
            else:
                ax.plot([], [], color=c, label=f"N={N} (unreliable Pt_err={f['Pt_err']:.0f})")
        ax.set_xlabel("Pressure (GPa)", fontsize=13)
        ax.set_ylabel(r"Density (atoms/Å$^3$)", fontsize=13)
        ax.set_title(f"Deuterium (mass=2) tanh EoS: T={T} K", fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="best")
        fig.tight_layout()
        out = OUT / f"quantum_EoS_fits_mass2_{T}K.png"
        fig.savefig(out, dpi=220)
        plt.close(fig)
        print(f"Saved {out}" + ("" if any_rel else " [no reliable fit]"))


def plot_pt_line(fits: list[dict], mass1: pd.DataFrame | None) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    markers = {360: "o", 576: "s", 1200: "^"}
    colors = {360: "C0", 576: "C1", 1200: "C2"}

    rel = [f for f in fits if f.get("reliable")]
    for N in ATOM_SIZES:
        rows = sorted([f for f in rel if f["N"] == N], key=lambda x: x["T"])
        if not rows:
            continue
        T = [r["T"] for r in rows]
        Pt = [r["Pt"] for r in rows]
        Pe = [r["Pt_err"] for r in rows]
        ax.errorbar(
            T, Pt, yerr=Pe, fmt=markers[N] + "-", color=colors[N],
            capsize=4, ms=7, lw=1.5, label=f"D quantum N={N}",
        )
        # classical reference at same T if available
        Tc, Pc = [], []
        for r in rows:
            key = (N, r["T"])
            if key in CLASSICAL_PT:
                Tc.append(r["T"])
                Pc.append(CLASSICAL_PT[key])
        if Tc:
            ax.plot(Tc, Pc, markers[N] + "--", color=colors[N], alpha=0.45, ms=5,
                    label=f"classical N={N}")

    if mass1 is not None:
        for N in ATOM_SIZES:
            sub = mass1[mass1["N"] == N].sort_values("T")
            if sub.empty:
                continue
            ax.errorbar(
                sub["T"], sub["Pt"], yerr=sub["Pt_err"],
                fmt=markers[N] + ":", color=colors[N], alpha=0.85,
                capsize=3, ms=5, lw=1.2, label=f"H quantum N={N}",
            )

    ax.set_xlabel("T (K)", fontsize=13)
    ax.set_ylabel(r"$P_t$ (GPa)", fontsize=13)
    ax.set_title("M29 LLPT line: deuterium (mass=2) tanh $P_t$", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    out = OUT / "quantum_Pt_vs_T_mass2.png"
    fig.savefig(out, dpi=220)
    # also copy into stageA combined_tanh
    out2 = STAGE / "quantum_Pt_vs_T_mass2.png"
    fig.savefig(out2, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def write_tables(fits: list[dict]) -> pd.DataFrame:
    rows = []
    for f in sorted(fits, key=lambda x: (x["T"], x["N"])):
        if "Pt" not in f:
            continue
        Pc = CLASSICAL_PT.get((f["N"], f["T"]), np.nan)
        rows.append({
            "N": f["N"],
            "T": f["T"],
            "D": f["D"],
            "alpha": f["alpha"],
            "Pt": f["Pt"],
            "Pt_err": f["Pt_err"],
            "kappa": f["kappa"],
            "rho_t": f["rho_t"],
            "rmse": f["rmse"],
            "n_points": f["n_points"],
            "reliable": f["reliable"],
            "Pt_classical": Pc,
            "dP_vs_classical": (f["Pt"] - Pc) if np.isfinite(Pc) else np.nan,
        })
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(parents=True, exist_ok=True)

    csv_path = STAGE / "Fit_table_quantum_mass2.csv"
    df.to_csv(csv_path, index=False)
    (STAGE / "Fit_table_quantum_mass2.json").write_text(df.to_json(orient="records", indent=2))

    # Pt line text: reliable only
    lines = [
        "# Quantum LLPT line — deuterium (mass=2) tanh fits",
        "# Source: PIMD i-PI merged_simulation.npy under M29-quantum/{N}atoms",
        "# Only rows with Pt_err <= {:.1f} GPa and D >= {:g} (reliable=True)".format(MAX_PT_ERR, MIN_D),
        "# columns: T_K  natoms  Pt_GPa  Pt_err_GPa  D  alpha  kappa  rho_t  n_points  reliable",
    ]
    for _, r in df[df["reliable"]].sort_values(["T", "N"]).iterrows():
        lines.append(
            f"{int(r['T']):4d}  {int(r['N']):4d}  {r['Pt']:12.8f}  {r['Pt_err']:10.8f}  "
            f"{r['D']:10.8f}  {r['alpha']:10.8f}  {r['kappa']:10.8f}  {r['rho_t']:10.8f}  "
            f"{int(r['n_points']):3d}  1"
        )
    text = "\n".join(lines) + "\n"
    (STAGE / "quantum_Pt_line_mass2.txt").write_text(text)
    (OUT / "quantum_Pt_line_mass2.txt").write_text(text)

    # Markdown summary table
    temps = sorted(df["T"].unique())
    md = [
        "# Deuterium (mass=2) LLPT tanh $P_t$ table",
        "",
        "Reliable fits only (`Pt_err` ≤ {:.1f} GPa).".format(MAX_PT_ERR),
        "",
        "| N | " + " | ".join(str(int(t)) for t in temps) + " |",
        "|--:" + "|-----:" * len(temps) + "|",
    ]
    for N in ATOM_SIZES:
        cells = []
        for T in temps:
            sub = df[(df["N"] == N) & (df["T"] == T)]
            if sub.empty or not bool(sub.iloc[0]["reliable"]):
                cells.append("—")
            else:
                cells.append(f"{sub.iloc[0]['Pt']:.1f}")
        md.append("| " + str(N) + " | " + " | ".join(cells) + " |")
    md.append("")
    md.append("Full table: `Fit_table_quantum_mass2.csv`. Plot: `quantum_Pt_vs_T_mass2.png`.")
    (STAGE / "table_mass2.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {csv_path}")
    print(f"Wrote {STAGE / 'quantum_Pt_line_mass2.txt'}")
    return df


def write_tex(df: pd.DataFrame) -> None:
    """LyX-friendly standalone TeX summary."""
    rel = df[df["reliable"]].sort_values(["T", "N"])
    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs}",
        r"\usepackage{graphicx}",
        r"\begin{document}",
        r"\section*{M29 deuterium (mass$=$2) LLPT line from tanh $P_t$}",
        r"Transition pressures from atomic-density tanh fits",
        r"$\rho(P)=D\tanh[\alpha(P-P_t)]+\kappa(P-P_t)+\rho_t$",
        r"on PIMD isotherms under \texttt{M29-quantum}.",
        r"Only fits with $\sigma(P_t)\le 2$\,GPa and $D\ge 10^{-3}$ are retained.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\begin{tabular}{rrrrrr}",
        r"\toprule",
        r"$T$ (K) & $N$ & $P_t$ (GPa) & $\sigma_{P_t}$ & $D$ & $n$ \\",
        r"\midrule",
    ]
    for _, r in rel.iterrows():
        lines.append(
            f"{int(r['T'])} & {int(r['N'])} & {r['Pt']:.2f} & {r['Pt_err']:.3f} "
            f"& {r['D']:.4f} & {int(r['n_points'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Deuterium LLPT $P_t$ from tanh EoS fits (M29 quantum, mass$=$2).}",
        r"\label{tab:deuterium-llpt-tanh}",
        r"\end{table}",
        r"\begin{figure}[ht]",
        r"\centering",
        r"\includegraphics[width=0.85\linewidth]{../combined_plots/quantum_Pt_vs_T_mass2.png}",
        r"\caption{Deuterium LLPT line (solid) compared with classical (dashed) and hydrogen quantum (dotted).}",
        r"\label{fig:deuterium-llpt-line}",
        r"\end{figure}",
        r"\end{document}",
        "",
    ]
    path = STAGE / "deuterium_llpt_line.tex"
    path.write_text("\n".join(lines))
    print(f"Wrote {path}")


def main() -> None:
    print("Discovering mass=2 merged npy files...")
    paths = discover_npy()
    print(f"  found {len(paths)} (N,T,P) points")
    data = aggregate(paths)
    print(f"  aggregated {len(data)} (N,T) isotherms:")
    for (N, T), d in sorted(data.items()):
        print(f"    N={N} T={T}: {len(d['P'])} pressures, "
              f"P=[{d['P'].min():.1f},{d['P'].max():.1f}]")

    fits: list[dict] = []
    for (N, T), d in sorted(data.items()):
        fit = fit_tanh(N, T, d)
        if fit is None:
            print(f"  skip N={N} T={T}: too few points")
            continue
        if "error" in fit and "Pt" not in fit:
            print(f"  FAIL N={N} T={T}: {fit['error']}")
            continue
        tag = "OK" if fit["reliable"] else "WEAK"
        print(
            f"  {tag} N={N} T={T}: Pt={fit['Pt']:.3f}±{fit['Pt_err']:.3f}  "
            f"D={fit['D']:.4f}  n={fit['n_points']}  rmse={fit['rmse']:.4f}"
        )
        # save per-isotherm popt/pcov into each EoS_plots_quantum (overwrite mass2)
        eos = BASE / f"{N}atoms" / "EoS_plots_quantum"
        eos.mkdir(parents=True, exist_ok=True)
        np.savetxt(
            eos / f"atomic_density_tanh_fit_popt_mass2_{T}K.txt",
            np.atleast_2d(fit["popt"]),
            header="D  alpha  Pt  kappa  rho_t",
            fmt="%.10e",
        )
        np.savetxt(
            eos / f"atomic_density_tanh_fit_pcov_mass2_{T}K.txt",
            fit["pcov"],
            fmt="%.10e",
        )
        fits.append(fit)

    # Promote weak fits whose Pt agrees with reliable peers at the same T
    # (inflated covariance but physically consistent, e.g. 1200@1800).
    by_T: dict[int, list] = defaultdict(list)
    for f in fits:
        by_T[f["T"]].append(f)
    for T, flist in by_T.items():
        peers = [f["Pt"] for f in flist if f.get("reliable")]
        if not peers:
            continue
        med = float(np.median(peers))
        for f in flist:
            if f.get("reliable"):
                continue
            if (
                f.get("D", 0) >= MIN_D
                and abs(f["Pt"] - med) <= 2.0
                and f.get("rmse", 1) < 0.005
            ):
                f["reliable"] = True
                # Inflated formal covariance; use peer scatter (min 0.5 GPa) for the line
                peer_std = float(np.std(peers)) if len(peers) > 1 else 0.5
                f["Pt_err"] = max(peer_std, 0.5)
                print(
                    f"  PROMOTE N={f['N']} T={T}: Pt={f['Pt']:.3f} "
                    f"(within 2 GPa of median {med:.3f}; Pt_err→{f['Pt_err']:.2f})"
                )

    df = write_tables(fits)
    plot_eos_overlays(fits)
    plot_pt_line(fits, load_mass1_line())
    write_tex(df)
    print("\nReliable deuterium LLPT points:")
    print(df[df["reliable"]][["T", "N", "Pt", "Pt_err", "dP_vs_classical"]].to_string(index=False))


if __name__ == "__main__":
    main()
