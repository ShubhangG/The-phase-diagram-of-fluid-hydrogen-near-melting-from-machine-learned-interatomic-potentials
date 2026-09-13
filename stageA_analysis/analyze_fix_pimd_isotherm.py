#!/usr/bin/env python3
"""Block-average native LAMMPS fix pimd/langevin NPT logs and fit tanh EoS.

Burn-in 2 ps, blocks 0.5 ps, SEM = std(block means)/sqrt(n_blocks).
Density = N/V (atoms/Å^3). Pressure from centroid-virial estimator (GPa).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
CSV_HELPER = Path(
    "/work/hdd/bcqo/shubhanggoswami/lammps-pimd-mace-delta/scripts/lammps_pimd_to_csv.py"
)
BURN_PS = 2.0
BLOCK_PS = 0.5
KB_EV_PER_K = 8.617333262145e-5


def rho_of_P(P, D, alpha, Pt, kappa, rho_t):
    return D * np.tanh(alpha * (P - Pt)) + kappa * (P - Pt) + rho_t


def reblock(trace: np.ndarray, block_size: int) -> np.ndarray:
    nblock = len(trace) // block_size
    keep = nblock * block_size
    return trace[:keep].reshape(nblock, block_size).mean(axis=1)


def block_mean_sem(values: np.ndarray, times: np.ndarray, block_ps: float = BLOCK_PS) -> dict:
    values = np.asarray(values, float).ravel()
    times = np.asarray(times, float).ravel()
    dt = float(np.median(np.diff(times)))
    if not np.isfinite(dt) or dt <= 0:
        dt = float((times[-1] - times[0]) / max(len(times) - 1, 1))
    block_size = max(2, int(round(block_ps / dt)))
    blocks = reblock(values, block_size)
    mean = float(np.mean(blocks))
    sem = float(np.std(blocks, ddof=1) / np.sqrt(len(blocks))) if len(blocks) > 1 else float("nan")
    return {
        "mean": mean,
        "sem": sem,
        "n_blocks": int(len(blocks)),
        "block_ps": float(block_size * dt),
        "n_raw": int(len(values)),
        "dt_ps": dt,
    }


def ensure_csv(case_dir: Path, n_atoms: int) -> Path:
    out = case_dir / "analysis" / "lammps_pimd_thermo.csv"
    if out.is_file() and out.stat().st_size > 1000:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(CSV_HELPER), str(case_dir),
        "--n-atoms", str(n_atoms),
        "-o", str(out),
        "--dt", "0.0002",
    ]
    subprocess.check_call(cmd)
    return out


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # pressure_cv is MPa in the helper
    if "pressure_cv" in df.columns and df["pressure_cv"].median() > 500:
        df["P_GPa"] = df["pressure_cv"] / 1000.0
    else:
        df["P_GPa"] = df["pressure_cv"]
    return df


def bimodality(rho: np.ndarray, lo: float, hi: float) -> float:
    mid = 0.5 * (lo + hi)
    f = float(np.mean(rho > mid))
    return float(2.0 * min(f, 1.0 - f))


def analyze_case(case_dir: Path, n_atoms: int, p_nom: float) -> dict | None:
    logs = list(case_dir.glob("log.lammps.[0-9]*"))
    if not logs:
        return None
    csv_path = ensure_csv(case_dir, n_atoms)
    df = load_csv(csv_path)
    t = df["time"].to_numpy(float)
    t_max = float(t[-1])
    if t_max < BURN_PS + BLOCK_PS:
        return {
            "P_nom": p_nom,
            "t_max": t_max,
            "n_frames": int(len(df)),
            "incomplete": True,
        }
    m = t >= BURN_PS
    sub = df.loc[m]
    rho = sub["density"].to_numpy(float)
    ba = {
        "P": block_mean_sem(sub["P_GPa"], sub["time"]),
        "rho": block_mean_sem(rho, sub["time"]),
        "vol": block_mean_sem(sub["volume"], sub["time"]),
        "T": block_mean_sem(sub["temperature"], sub["time"]),
    }
    return {
        "P_nom": p_nom,
        "P_mean": ba["P"]["mean"],
        "P_sem": ba["P"]["sem"],
        "rho": ba["rho"]["mean"],
        "rho_sem": ba["rho"]["sem"],
        "vol": ba["vol"]["mean"],
        "vol_sem": ba["vol"]["sem"],
        "T_cv": ba["T"]["mean"],
        "T_cv_sem": ba["T"]["sem"],
        "n_frames": ba["rho"]["n_raw"],
        "n_blocks": ba["rho"]["n_blocks"],
        "block_ps": ba["rho"]["block_ps"],
        "t_max": t_max,
        "incomplete": False,
        "rho_trace": rho,
        "t_trace": sub["time"].to_numpy(float),
        "P_trace": sub["P_GPa"].to_numpy(float),
        "csv": str(csv_path),
    }


def fit_tanh(tab: pd.DataFrame, seed_pt: float) -> dict | None:
    p = tab["P_mean"].to_numpy(float)
    rho = tab["rho"].to_numpy(float)
    sig = np.maximum(tab["rho_sem"].to_numpy(float), 1e-6)
    if len(p) < 6:
        return None
    i0 = int(np.argmin(np.abs(p - seed_pt)))
    p0 = [max(0.005, 0.02 * rho[i0]), 0.6, seed_pt, 0.0015, float(rho[i0])]
    bounds = ([0.001, 0.01, p.min() - 15, 0.0, 0.3], [0.05, 8.0, p.max() + 15, 0.01, 0.7])
    popt, pcov = curve_fit(
        rho_of_P, p, rho, p0=p0, bounds=bounds, sigma=sig, absolute_sigma=True, maxfev=80000
    )
    perr = np.sqrt(np.maximum(np.diag(pcov), 0.0))
    rmse = float(np.sqrt(np.mean((rho - rho_of_P(p, *popt)) ** 2)))
    return {
        "D": float(popt[0]),
        "alpha": float(popt[1]),
        "Pt": float(popt[2]),
        "Pt_err": float(perr[2]),
        "kappa": float(popt[3]),
        "rho_t": float(popt[4]),
        "rmse": rmse,
        "popt": [float(x) for x in popt],
        "pcov": pcov.tolist(),
        "n_points": int(len(p)),
    }


def plot_eos(tab: pd.DataFrame, fit: dict | None, out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.errorbar(
        tab["P_mean"], tab["rho"], xerr=tab["P_sem"], yerr=tab["rho_sem"],
        fmt="o", capsize=3, color="C0", label="block avg",
    )
    if fit is not None:
        xx = np.linspace(tab["P_mean"].min() - 2, tab["P_mean"].max() + 2, 300)
        ax.plot(xx, rho_of_P(xx, *fit["popt"]), "k-", lw=1.6,
                label=rf"$P_t={fit['Pt']:.2f}\pm{fit['Pt_err']:.2f}$ GPa")
    ax.set_xlabel("Pressure (GPa)")
    ax.set_ylabel(r"Density (atoms/Å$^3$)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close()


def plot_traces(rows: list[dict], out: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    cmap = plt.cm.coolwarm
    ps = np.array([r["P_nom"] for r in rows])
    for r in rows:
        c = cmap((r["P_nom"] - ps.min()) / max(ps.max() - ps.min(), 1e-6))
        ax.plot(r["t_trace"], r["rho_trace"], color=c, lw=0.8, alpha=0.85,
                label=f"{r['P_nom']:g}")
    ax.set_xlabel("time (ps)")
    ax.set_ylabel(r"$\rho$ (atoms/Å$^3$)")
    ax.set_title(title)
    ax.legend(ncol=3, fontsize=8, title="P (GPa)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close()


def run_isotherm(run_root: Path, n_atoms: int, T: int, outdir: Path, seed_pt: float) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    incomplete = []
    for pdir in sorted(run_root.glob("p*/mass1/atomic/NPT_fix_pimd_mliap_cubic"),
                       key=lambda p: float(p.parts[-5][1:])):
        p_nom = float(pdir.parts[-5][1:])
        print(f"=== N={n_atoms} T={T} P={p_nom} ===")
        rec = analyze_case(pdir, n_atoms, p_nom)
        if rec is None:
            print("  no logs")
            continue
        if rec.get("incomplete"):
            print(f"  INCOMPLETE t_max={rec['t_max']:.3f} ps")
            incomplete.append(rec)
            continue
        print(
            f"  t={rec['t_max']:.2f} ps  P={rec['P_mean']:.3f}±{rec['P_sem']:.3f}  "
            f"rho={rec['rho']:.5f}±{rec['rho_sem']:.5f}"
        )
        rows.append(rec)

    if not rows:
        print("no complete pressures")
        return

    lo = min(r["rho"] for r in rows)
    hi = max(r["rho"] for r in rows)
    for r in rows:
        r["bimod"] = bimodality(r["rho_trace"], lo, hi)

    tab = pd.DataFrame(
        [{k: r[k] for k in (
            "P_nom", "P_mean", "P_sem", "rho", "rho_sem", "vol", "vol_sem",
            "T_cv", "T_cv_sem", "n_frames", "n_blocks", "block_ps", "bimod", "t_max",
        )} for r in rows]
    ).sort_values("P_nom")
    tab.to_csv(outdir / "eos_block_avg.csv", index=False)

    fit = fit_tanh(tab, seed_pt)
    if fit is not None:
        (outdir / "tanh_fit.json").write_text(json.dumps(
            {k: v for k, v in fit.items() if k != "pcov"} | {"pcov": fit["pcov"]},
            indent=2,
        ))
        print(f"tanh Pt={fit['Pt']:.3f}±{fit['Pt_err']:.3f}  D={fit['D']:.4f}  "
              f"alpha={fit['alpha']:.3f}  kappa={fit['kappa']:.4f}  rho_t={fit['rho_t']:.4f}")

    plot_eos(tab, fit, outdir / "eos_rho_vs_P.png",
             f"Quantum LAMMPS PIMD  N={n_atoms}  T={T} K  cubic")
    plot_traces(rows, outdir / "density_traces.png",
                f"Density traces  N={n_atoms}  T={T} K")

    lines = [
        f"# {n_atoms} @ {T} K — Stage A cubic `fix pimd` analysis",
        "",
        f"Burn-in **{BURN_PS} ps**, block **{BLOCK_PS} ps**.",
        f"Complete pressures: {len(rows)}. Incomplete: {len(incomplete)}.",
        "",
    ]
    if fit:
        lines.append(
            f"**Tanh fit:** $P_t = {fit['Pt']:.2f} \\pm {fit['Pt_err']:.2f}$ GPa, "
            f"$D={fit['D']:.4f}$, $\\alpha={fit['alpha']:.3f}$, "
            f"$\\kappa={fit['kappa']:.4f}$, $\\rho_t={fit['rho_t']:.4f}$, RMSE={fit['rmse']:.4f}"
        )
        lines.append("")
    lines += [
        "| P_nom | ⟨P⟩ ± SEM | ⟨ρ⟩ ± SEM | ⟨T_cv⟩ | bimod | t_max |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in tab.iterrows():
        lines.append(
            f"| {r['P_nom']:g} | {r['P_mean']:.2f} ± {r['P_sem']:.3f} | "
            f"{r['rho']:.5f} ± {r['rho_sem']:.5f} | {r['T_cv']:.0f} | "
            f"{r['bimod']:.2f} | {r['t_max']:.1f} |"
        )
    if incomplete:
        lines += ["", "Incomplete (excluded from fit):"]
        for r in incomplete:
            lines.append(f"- P={r['P_nom']:g}  t_max={r['t_max']:.3f} ps")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print(f"Wrote {outdir}")


def main() -> None:
    runs = Path("/work/hdd/bcqo/shubhanggoswami/lammps-pimd-mace-delta/runs")
    jobs = [
        (runs / "1200atoms" / "T2000", 1200, 2000, HERE / "analysis_1200_T2000", 149.0),
        (runs / "1200atoms" / "T2100", 1200, 2100, HERE / "analysis_1200_T2100", 142.0),
    ]
    for run_root, n_atoms, T, outdir, seed_pt in jobs:
        run_isotherm(run_root, n_atoms, T, outdir, seed_pt=seed_pt)


if __name__ == "__main__":
    main()
