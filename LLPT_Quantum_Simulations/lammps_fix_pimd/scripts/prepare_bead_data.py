#!/usr/bin/env python3
"""Extract last frame of each i-PI bead extxyz into LAMMPS data files for fix pimd."""
from __future__ import annotations

import argparse
import re
from glob import glob
from pathlib import Path

import numpy as np

MASS_H = 1.008
LATTICE_RE = re.compile(r'Lattice="([^"]+)"')


def read_last_extxyz_frame(path: Path, n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (cell_diag_xyz, positions[N,3]) from the last frame of an extxyz."""
    frame_lines = n_atoms + 2
    frame_bytes_guess = 120 * frame_lines
    size = path.stat().st_size
    with path.open("rb") as f:
        f.seek(max(0, size - max(frame_bytes_guess * 3, 200000)))
        chunk = f.read().decode("utf-8", errors="replace")
    lines = chunk.splitlines()
    start = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() == str(n_atoms):
            if i + frame_lines <= len(lines):
                start = i
                break
    if start is None:
        lines = path.read_text().splitlines()
        n_frames = len(lines) // frame_lines
        if n_frames < 1:
            raise RuntimeError(f"No frames in {path}")
        start = (n_frames - 1) * frame_lines

    header = lines[start + 1]
    m = LATTICE_RE.search(header)
    if not m:
        raise RuntimeError(f"No Lattice in header of {path}: {header[:120]}")
    vals = [float(x) for x in m.group(1).split()]
    if len(vals) < 9:
        raise RuntimeError(f"Bad Lattice in {path}: {vals}")
    lat = np.array([vals[0], vals[4], vals[8]], dtype=float)
    pos = np.zeros((n_atoms, 3), dtype=float)
    for i in range(n_atoms):
        toks = lines[start + 2 + i].split()
        pos[i] = [float(toks[1]), float(toks[2]), float(toks[3])]
    return lat, pos


def write_lammps_data(path: Path, cell: np.ndarray, pos: np.ndarray) -> None:
    n_atoms = pos.shape[0]
    with path.open("w") as f:
        f.write("LAMMPS data from i-PI last bead frame\n\n")
        f.write(f"{n_atoms} atoms\n")
        f.write("1 atom types\n\n")
        f.write(f"0.0 {cell[0]:.10f} xlo xhi\n")
        f.write(f"0.0 {cell[1]:.10f} ylo yhi\n")
        f.write(f"0.0 {cell[2]:.10f} zlo zhi\n\n")
        f.write("Masses\n\n")
        f.write(f"1 {MASS_H:.16f}\n\n")
        f.write("Atoms # atomic\n\n")
        for i, (x, y, z) in enumerate(pos, start=1):
            f.write(f"{i} 1 {x:.10f} {y:.10f} {z:.10f}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extxyz-glob", required=True, help="Glob for bead merged_*.extxyz")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--nbeads", type=int, default=10)
    ap.add_argument("--n-atoms", type=int, default=360)
    ap.add_argument(
        "--fallback-data",
        type=Path,
        default=None,
        help="If extxyz missing, copy this data file to all beads",
    )
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    paths = sorted(Path(p) for p in glob(args.extxyz_glob))
    if len(paths) < args.nbeads:
        if args.fallback_data is None or not args.fallback_data.is_file():
            raise SystemExit(
                f"Found {len(paths)} extxyz, need {args.nbeads}, and no fallback"
            )
        raw = args.fallback_data.read_text()
        for b in range(1, args.nbeads + 1):
            out = args.outdir / f"data.bead{b:02d}"
            out.write_text(raw)
            print(f"Wrote fallback {out}")
        return

    by_idx = {}
    for p in paths:
        idx = int(p.stem.split("_")[-1])
        by_idx[idx] = p

    for b in range(args.nbeads):
        p = by_idx[b]
        cell, pos = read_last_extxyz_frame(p, args.n_atoms)
        out = args.outdir / f"data.bead{b + 1:02d}"
        write_lammps_data(out, cell, pos)
        print(f"Wrote {out} from {p.name} cell={cell}")


if __name__ == "__main__":
    main()
