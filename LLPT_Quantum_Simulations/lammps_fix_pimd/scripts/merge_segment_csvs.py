#!/usr/bin/env python3
"""Concatenate analysis/lammps_pimd_thermo_seg*.csv into one trajectory CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("analysis_dir", type=Path)
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Default: <analysis_dir>/lammps_pimd_thermo_merged.csv",
    )
    args = ap.parse_args()
    files = sorted(args.analysis_dir.glob("lammps_pimd_thermo_seg*.csv"))
    if not files:
        raise SystemExit(f"No lammps_pimd_thermo_seg*.csv under {args.analysis_dir}")
    out = args.output or (args.analysis_dir / "lammps_pimd_thermo_merged.csv")
    header = None
    nrows = 0
    with out.open("w", newline="") as fo:
        w = None
        for fp in files:
            with fp.open(newline="") as fi:
                r = csv.reader(fi)
                h = next(r)
                if header is None:
                    header = h
                    w = csv.writer(fo)
                    w.writerow(header)
                elif h != header:
                    raise SystemExit(f"Header mismatch in {fp}")
                assert w is not None
                for row in r:
                    w.writerow(row)
                    nrows += 1
    print(f"Wrote {out} ({nrows} rows from {len(files)} segments)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
