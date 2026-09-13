#!/bin/bash
# Prepare data.beadXX from a single LAMMPS data file (same IC for all beads),
# or from i-PI merged_*.extxyz last frames via prepare_bead_data.py.
#
# Usage:
#   ./scripts/prepare_bead_ics.sh --outdir T1600/p170/.../NPT_fix_pimd_mliap \
#       --data /path/to/data_atomic_cubic.txt --nbeads 10
#   ./scripts/prepare_bead_ics.sh --outdir ... --extxyz-glob 'merged_*.extxyz' --nbeads 10

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

OUTDIR=""
DATA=""
EXTXYZ_GLOB=""
NBEADS=10
NATOMS=360

while [[ $# -gt 0 ]]; do
  case "$1" in
    --outdir) OUTDIR="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --extxyz-glob) EXTXYZ_GLOB="$2"; shift 2 ;;
    --nbeads) NBEADS="$2"; shift 2 ;;
    --n-atoms) NATOMS="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -n "$OUTDIR" ]] || { echo "Need --outdir"; exit 1; }
mkdir -p "$OUTDIR"

if [[ -n "$EXTXYZ_GLOB" ]]; then
  python3 "${REPO_ROOT}/scripts/prepare_bead_data.py" \
    --extxyz-glob "$EXTXYZ_GLOB" \
    --outdir "$OUTDIR" \
    --nbeads "$NBEADS" \
    --n-atoms "$NATOMS"
elif [[ -n "$DATA" ]]; then
  [[ -f "$DATA" ]] || { echo "Missing $DATA"; exit 1; }
  for b in $(seq 1 "$NBEADS"); do
    printf -v bb "%02d" "$b"
    cp -f "$DATA" "${OUTDIR}/data.bead${bb}"
  done
  echo "Wrote ${NBEADS} copies of $DATA -> $OUTDIR/data.bead*"
else
  echo "Provide --data or --extxyz-glob"
  exit 1
fi
