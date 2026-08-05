# Two-phase NPT coexistence (2048 atoms) — share package for Ricky / DeepMD
#
# Starting config (frozen-closed solid|liquid slab, built at 225 GPa density):
#   configs/data.twophase.relaxed.txt
#
# Do NOT warm-equilibrate at coexistence T after close — that biases liquid.

## Quick start (MACE / MLIAP as currently wired)

```bash
cd twophase
# Example: p=225 GPa, T=1400..1800 / 100 K, 5 ps each
PRESS=225 TEMPS="$(seq 1400 100 1800)" bash submit_npt_twophase.sh

# Example: reuse same start at p=200 GPa
PRESS=200 TEMPS="$(seq 1500 100 1800)" bash submit_npt_twophase.sh
```

Runs land in `p{P}/twophase/NPT_mliap/{T}/` with `lammps.out.init.txt`, `dump.init.atom`, `data.final`.

## Protocol notes
- Ensemble: anisotropic NPT (+ tilt), `dt=0.0005` ps, 10000 steps = 5 ps
- New Maxwell velocities at target T from the frozen-closed start
- Thermostat: `tdamp = 10*dt` (same as production MACE runs; kinetic T std ~ T√(2/3N) is expected)

## Analysis helpers
```bash
# merge thermo + dumps, then CV slab map (atomic H)
python scripts/lammps_out_reader_twophase.py -p 225 -t 1600
python scripts/ricky_two_phase_processing_atomic.py -p 225 -t 1600 --metric cv
```
Update hard-coded `ROOT` paths inside those scripts to this repo’s `twophase/` if needed.

## DeepMD
See top-level `DEEPMD_SWAP.md`: replace `pair_style mliap ...` in
`lammps_inputs/in.mace.mlip.NPT.twophase.txt` and point `slurm_*.sh` at a DeepMD LAMMPS build.
