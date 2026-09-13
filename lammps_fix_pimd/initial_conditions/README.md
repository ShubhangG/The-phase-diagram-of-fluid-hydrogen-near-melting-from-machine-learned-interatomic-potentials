# Bundled LAMMPS data files (cubic cells) used as t=0 geometry for every bead.
#
# One file per system size — used for all temperatures and pressures.
# NPT (fix pimd/langevin) sets the target T and P; the box will relax.
#
#   data_atomic_cubic_360.txt   — 360 H atoms,  L ≈ 8.71 Å
#   data_atomic_cubic_576.txt   — 576 H atoms,  L ≈ 10.12 Å
#   data_atomic_cubic_1200.txt  — 1200 H atoms, L ≈ 13.03 Å
#
# Sources (copied from the Delta LLPT scan trees for convenience):
#   360:  .../360atoms/T1600/p170/mass1/data_atomic_cubic.txt
#   576:  .../576atoms/T1700/p155/mass1/data_atomic_cubic.txt
#   1200: .../1200atoms/T1700/p164/mass1/data_atomic.txt  (cubic box)
