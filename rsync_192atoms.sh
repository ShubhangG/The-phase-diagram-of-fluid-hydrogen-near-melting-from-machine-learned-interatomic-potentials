#!/bin/bash
# Rsync specific files from NCSA_DELTA 192atoms to current directory

SRC="/projects/illinois/grants/qmchamm/shared/shubhang/NCSA_DELTA_projects_bcqo/PIMD/isotopic_melting/192atoms"

rsync -av \
  --include='gen_xyz.py' \
  --include='in.mace.*.txt' \
  --include='input*.xml' \
  --include='merge_*' \
  --exclude='*' \
  "$SRC/" .

echo "Done. Synced to $(pwd)"
