# Troubleshooting (Delta, LAMMPS PIMD + MACE)

## Segfault on multi-GPU with no LAMMPS banner

**Cause:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

**Fix:** unset it. Do not export it in job scripts.

## `ERROR: Must use pressure coupling with NPT ensemble`

The `fix pimd/langevin` line was split with `\`. Modern LAMMPS only continues with `&`, so `iso <P>` never parsed.

**Fix:** one physical line for the whole `fix` command (as in `in.pimd_langevin.mliap`).

## CUDA OOM

10 beads load MACE concurrently. On 40 GB A100s:

| GPUs | Typical use |
|------|-------------|
| 1 | OOM for 10 beads |
| 2 | OK for 360-atom mol/trans; atomic can OOM mid-run |
| 3 | Middle ground (~8.4 SU / 10 ps) |
| **4** | **Production default** — headroom for ≥360 atoms |
| 8 | Little wall-time gain, worse SU |

## Multi-node A40 / UCX errors (`rc`/`ud` unavailable)

Use:

```bash
export UCX_TLS=sm,self,cuda_copy,tcp
```

## Wrong OpenMPI / cublas

Use HPC-X OpenMPI from `nvhpc-hpcx-cuda12/25.3` and preload conda’s `libcublasLt.so.12` (see `slurm_fix_pimd_rhel9.sh`).

## `pimd/langevin` unknown

Binary built without `PKG_REPLICA=ON`. Use the replica build path in the README, or rebuild with `build/gpu-build-replica.sh`.

## Chained segments not continuing

Second job must see `restart.pimd.*` in the case directory. The submit script uses `--dependency=afterany`; if segment 1 fails, later segments still start — check `restart.pimd.*` and exit codes before trusting a chain.
