#!/bin/bash
#SBATCH --job-name=lmp_replica_build
#SBATCH --account=bcqo-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=64g
#SBATCH --time=03:00:00
#SBATCH --output=build_%j.out
#SBATCH --error=build_%j.err

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
chmod +x "${ROOT}/gpu-build-replica.sh"
"${ROOT}/gpu-build-replica.sh"
