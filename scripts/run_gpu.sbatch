#!/bin/bash
# Runs sgx_gpu on every system in data/ on one V100 node.
# Build on the head node first (make), then from the repository root:
#   sbatch scripts/run_gpu.sbatch
#SBATCH --job-name=sgx_gpu
#SBATCH --output=sgx_gpu_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

set -euo pipefail

for system in data/*/; do
    ./sgx_gpu "$system" --repeat 3
    echo
done
