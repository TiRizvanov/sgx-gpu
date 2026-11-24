#!/bin/bash
# Profiles one run: Nsight Compute on the step 3 kernels, Nsight Systems on
# the whole K build. From the repository root, after make:
#   sbatch scripts/profile_gpu.sbatch [system dir] [tag]
#   sbatch scripts/profile_gpu.sbatch data/water4_631gs v1
# Reports: reports/<tag>_<system>.ncu-rep and .nsys-rep (tag defaults to the
# commit hash). Existing reports are never overwritten. The full Nsight
# Compute set replays the kernel about 40 times, so water16 does not fit in
# the 15-minute job limit; water4 does.
#SBATCH --job-name=sgx_profile
#SBATCH --output=sgx_profile_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00

set -euo pipefail

CUDA_BIN=${CUDA_HOME:-/usr/local/cuda}/bin
SYSTEM=${1:-data/water4_631gs}
TAG=${2:-$(git rev-parse --short HEAD)}
REPORT=reports/${TAG}_$(basename "$SYSTEM")
mkdir -p reports

# Step 3 is one contract_potential_kernel instance per pair class since idea 5
# (ss, ps, pp, ds, dp, dd), one launch each per K build; the report holds all six.
# "$CUDA_BIN/ncu" --kernel-name contract_potential_kernel --launch-count 1 --set full \  # v2a
# "$CUDA_BIN/ncu" --kernel-name regex:^contract_ --launch-count 3 --set full \  # as1
env TMPDIR=~/cs599/tmp "$CUDA_BIN/ncu" --kernel-name regex:^contract_ --launch-count 6 --set full \
    -o "$REPORT" ./sgx_gpu "$SYSTEM" --repeat 1
"$CUDA_BIN/nsys" profile --trace=cuda --stats=true -o "$REPORT" ./sgx_gpu "$SYSTEM" --repeat 1
