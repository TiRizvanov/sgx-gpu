#!/bin/bash
# Runs tests/test_python.py, then tools/scf_benchmark.py with the pyscf.sgx
# reference on each system given (default water4_631gs water16_631gs), on one
# V100 node. Build on the head node first (make libsgx_gpu.so), then from the
# repository root:
#   PYTHON=<python with PySCF> sbatch scripts/run_python.sbatch [system ...]
# PYTHON defaults to .venv/bin/python. The reference SCF runs on the node's
# CPUs, hence the whole node's threads.
#SBATCH --job-name=sgx_python
#SBATCH --output=sgx_python_%j.out
#SBATCH --partition=v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=80
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00

set -euo pipefail

PYTHON=${PYTHON:-.venv/bin/python}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
if [ "$#" -eq 0 ]; then
    set -- water4_631gs water16_631gs
fi

"$PYTHON" tests/test_python.py
for system in "$@"; do
    echo
    "$PYTHON" tools/scf_benchmark.py "$system" --reference
done
