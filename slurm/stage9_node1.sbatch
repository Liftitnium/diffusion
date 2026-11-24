#!/bin/bash -l
# Stage 9, one node (haskell): our QOS allows 64 CPUs = 32 physical cores, so
# "a full node" here means 32 cores. Each rank gets whole cores (2 hardware
# threads per core). One MPI+OpenMP binary for every CPU run; with
# OMP_NUM_THREADS=1 it is the pure-MPI code (bit-identical to serial per rank).
# Five repeats per configuration, default stopping rule unless noted.
#   strong:  128^3, 1-32 ranks                     -> results/stage9_strong.csv
#   weak:    128 x 128 x 32 per rank, 500 outers   -> results/stage9_weak.csv
#   hybrid:  128^3, ranks x threads = 32 cores     -> results/stage9_hybrid.csv
#   CPU side of CPU vs GPU: 256^3, 300 outers, 32 ranks -> results/stage9_cpu256.csv
#SBATCH --job-name=s9_node1
#SBATCH --partition=cpu
#SBATCH --nodelist=haskell
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node)"
make MPI=1 OMP=1 || { echo "build failed"; exit 1; }
B=build/fp64-mpi-omp
export OMP_PROC_BIND=close OMP_PLACES=cores

echo "== correctness of the hybrid build: 4 ranks x 4 threads against serial"
OMP_NUM_THREADS=4 srun -n 4 -c 8 --cpu-bind=cores "$B/test_mpi"
echo "test_mpi hybrid exit=$?"

export OMP_NUM_THREADS=1
for p in 1 2 4 8 16 32; do
    srun -n "$p" -c 2 --cpu-bind=cores "$B/diff" --n 128 --repeat 5 \
        --out results/stage9_strong.csv > /dev/null
    echo "strong ranks=$p exit=$?"
done

for p in 1 2 4 8 16 32; do
    srun -n "$p" -c 2 --cpu-bind=cores "$B/diff" --nx 128 --ny 128 --nz $((32 * p)) \
        --lz $((25 * p)) --max-outer 500 --tol-k 0 --tol-src 0 --repeat 5 \
        --out results/stage9_weak.csv > /dev/null 2>&1
    echo "weak ranks=$p exit=$? (3 = fixed outer count, expected)"
done

for r in 1 2 4 8 16 32; do
    t=$((32 / r))
    OMP_NUM_THREADS=$t srun -n "$r" -c $((2 * t)) --cpu-bind=cores "$B/diff" --n 128 \
        --repeat 5 --out results/stage9_hybrid.csv > /dev/null
    echo "hybrid ranks=$r threads=$t exit=$?"
done

srun -n 32 -c 2 --cpu-bind=cores "$B/diff" --n 256 --max-outer 300 --tol-k 0 --tol-src 0 \
    --repeat 5 --out results/stage9_cpu256.csv > /dev/null 2>&1
echo "cpu 256^3 32 ranks exit=$? (3 = fixed outer count, expected)"
