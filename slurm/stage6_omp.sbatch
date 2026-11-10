#!/bin/bash -l
# Stage 6: OpenMP on one haskell node. Builds the OMP binaries, runs make test in
# them (thread consistency, determinism, oracle at 1 thread), then times
# 1, 2, 4, ... threads up to the physical cores Slurm gave the job:
#   128^3 at the default stopping rule (k must agree across thread counts), and
#   256^3 for exactly 100 outer iterations (timing only; rows have hit_cap=1).
# FP64 and FP32 (config C), 3 repeats each.
#   sbatch slurm/stage6_omp.sbatch          # everything
#   sbatch slurm/stage6_omp.sbatch tests    # build and tests only
#SBATCH --job-name=s6_omp
#SBATCH --partition=cpu
#SBATCH --nodelist=haskell
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/%x_%j.out

mode=${1:-all}
source env/modules.sh
module load SciPy-bundle/2023.07-gfbf-2023a   # python3 + scipy for make test
hostname
lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node)"
# Physical cores in this job's CPU set (Slurm may hand out both SMT threads of a core).
cores=$(python3 -c "import os
c = os.sched_getaffinity(0)
t = lambda n, f: open(f'/sys/devices/system/cpu/cpu{n}/topology/{f}').read().strip()
print(len({(t(n, 'physical_package_id'), t(n, 'core_id')) for n in c}))")
echo "cpus in job: $(nproc), physical cores: $cores"

export OMP_PROC_BIND=close OMP_PLACES=cores
make OMP=1 && make OMP=1 PREC=fp32 || { echo "build failed"; exit 1; }
OMP_NUM_THREADS=4 OMP_DISPLAY_AFFINITY=true build/fp64-omp/diff --n 16 > /dev/null

# test_omp sets its own thread counts (1 to 8); the other tests use 8.
export OMP_NUM_THREADS=8
make OMP=1 test
make OMP=1 PREC=fp32 test
[ "$mode" = tests ] && exit 0

out=results/stage6.csv
for prec in fp64 fp32; do
    exe=build/$prec-omp/diff
    for t in 1 2 4 8 16 32 64; do
        [ "$t" -le "$cores" ] || continue
        export OMP_NUM_THREADS=$t
        "$exe" --n 128 --repeat 3 --out "$out" > /dev/null
        echo "$prec 128^3 threads=$t exit=$?"
        "$exe" --n 256 --repeat 3 --max-outer 100 --tol-k 0 --tol-src 0 --out "$out" \
            > /dev/null 2>&1
        echo "$prec 256^3 (100 outers) threads=$t exit=$? (3 = cap, expected)"
    done
done
