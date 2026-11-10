#!/bin/bash -l
# Stage 5 on one GPU. nvcc exists only inside the course container on GPU nodes,
# so the job builds the GPU binaries itself (make runs outside, cuda-exec inside).
# Full run (pinned to haskell, so CPU and GPU timings come from one machine):
#   sbatch slurm/stage5_gpu.sbatch
# Tests only on the other GPU model (cross-GPU bit check), after the haskell job
# has finished, because both build into the same directories:
#   sbatch --nodelist=julia slurm/stage5_gpu.sbatch tests
#SBATCH --job-name=s5_gpu
#SBATCH --partition=gpu
#SBATCH --nodelist=haskell
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/logs/%x_%j.out

mode=${1:-all}
source env/modules_gpu.sh
hostname
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,clocks.max.memory --format=csv
cuda-exec nvcc --version | tail -n 2
make GPU=1 && make GPU=1 PREC=fp32 || { echo "build failed"; exit 1; }

# Correctness: GPU vs CPU, determinism, timing-CSV completeness (FP64), then
# determinism and the CSV check in FP32 (config C).
make GPU=1 test-gpu
make GPU=1 PREC=fp32 test-gpu
[ "$mode" = tests ] && exit 0

# Timing: GPU at N = 16..256 and the serial CPU at N = 16..128 (256 on one core
# takes 20 minutes; stage 4 has that number), FP64 (A) and FP32 (C), default
# stopping rule, 3 repeats each. One CSV; device and precision are columns. The
# CPU runs use the GPU binary (container gcc 13.3), so they also show whether a
# different compiler changes the CPU timing.
out=results/stage5.csv
for prec in fp64 fp32; do
    exe=build/$prec-gpu/diff
    for n in 16 32 64 128 256; do
        cuda-exec "$exe" --device gpu --n "$n" --repeat 3 --out "$out"
        echo "gpu $prec N=$n exit=$?"
    done
    for n in 16 32 64 128; do
        cuda-exec "$exe" --device cpu --n "$n" --repeat 3 --out "$out"
        echo "cpu $prec N=$n exit=$?"
    done
done
