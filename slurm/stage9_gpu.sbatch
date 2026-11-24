#!/bin/bash -l
# Stage 9, GPU side of CPU vs GPU, on haskell (same node type as the CPU runs):
# one RTX 6000 Ada, FP64, five repeats, 128^3 at the default stopping rule and
# 256^3 for 300 outers (as the 32-rank CPU run) -> results/stage9_gpu.csv
#SBATCH --job-name=s9_gpu
#SBATCH --partition=gpu
#SBATCH --nodelist=haskell
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules_gpu.sh
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
make GPU=1 || { echo "build failed"; exit 1; }
cuda-exec build/fp64-gpu/diff --device gpu --n 128 --repeat 5 --out results/stage9_gpu.csv > /dev/null
echo "gpu 128^3 exit=$?"
cuda-exec build/fp64-gpu/diff --device gpu --n 256 --max-outer 300 --tol-k 0 --tol-src 0 \
    --repeat 5 --out results/stage9_gpu.csv > /dev/null 2>&1
echo "gpu 256^3 exit=$? (3 = fixed outer count, expected)"
