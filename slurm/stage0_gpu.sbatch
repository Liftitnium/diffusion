#!/bin/bash -l
# Stage 0 gate: the GPU job prints the model and compute capability.
# Pick the node at submit time: sbatch --nodelist=haskell ... or --nodelist=julia ...
#SBATCH --job-name=s0_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:02:00
#SBATCH --output=slurm/logs/%x_%j.out

hostname
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
