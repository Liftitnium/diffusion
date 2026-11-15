#!/bin/bash -l
# Stage 8: MPI with GPUs. The QOS allows one GPU per user, so both ranks share
# one GPU: correctness only (BUILD.md), and the timings below are labelled as
# shared-GPU runs, never scaling data.
# Build: nvcc inside the course container (cuda-exec), everything else and the
# link with the host mpicc against the static CUDA runtime; the binaries run
# natively under srun and need only the host's GPU driver.
#SBATCH --job-name=s8_gpu_mpi
#SBATCH --partition=gpu
#SBATCH --nodelist=haskell
#SBATCH --gres=gpu:1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules_gpu.sh
export OMP_NUM_THREADS=1
hostname
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader

# The GPU driver reaches EESSI-built binaries through EESSI's host_injections
# (job 29951: latest -> host); no LD_LIBRARY_PATH changes needed.
ls -l /cvmfs/software.eessi.io/host_injections/nvidia/x86_64/latest 2>&1 | head -1

make MPI=1 GPU=1 || { echo "build failed"; exit 1; }
B=build/fp64-mpi-gpu

for p in 1 2; do
    timeout 300 srun -n "$p" "$B/test_gpu_mpi"
    echo "test_gpu_mpi ranks=$p exit=$?"
done

# Phase split with 1 and 2 ranks on the shared GPU (correctness runs, not scaling).
out=results/stage8.csv
for n in 64 128; do
    for p in 1 2; do
        srun -n "$p" "$B/diff" --device gpu --n "$n" --repeat 3 --out "$out" > /dev/null
        echo "diff gpu ranks=$p N=$n exit=$?"
    done
done
