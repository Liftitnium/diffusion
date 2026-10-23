#!/bin/bash -l
# Stage 2 gate: a baseline batch run writes complete CSV rows whose phase times
# add up to t_total within 2%. One rank of the MPI build, so MPI_Wtime is the clock.
# Build first on the login node: source env/modules.sh && make MPI=1
#SBATCH --job-name=s2_baseline
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
cat env/build_info.txt
srun ./build/fp64-mpi/diff --case box --n 64 --tol-k 1e-12 --tol-src 1e-10 \
     --repeat 3 --out results/stage2_baseline.csv
python3 tests/check_timing_csv.py results/stage2_baseline.csv
