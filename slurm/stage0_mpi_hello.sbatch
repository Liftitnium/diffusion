#!/bin/bash -l
# Stage 0 gate: output from every rank on both nodes, with differing hostnames.
#SBATCH --job-name=s0_mpi_hello
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=00:02:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
module list 2>&1
which mpicc mpirun
srun --mpi=list 2>&1
srun ./build/fp64-mpi/hello | sort
