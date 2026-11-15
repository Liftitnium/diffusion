#!/bin/bash -l
# Before stage 9: why did stage 7's 4-rank run spend about 2 ms per halo
# exchange? Ping-pong and Allgather in different placements, plus the QOS
# limits and the transports OpenMPI picks. Two nodes, 2 ranks per node, each
# rank given a whole core (2 hardware threads) by the allocation.
#SBATCH --job-name=mpi_latency
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:10:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
echo "== allocation: $SLURM_JOB_NODELIST"
echo "== QOS and association limits"
sacctmgr -n -p show assoc user="$USER" format=account,qos,maxtres,grptres 2>&1 | head -5
sacctmgr -n -p show qos format=name,maxtrespu,maxtres,maxwall 2>&1 | head -10
echo "== OpenMPI transports"
ompi_info 2>/dev/null | grep -E "MCA (pml|btl|mtl):" | sed 's/^ *//'
command -v ucx_info >/dev/null && ucx_info -v | head -2
env | grep -E "^(OMPI_MCA|UCX_)" || echo "no OMPI_MCA_* / UCX_* variables set"

make MPI=1 || { echo "build failed"; exit 1; }
P=build/fp64-mpi/mpi_pingpong

echo "== A: 2 ranks, one node, each a whole core, bound to cores"
srun -N 1 -n 2 -c 2 --cpu-bind=cores "$P"
echo "== B: 2 ranks, one node, one hardware thread each (as stage 7: -c 1), default binding"
srun -N 1 -n 2 -c 1 "$P"
echo "== C: 2 ranks, one per node, bound to cores"
srun -N 2 -n 2 --ntasks-per-node=1 -c 2 --cpu-bind=cores "$P"
echo "== D: 4 ranks over both nodes (2 + 2), bound to cores, with OpenMPI's transport choice"
OMPI_MCA_pml_base_verbose=10 OMPI_MCA_btl_base_verbose=10 \
    srun -N 2 -n 4 -c 2 --cpu-bind=cores "$P" 2>&1 | grep -vE "^\[.*(mca|base).*(query|open|close|register)" | head -60
