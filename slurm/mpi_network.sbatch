#!/bin/bash -l
# Second latency probe: is inter-node MPI slow because TCP uses a slow
# interface, or is the link itself slow? Prints the interfaces and a raw ping
# between the two nodes, then repeats the one-rank-per-node ping-pong with
# OpenMPI's TCP transport restricted to each interface the nodes share.
# Pick the pair at submit time, e.g. --nodelist=haskell,julia (default: any 2).
#SBATCH --job-name=mpi_network
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:10:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "== nodes: ${nodes[*]}"
for n in "${nodes[@]}"; do
    echo "-- $n interfaces (name, state, addresses) and link speeds"
    srun -N 1 -n 1 -w "$n" bash -c 'ip -br addr; for i in /sys/class/net/*; do printf "%s speed=%s Mb/s mtu=%s\n" "${i##*/}" "$(cat $i/speed 2>/dev/null)" "$(cat $i/mtu)"; done'
done
echo "== raw ping ${nodes[0]} -> ${nodes[1]}"
srun -N 1 -n 1 -w "${nodes[0]}" ping -c 5 -q "${nodes[1]}" 2>&1 | tail -2

make MPI=1 || { echo "build failed"; exit 1; }
P=build/fp64-mpi/mpi_pingpong
echo "== ping-pong, OpenMPI's default TCP interface choice"
srun -N 2 -n 2 --cpu-bind=cores "$P"
# Every interface that is up on the first node, except loopback and docker-style bridges.
for i in $(srun -N 1 -n 1 -w "${nodes[0]}" ip -br link | awk '$2 == "UP" && $1 != "lo" && $1 !~ /^(docker|br-|veth|virbr)/ { sub(/@.*/, "", $1); print $1 }'); do
    echo "== ping-pong over $i only"
    OMPI_MCA_btl_tcp_if_include=$i timeout 120 srun -N 2 -n 2 --cpu-bind=cores "$P" 2>&1 | grep -vE "^  rank"
done
