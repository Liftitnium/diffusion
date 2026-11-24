#!/bin/bash -l
# Stage 9, two nodes, 16 cores each (64 CPUs, the QOS limit). First the
# network probe from the latency investigation: interfaces, a raw ping, and
# the ping-pong over each interface. If one interface moves a 128^3 halo plane
# more than twice as fast as OpenMPI's default choice, the scaling runs use it
# (logged). Then:
#   strong, 128^3, 2 (1+1), 16 (8+8), 32 (16+16) ranks -> results/stage9_strong_2node.csv
#   weak, 32 ranks (16+16), 128 x 128 x 32 per rank   -> results/stage9_weak_2node.csv
#SBATCH --job-name=s9_node2
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
echo "== nodes: ${nodes[*]}"
for n in "${nodes[@]}"; do
    echo "-- $n interfaces and link speeds"
    srun -N 1 -n 1 -w "$n" bash -c 'ip -br addr; for i in /sys/class/net/*; do printf "%s speed=%s Mb/s mtu=%s\n" "${i##*/}" "$(cat $i/speed 2>/dev/null)" "$(cat $i/mtu)"; done'
done
echo "== raw ping ${nodes[0]} -> ${nodes[1]}"
srun -N 1 -n 1 -w "${nodes[0]}" ping -c 5 -q "${nodes[1]}" 2>&1 | tail -2

make MPI=1 OMP=1 || { echo "build failed"; exit 1; }
B=build/fp64-mpi-omp
plane_us() { awk '/ 135200 bytes/ { print $8 }'; }   # one-way time of a 128^3 plane

echo "== ping-pong, default interface choice"
out=$(srun -N 2 -n 2 --ntasks-per-node=1 -c 2 --cpu-bind=cores "$B/mpi_pingpong")
echo "$out"
best_t=$(echo "$out" | plane_us); best_if=default
for i in $(srun -N 1 -n 1 -w "${nodes[0]}" ip -br link | awk '$2 == "UP" && $1 != "lo" && $1 !~ /^(docker|br-|veth|virbr)/ { sub(/@.*/, "", $1); print $1 }'); do
    echo "== ping-pong over $i only"
    out=$(OMPI_MCA_btl_tcp_if_include=$i timeout 120 srun -N 2 -n 2 --ntasks-per-node=1 -c 2 \
          --cpu-bind=cores "$B/mpi_pingpong" 2>&1 | grep -v "^  rank")
    echo "$out"
    t=$(echo "$out" | plane_us)
    if [ -n "$t" ] && awk -v a="$t" -v b="$best_t" 'BEGIN { exit !(a < b / 2) }'; then
        best_t=$t; best_if=$i
    fi
done
if [ "$best_if" != default ]; then export OMPI_MCA_btl_tcp_if_include=$best_if; fi
echo "== scaling runs use interface: $best_if (128^3 plane one way: $best_t us)"

export OMP_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores
for p in 2 16 32; do
    srun -N 2 -n "$p" --ntasks-per-node=$((p / 2)) -c 2 --cpu-bind=cores "$B/diff" --n 128 \
        --repeat 5 --out results/stage9_strong_2node.csv > /dev/null
    echo "strong 2 nodes ranks=$p exit=$?"
done
srun -N 2 -n 32 --ntasks-per-node=16 -c 2 --cpu-bind=cores "$B/diff" --nx 128 --ny 128 \
    --nz 1024 --lz 800 --max-outer 500 --tol-k 0 --tol-src 0 --repeat 5 \
    --out results/stage9_weak_2node.csv > /dev/null 2>&1
echo "weak 2 nodes ranks=32 exit=$? (3 = fixed outer count, expected)"
