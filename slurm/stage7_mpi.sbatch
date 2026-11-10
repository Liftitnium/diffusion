#!/bin/bash -l
# Stage 7: MPI with 1D slabs on two nodes (4 ranks each), one OpenMP thread per
# rank. Builds the MPI binaries, then:
#   - test_mpi on 1, 2, 4, 8 ranks (8 spans both nodes): k and flux against the
#     serial solve, uneven slabs (nz = 23), one plane per rank (nz = 8 on 8 ranks),
#     determinism;
#   - one rank of the MPI build against the stage 1 oracle k (bit-identical expected);
#   - 8 ranks on nz = 8 (must work) and on nz = 7 (must stop with a message, not hang);
#   - the timing CSV check on 4 ranks.
#SBATCH --job-name=s7_mpi
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:20:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
module load SciPy-bundle/2023.07-gfbf-2023a   # python3 for the CSV check
export OMP_NUM_THREADS=1
make MPI=1 && make MPI=1 PREC=fp32 || { echo "build failed"; exit 1; }
B=build/fp64-mpi

for p in 1 2 4 8; do
    timeout 600 srun -n "$p" --cpu-bind=cores "$B/test_mpi"
    echo "test_mpi ranks=$p exit=$?"
done
timeout 300 srun -n 4 --cpu-bind=cores build/fp32-mpi/test_mpi
echo "test_mpi fp32 ranks=4 exit=$?"

echo "== one rank vs the oracle: stage 1 k at 64^3 is 0.93408960976482414"
srun -n 1 "$B/diff" --n 64 --tol-k 1e-12 --tol-src 1e-10 | cut -d' ' -f2-3

echo "== 8 ranks, nz = 8 (one plane each): must work"
timeout 120 srun -n 8 "$B/diff" --nx 16 --ny 16 --nz 8 --lz 50 --tol-k 1e-12 --tol-src 1e-10 | cut -d' ' -f2-3
echo "exit=${PIPESTATUS[0]}"
echo "== 8 ranks, nz = 7: must stop with a message (exit 2), not hang"
timeout 120 srun -n 8 "$B/diff" --nx 16 --ny 16 --nz 7
echo "exit=$? (124 would mean a hang killed by timeout)"

echo "== timing CSV on 4 ranks"
rm -f "$B/test_timing.csv"
srun -n 4 "$B/diff" --n 32 --repeat 2 --tol-k 1e-12 --tol-src 1e-10 --allow-dirty 1 \
    --out "$B/test_timing.csv" > /dev/null
python3 tests/check_timing_csv.py "$B/test_timing.csv"
cut -d, -f9,32 "$B/test_timing.csv"
