#!/bin/bash -l
# Stage 4: FP64 vs FP32 k on the one-group 100 cm cube, N = 32, 64, 128, 256.
# One array task per configuration, so the four run side by side on one core each:
#   0 A    FP64, spec default stopping rule (tol_k 1e-6, tol_src 1e-5)
#   1 Aref FP64 at tol_k 1e-12, tol_src 1e-10 (size of the unfinished iteration)
#   2 C    FP32 arithmetic and storage, FP64 reductions, default rule
#   3 B    FP32 everywhere, default rule
# Build all three binaries from a clean tree BEFORE submitting (the tasks share
# build directories, so they must not compile):
#   make && make PREC=fp32 && make PREC=fp32 ACC=real
# Each task appends to its own CSV, so no two tasks write the same file.
#SBATCH --job-name=s4_prec
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=slurm/logs/%x_%A_%a.out

source env/modules.sh
default="--tol-k 1e-6 --tol-src 1e-5"
case $SLURM_ARRAY_TASK_ID in
    0) cfg=A;    exe=build/fp64/diff;         tol=$default ;;
    1) cfg=Aref; exe=build/fp64/diff;         tol="--tol-k 1e-12 --tol-src 1e-10" ;;
    2) cfg=C;    exe=build/fp32/diff;         tol=$default ;;
    3) cfg=B;    exe=build/fp32-accreal/diff; tol=$default ;;
    *) echo "unknown array index $SLURM_ARRAY_TASK_ID"; exit 2 ;;
esac
echo "config $cfg: $exe $tol on $(hostname)"
cat env/build_info.txt

# The same safety cap for every configuration; a capped run exits 3 and is
# recorded with hit_cap=1, and the remaining meshes still run.
for n in 32 64 128 256; do
    # shellcheck disable=SC2086
    "$exe" --n "$n" $tol --max-outer 30000 --out "results/stage4_$cfg.csv"
    echo "N=$n exit=$?"
done
