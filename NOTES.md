# NOTES

Dated log: what was run (commit, command), what was predicted, what happened, what surprised.

## 2026-10-21 · Stage 0 (local half)

Environment inspected on the dev Mac (not the cluster):
- Apple M3, 8 cores, 8 GB RAM, macOS (Darwin 25.2.0), GNU Make 3.81, git 2.50.1
- `cc`/`gcc`/`clang` are all Apple clang 21.0.0; plain clang rejects `-fopenmp`. Homebrew `libomp` is present, so OpenMP here would need `-Xpreprocessor -fopenmp -lomp` (decide at stage 6).
- No `mpicc`, `nvcc`, `sbatch`. Python 3.14.7 without scipy/numpy (needed only for stage 3's check).

Local gate result: `make test` and `make PREC=fp32 test` both PASS (sizeof(real) 8 and 4).

Stage 0's real gate is still open and is the owner's: two-node `srun` hello with differing hostnames, and a GPU job printing model and compute capability. Copy the working `module load` lines into `env/modules.sh` when they work (not created yet, to avoid guessed names).

## 2026-10-21 · Stage 0 (cluster half)

Cluster: login node `rust` (4 cores visible). Compute nodes `haskell` (2x RTX 6000 Ada) and `julia` (1x "rtx6000bb"), both in partitions cpu (default, 7 d), gpu (3 d), interactive (8 h). EESSI 2023.06 software stack (zen4).
Built at 8143211 with `source env/modules.sh && make MPI=1` (mpicc -> GCC 12.3.0 from OpenMPI/4.1.5-GCC-12.3.0). Plain `srun` works; plugins available: none, pmi2, pmix (pmix_v5).

- MPI hello, job 24249, `sbatch slurm/stage0_mpi_hello.sbatch`: 4 ranks, ranks 0-1 on haskell, 2-3 on julia, COMPLETED 0:0. **PASS** (every rank printed, hostnames differ).
- GPU jobs 24250 (haskell) and 24251 (julia): first pending with reason Resources because all 3 GPUs were allocated (AllocTRES gres/gpu=2 and 1; no drain, no reservation; other users' running jobs are hidden from squeue). Both later COMPLETED 0:0:
  - haskell (21:00:55): NVIDIA RTX 6000 Ada Generation, compute capability 8.9, 49140 MiB, driver 580.126.09
  - julia (17:40:41): NVIDIA RTX PRO 6000 Blackwell Server Edition, compute capability 12.0, 97887 MiB, driver 580.126.09
  **PASS.**

**Stage 0 gate: PASS** (MPI two-node hello and GPU job both OK).

Surprise / note for stage 5 (unverified, from general knowledge): both are workstation-class GPUs, whose FP64 throughput is a small fraction of FP32 (believed to be about 1/64). The sweep is bandwidth-bound, so FP64 timings may suffer less than that ratio suggests, but FP64-vs-FP32 speedups on these cards must not be read as pure bandwidth effects. Check the real FP64 rate before interpreting stage 5 numbers. The two nodes have different GPU generations, so record the node with every GPU result and never mix them in one comparison.
