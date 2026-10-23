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

## 2026-10-23 · Stage 1 predictions (written before any solver code exists)

Case: one group, bare box, zero flux on all faces (ghost = -adjacent), D = 1.2 cm, Sigma_a = 0.020 /cm, nuSigma_f = 0.022 /cm (TOPIC.md illustrative numbers). Red-black Gauss-Seidel, omega = 1.0, fixed inner sweeps per outer, tol_k = 1e-12, tol_src = 1e-10 for the tests.

Reference values (Python, from the TOPIC.md formulas):
- 100 cm cube: k_cont = 0.9340613176; k_disc = 0.934513653458 (N=16), 0.934174469496 (32), 0.934089609796 (64), 0.934068390889 (128).
- 80 x 100 x 120 cm box, h = 5, 2.5, 1.25 cm: k_cont = 0.9221468940; k_disc = 0.922515967866 (16,20,24), 0.922239209449 (32,40,48), 0.922169975764 (64,80,96).

Predictions:
1. Solver k matches k_disc to better than 1e-9 relative at every mesh (only iteration error is left).
2. Error against k_cont falls by 3.998, 3.999, 4.000 per doubling (these are properties of the discrete formula, so the solver should reproduce them to about 4 digits).
3. The non-cubic box passes the same two checks.
4. Swapping x and z (lengths and counts together) changes k by less than 1e-10 relative; any bigger difference means a stride bug.
5. Cost: with a near-converged shape, the k error should shrink by the Gauss-Seidel rate of the fundamental mode per inner sweep, rho_GS = 0.783, 0.939, 0.984, 0.996 for N = 16, 32, 64, 128. So total inner sweeps of roughly 110, 400, 1600, 6300: about 4x per doubling, independent of how sweeps are split between outer and inner. Guess: the k criterion, not the source criterion, decides when to stop.
6. Trap to watch: stopping on |dk| < 1e-12 leaves a true k error of about dk / (n_inner * (1 - rho_GS)), so roughly 50x the last dk at N = 128 with 5 inner sweeps. Still far below 1e-9, so the discrete check should not be affected.
