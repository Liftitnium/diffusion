# BACKLOG

Ideas parked until a tier is complete. Do not work from this during a stage.

- Decide OpenMP flags for macOS clang + Homebrew libomp (stage 6).
- Spec vs docs: BUILD.md's precision.h sketch has no store_t and CUDA.md uses compute_t; the project spec's names (real, store_t, accum_t) win. Revisit compute_t if config F needs it.
- Install numpy/scipy (stage 3 check) once the owner approves.
- Stage 1 surprise: total sweeps are 2-4x the Gauss-Seidel prediction (effective rate near rho_J). Test whether folding the zero-flux boundary into the diagonal (no lagged ghost) restores the rho_J^2 rate. Would change the oracle, so only with the owner's decision.
- make test takes 48 s, about 40 s of it the 128^3 cube. Consider a fast default suite plus a `make test-slow` target, if the owner agrees (the 128^3 level is part of the stage 1 check).
- Fine-mesh reference runs: at fixed tol_k the true k error grows about 4x per halving of h; pick tol_k for 256^3 and above from the measured trend before stage 4.
- nvcc contraction: pick the matching choice for CUDA builds (nvcc fuses by default; --fmad=false) in stage 5, so GPU and CPU round alike by rule.
- Test the reduce-phase hypothesis (latency-bound ordered sums): compare against a version with 4 independent accumulators. Changes summation order, so it is a precision-study question, not a free speedup.
- Stage 4 follow-up: fixed-iteration comparison (A, C, B after exactly the same number of outers) and/or C at a tighter rule, so C's sub-pcm roundoff is not mixed with the 57 pcm stopping-rule error. Also explain B's negative sign and its dk = 0 stops. Precision-study work (stage 11), not stage 5.
- Stage 5 follow-ups: (1) julia cross-GPU bit check (sbatch --nodelist=julia slurm/stage5_gpu.sbatch tests) when julia is free; (2) reduce share 26-33% at 256^3: try computing interior indices without 64-bit div/mod (loop over k, j, i rows), measure; (3) test the L2-cache explanation of the 85% sweep bandwidth at 128^3 with 160^3 and 192^3; (4) define FP32 GPU-vs-CPU tolerances; (5) the GPU-vs-CPU k tolerance of 1e-12 is about to measure the CPU's serial-sum error at 512^3.
- Stage 6 follow-ups: (1) print the job's CPU set and OMP_DISPLAY_AFFINITY for every thread count, map cores to CCDs (lscpu -e, L3 ids) and replot 256^3 speedup against CCDs used; consider OMP_PLACES/--cpu-bind choices that spread over CCDs; (2) merge the three ghost-face loops (and possibly the sweep) into one parallel region to cut fork/join cost at high thread counts; (3) a STREAM run on the same core sets (Ceiling tier) to put numbers on the bandwidth ceiling.
- Before stage 9 (blocking it): MPI latency is about 2 ms per halo exchange and 1.3 ms per Allgather on the cpu partition (job 28236). Measure a ping-pong on one node and across two, record where ranks land (srun --label hostname), check OpenMPI's transport (ompi_info, UCX/btl choice), and fix or document before scaling.
