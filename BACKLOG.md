# BACKLOG

Ideas parked until a tier is complete. Do not work from this during a stage.

- Decide OpenMP flags for macOS clang + Homebrew libomp (stage 6).
- Spec vs docs: BUILD.md's precision.h sketch has no store_t and CUDA.md uses compute_t; the project spec's names (real, store_t, accum_t) win. Revisit compute_t if config F needs it.
- Install numpy/scipy (stage 3 check) once the owner approves.
- Stage 1 surprise: total sweeps are 2-4x the Gauss-Seidel prediction (effective rate near rho_J). Test whether folding the zero-flux boundary into the diagonal (no lagged ghost) restores the rho_J^2 rate. Would change the oracle, so only with the owner's decision.
- make test takes 48 s, about 40 s of it the 128^3 cube. Consider a fast default suite plus a `make test-slow` target, if the owner agrees (the 128^3 level is part of the stage 1 check).
- Fine-mesh reference runs: at fixed tol_k the true k error grows about 4x per halving of h; pick tol_k for 256^3 and above from the measured trend before stage 4.
- Pin floating-point contraction explicitly (e.g. -ffp-contract=off for C, and the matching nvcc choice) so CPU builds on clang and GCC round identically by rule, not by luck. Changes compile flags of the oracle build, so only with the owner's decision.
- Test the reduce-phase hypothesis (latency-bound ordered sums): compare against a version with 4 independent accumulators. Changes summation order, so it is a precision-study question, not a free speedup.
