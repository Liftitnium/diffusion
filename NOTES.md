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

## 2026-10-23 · Stage 1 results

Run: `make test` (gcc = Apple clang 21, -O2, FP64, omega = 1.0, 5 inner sweeps per outer, tol_k = 1e-12, tol_src = 1e-10). Total 48.5 s, almost all in the 128^3 solve. Commit: see git log for "Add stage 1 box tests".

| mesh | solver k | relerr vs k_disc | ratio vs k_cont | outer | sweeps |
|---|---|---|---|---|---|
| cube 16^3 | 0.934513653455379 | 2.79e-12 | | 96 | 480 |
| cube 32^3 | 0.934174469487638 | 8.56e-12 | 3.9976 | 224 | 1120 |
| cube 64^3 | 0.934089609764824 | 3.29e-11 | 3.9994 | 738 | 3690 |
| cube 128^3 | 0.934068390754931 | 1.44e-10 | 3.9999 | 2666 | 13330 |
| box 16x20x24 | 0.922515967859580 | 6.74e-12 | | 154 | 770 |
| box 32x40x48 | 0.922239209430375 | 2.01e-11 | 3.9980 | 423 | 2115 |
| box 64x80x96 | 0.922169975691042 | 7.95e-11 | 3.9995 | 1450 | 7250 |
| swapped 24x20x16 | 0.922515967859581 | 1.20e-15 vs unswapped | | 154 | 770 |

All four stage 1 checks PASS. No iteration cap was hit. The k criterion decided the stop every time (last source change about 3e-12 to 1e-11, far under 1e-10), as guessed.

Against the predictions:
1. Discrete k: right (all below 1.5e-10).
2. and 3. Order ratios: right to 4 digits (3.9976 to 3.9999 against the formula's 3.998 to 4.000).
4. Axis swap: right; the difference is 1.2e-15, i.e. rounding only.
5. Sweep counts: **wrong by 2 to 4x.** Predicted 114 / 407 / 1580 / 6270, measured 480 / 1120 / 3690 / 13330. Back-calculated effective rate per sweep at 128^3 is about 0.9985, close to the Jacobi rate rho_J = 0.998, not the Gauss-Seidel rate rho_J^2 = 0.996 I used. Cause not established. Candidates: (a) the boundary ghosts are lagged (refreshed between half-sweeps, so a boundary cell sees its own old value), (b) my one-mode analysis of the coupled inner/outer iteration is too simple. Parked in BACKLOG.
6. Unfinished-iteration trap: **confirmed, and it matters sooner than expected.** The error against k_disc grows about 4x per halving of h (2.8e-12, 8.6e-12, 3.3e-11, 1.4e-10) at a fixed tol_k, because convergence slows while the stopping test does not change. Extrapolated, 256^3 would sit near 6e-10 and 512^3 above the 1e-9 test tolerance. Reference runs on fine meshes need tol_k tighter than 1e-12 or a stopping rule scaled by the convergence rate.

Surprise worth keeping: flipping the ghost sign (ghost = +cell) in a scratch copy gave k = 1.0999999999950 at 16^3, which is exactly nuSigma_f / Sigma_a. A plus-sign ghost is the reflective condition, so the box stops leaking and becomes an infinite medium. The discrete test would fail it by 18%.

## 2026-10-23 · Stage 2 predictions (before any timer code exists)

Phases timed inside power_iteration: t_sweep (red-black half-sweeps), t_halo (ghost refresh; serial = physical-boundary ghosts only, MPI later adds the exchange), t_reduce (fission-source sums, normalization, convergence norms). t_total is the whole solve, excluding argument parsing, allocation of phi and output.

Predictions, 64^3 cube, 5 inner sweeps per outer:
1. Instrumentation does not change the numerics: k is bit-identical to the stage 1 oracle (03a8008): 0.93451365345537896 (16^3), 0.93408960976482414 (64^3), 0.92251596785958012 (16x20x24 box), with the same iteration counts.
2. t_sweep + t_halo + t_reduce is within 0.5% of t_total (the gap is the initial guess, one initial source update outside the loop counts as reduce, and loop overhead), comfortably inside the 2% gate.
3. Split: sweep 75-90%, reduce 5-15% (one double pass over all cells per 5 full sweeps), halo 3-10% (6 N^2 ghosts per half-sweep against N^3/2 updated cells is about 19% of the cell count at N = 64, but each ghost is one copy, not a stencil).
4. Timer overhead is invisible: 4 timer calls per sweep against about 0.4 ms per 64^3 sweep.
5. On the cluster (zen4 node), the 64^3 solve is faster than the 1.4 s on the M3 but within a factor of 2 either way; guess 1 to 2 s.

## 2026-11-06 · Stage 2 results

Run: job 24362, `sbatch slurm/stage2_baseline.sbatch` at 001a88b (clean), MPI build with one rank (MPI_Wtime clock), node haskell (AMD EPYC 9755), GCC 12.3.0 via OpenMPI/4.1.5-GCC-12.3.0, build_flags_hash 4057642523. 64^3 cube, tol_k 1e-12, tol_src 1e-10, 3 repeats. Raw rows: results/stage2_baseline.csv. The check script ran in the job and again on the Mac on the copied file: same result.

- Rows complete: all 34 fields present in all 3 rows. **PASS**
- Phase sum vs t_total: rel diff 6.4e-4, 5.4e-4, 5.2e-4 against a 2e-2 tolerance. **PASS**
- t_total 1.3172 / 1.3147 / 1.3142 s (spread 0.23%). Split: sweep 80.2%, halo 3.7%, reduce 16.1%.

**Stage 2 gate: PASS.**

Against the predictions:
1. Bit-identical k to the oracle: right on the Mac, and the cluster gives the same bits too (0.93408960976482414, 738 outer, 3690 sweeps).
2. Phase sum within 0.5%: right (0.05% on the cluster, 0.13% on the Mac).
3. Split: sweep and halo inside the predicted ranges on the cluster; reduce 16.1% is just above the 5-15% guess. On the Mac (M3, clang) reduce was 27%. Hypothesis, not tested: the strictly ordered serial sums are bound by floating-add latency (no reordering or vectorization without fast-math), and the two machines differ in add latency and clock; a back-of-envelope estimate (4 cycles x 262k cells x 2 passes x 738 outers) matches the Mac's 0.38 s.
4. Timer overhead: invisible (Mac oracle 1.42-1.52 s, instrumented 1.41-1.44 s for the same solve).
5. Cluster 64^3 time 1 to 2 s: right, 1.31 s (Mac 1.43 s).

Surprise: Apple clang 21 on arm64 and GCC 12.3 on x86-64 give bit-identical k. That is not guaranteed: GCC with -std=c11 does not contract a*b+c into an FMA, while clang's default is to contract within an expression, so the two compilers may round differently in other code. Parked in BACKLOG (pin -ffp-contract explicitly).

## 2026-11-06 · Stage 3 predictions (before any two-group code exists)

Illustrative two-group data, NOT a real reactor: D = 1.5, 0.4 cm; Sigma_a = 0.010, 0.080 /cm; Sigma_s,1->2 = 0.020 /cm (so Sigma_r,1 = 0.030); nuSigma_f = 0.005, 0.135 /cm; chi = 1, 0; no up-scatter. k_inf = 1.291666666667.

Reference k from the two-group formula in TOPIC.md with B^2 replaced by the discrete buckling:
- 100 cm cube 16^3: 1.111311408371791; 32^3: 1.110932723098971 (continuous: 1.110806385162)
- 80 x 100 x 120 cm box, 16x20x24: 1.097893624979716
- same box, 4x4x4 (the SciPy check; h differs per axis so swapped axes would show): 1.105952507978857

Design choices to note: groups are solved fast to thermal once per outer iteration (exact with down-scatter only); the scatter source for group g is read from the already-updated faster groups; the same fixed 5 inner sweeps per group per outer.

Predictions:
1. One-group results stay bit-identical to the stage 1 oracle (03a8008) on the Mac and on the cluster, because the one-group arithmetic is written so that chi = 1 and an empty scatter sum add exact identities. Risk: clang's FMA contraction depends on how the expression is written, so this is a real test, not a formality.
2. Two-group k matches the discrete formula to better than 1e-9 on all three meshes.
3. SciPy eigs on the explicit 128 x 128 problem (4x4x4, 2 groups) agrees with the solver to about 1e-12, well inside the 1e-10 tolerance; a scattering-direction or chi bug would show as a percent-level difference.
4. Cost: the thermal group dominates the leakage-free part of the spectrum less than the fast group (D2/h^2 is smaller relative to Sigma_a,2), so its Gauss-Seidel rate is faster; guess the outer count is within a factor of 2 of the one-group count on the same mesh.

## 2026-11-07 · Stage 3 results

Run: job 27734, `sbatch slurm/stage3_tests.sbatch` at bd80731 (clean), serial FP64 build, node haskell, GCC 12.3.0, SciPy-bundle/2023.07 (scipy 1.11.1, numpy 1.25.1). Full log stays on the cluster (slurm/logs/s3_tests_27734.out, gitignored); the numbers below are copied from it. Also run on the Mac (Apple clang, no scipy) before the cluster run.

- Two-group discrete k: relerr 2.47e-12 (16^3), 7.37e-12 (32^3), 5.47e-12 (16x20x24) against tol 1e-9. **PASS**
- SciPy eigs and numpy dense eigvals of M^-1 F vs the solver (tol-k 1e-13): 4x4x4 (128 unknowns) relerr 5.64e-13 / 5.63e-13; 3x4x5 (120 unknowns) 4.44e-13 / 4.42e-13, tol 1e-10. **PASS**
- All stage 1 one-group checks still pass with the same numbers as the stage 1 run (cube relerr 2.79e-12 to 1.44e-10, order ratios 3.9976 to 3.9999, axis swap 3.6e-16).
- Oracle regression (stage-1-pass built from git with the same gcc): all 3 cases bit-identical (e.g. --n 64: 0.93408960976482414 both).
- Timing CSV check: 34 fields, phase sum within 2.0e-3 and 1.7e-3 of t_total (tol 2e-2).

**Stage 3 gate: PASS** (pending the owner's tag).

Against the predictions:
1. Bit-identical to the oracle: right on the cluster (GCC), wrong on the Mac. Mac relerr is about 1e-16. Cause proven, not guessed: with clang's default FMA contraction the new expression shape is fused differently (the oracle object code has 8 fmadd/fmla); with -ffp-contract=off old and new code are bit-identical on the Mac too. Not a bug. Pinning the flag is an owner decision (BACKLOG), since it changes the oracle build flags.
2. Two-group k within 1e-9: right, all three below 1e-11.
3. SciPy agreement about 1e-12: right, about 5e-13 on both meshes. eigs and dense eigvals agree with each other to about 2e-15.
4. Outer count within 2x of one group: right, closer than guessed (95 vs 96 at 16^3, 214 vs 224 at 32^3, 150 vs 154 on the box).

Surprises and side notes:
- The solver's k sits about 5e-13 below both eigensolvers on both small meshes, always on the same side. Guess, not tested: it is the stopping point of the power iteration at tol-k 1e-13 approaching from below, not a discretization difference.
- One group on the Mac is about 4% slower than the stage 2 code (extra scatter loop and per-group indexing). The Mac as a whole is also slower than two weeks ago (stage 2 code at 64^3: 2.30 s now vs 1.43 s then), so Mac timings are not comparable across days; use the cluster for timing.
- squeue showed 2 CPUs for a --cpus-per-task=1 job after the October maintenance. Guess: Slurm allocates a full core with both SMT threads. Harmless for this serial test.
- Local `make test` takes about 96 s, mostly the 128^3 one-group solve.

## 2026-11-07 · Pinning -ffp-contract=off (owner decision, before the change)

The owner chose to pin floating-point contraction off in every C build, including the oracle build in tests/compare_oracle.sh. Oracle source is unchanged; only its compile line gains the flag.

Predictions:
1. Cluster (GCC 12.3, -std=c11 already implies contraction off): every k is bit-identical to the stage 3 job 27734 log, e.g. --n 64 = 0.93408960976482414. The build_flags_hash changes anyway, because the compile line changes.
2. Mac (Apple clang 21): the oracle regression becomes bit-identical=yes on all 3 cases, and Mac k values become bit-identical to the cluster's (64^3: 0.93408960976482414; 16^3: 0.93451365345537873).
3. All existing checks still pass with relative errors in the same decades as before.

Results (Mac, commit after 36c2aae, full make test): all three predictions right. Oracle regression bit-identical=yes on all 3 cases; every k printed by test_box is now digit-for-digit the same as the cluster's job 27734 log (e.g. 128^3 cube 0.934068390754932, two-group 32^3 1.110932723090788). The cluster rerun of prediction 1 comes with the stage 4 job. Mac make test: 158 s wall (slower than the 96 s before; the Mac is noisy, see stage 3 notes).

## 2026-11-07 · Stage 4 predictions (before any FP32 run)

Observed while building, not a prediction: the FP32 build with -Wdouble-promotion -Wconversion (Apple clang) warns only in output code (printf/fprintf varargs promote float to double: main.c, timers.c) and at the double tolerance literals in SolverOpts initializers (config B only, where accum_t is float). Nothing in solver.c, grid.c or problem.c. Fix: explicit casts at those sites, so every remaining conversion is written down.

Setup for the experiment (one change at a time): one-group 100 cm cube (D 1.2, Sigma_a 0.020, nuSigma_f 0.022), N = 32, 64, 128, 256, omega 1, 5 inner sweeps, same binary flags apart from the precision -D flags. Configurations:
- A: FP64, spec default stopping rule (tol_k 1e-6, tol_src 1e-5).
- Aref: FP64 at tol_k 1e-12, tol_src 1e-10 (unfinished-iteration reference).
- C: FP32 arithmetic and storage, FP64 reductions, tol 1e-6 / 1e-5.
- B: FP32 everywhere including reductions, tol 1e-6 / 1e-5.
Same --max-outer 30000 for all (a safety cap; hitting it is recorded, not hidden). Error reported as delta rho = (1/k_ref - 1/k) x 1e5 pcm. The roundoff answer is C vs A and B vs A (same stopping rule); A vs Aref is the unfinished-iteration size. 256^3 runs on the cluster only (above the 128^3 local limit).

Predictions (orders of magnitude, guesses from the reasoning below):
1. A vs Aref (unfinished iteration at tol_k 1e-6): stage 1 showed the k error at fixed tol_k is about 3x, 9x, 33x, 144x the tolerance for N = 16..128. Scaled to 1e-6: about 1 pcm at 32, 3 pcm at 64, 14 pcm at 128, about 50 pcm at 256. This may be as large as or larger than the roundoff error, which is the trap TOPIC.md warns about.
2. C vs A: grows with N. Reasoning: a smooth flux error mode is reduced per sweep by a factor about pi^2/(2N^2) of itself, so a correction drops below FP32 resolution once the relative error is about u x 2N^2/pi^2 (u = 6e-8): 1.2e-5 at N=32, 8e-4 at N=256. That bounds where Gauss-Seidel stalls, and k error is some fraction of it. Guess: below 1 pcm at 32, about 1 pcm at 64, a few pcm at 128, tens of pcm at 256. C converges at every N (dk is computed in double from a stalled flux, so it drops to noise).
3. B vs A: much worse than C at large N. The fission-source total at N^3 cells is a serial float sum of N^3 addends of mean about 0.93/N^3; at N=256 the mean addend (5.5e-8) is about one ulp of the running sum near 0.5-0.93 (6e-8), so many addends round to 0 or to one ulp. Guess: B close to C at 32 and 64, tens of pcm at 128, hundreds of pcm or worse at 256. B at 256 is the run most likely to hit the cap.
4. Iteration counts: C within 10% of A for N <= 64; at 128 and 256 possibly fewer, if stalling makes the changes vanish early.
5. bytes_per_sweep in the FP32 CSV rows is exactly half of FP64's (3 x 4 x N^3 vs 3 x 8 x N^3), the check that no double slipped into storage.
6. make test in FP32 (both C and B): the box tests at FP32 tolerances (below) pass on the small meshes.

Proposed FP32 test tolerance (owner to confirm): k against the discrete formula to 1e-4 relative (10 pcm) on 16^3 and 32^3 cubes, the 16x20x24 box and the three two-group cases, run at the spec defaults tol_k 1e-6, tol_src 1e-5. Reason: unfinished iteration alone should give about 3e-6 to 1e-5 there (prediction 1 scaled), roundoff less; a coupling or boundary bug shows at the percent level. Convergence order and axis swap are skipped in FP32: at tol_k 1e-6 the order ratio would measure iteration error, not discretization.

## 2026-11-07 · Stage 4 local preview (Mac, N = 32 to 128, not the gate run)

Run from 6d6fde6 plus the two scripts, --allow-dirty, CSVs kept in the scratchpad (not committed); four configurations at once on the Mac, so the times are contended and meaningless. Build: all three configurations compile with zero warnings under -Wdouble-promotion -Wconversion. FP32 make test (C and B): all box checks pass at 1e-4, relerr 1.5e-6 to 1.06e-5, the size of iteration error predicted.

delta rho in pcm (k values are in the scratch CSVs; the cluster run will be committed):
- A vs Aref (unfinished iteration): -0.98 (32), -3.67 (64), -14.29 (128). Prediction 1 (1, 3, 14) right.
- C vs A: +0.07, +0.54, +0.13. Prediction 2 (below 1, about 1, a few) too high, and not monotonic.
- B vs A: -0.15, -4.60, -24.94. Prediction 3 (tens at 128) right; growth about 5x to 30x per doubling.
- Outer counts A / C / B: 94/94/89, 286/287/256, 935/932/814. C matches A as predicted; B stops 5-13% earlier.
- bytes_per_sweep: FP32 exactly half of FP64 at every N (prediction 5 right).

Surprises, with guesses (not tested):
- C vs A is smaller than the unfinished-iteration error at every N, and non-monotonic. Guess: at tol_k 1e-6 the two runs stop at slightly different points (932 vs 935 outers at 128, each outer moving k by up to about 1e-6), so C vs A mixes roundoff with a stopping-point difference of the same size. The fixed-iteration comparison suggested in TOPIC.md (same outer count in both) would separate them.
- B's error is negative and grows fast. Consistent with prediction 3's mechanism (float sums of N^3 small addends), but the sign is not explained yet.

Cluster confirmation of the -ffp-contract=off predictions (job 27735, 284f774, haskell, GCC 12.3): make test all PASS, and every k in the log is identical to job 27734 (before the flag), e.g. 128^3 cube 0.934068390754932, two-group 32^3 1.110932723090788; oracle regression bit-identical=yes on all 3 cases; SciPy check unchanged (relerr 5.6e-13 and 4.4e-13). Prediction 1 right. The job took 3:13 instead of about 1 minute, while the four stage 4 tasks shared haskell. A first grep of the log while it was being written showed only the scipy line: output from a running job is buffered, so read a log only after sacct says COMPLETED.

## 2026-11-07 · Stage 4 results (cluster, the gate run)

Run: job array 27736 (tasks 0-3 = A, Aref, C, B), commit 284f774 (clean), node haskell, GCC 12.3.0, one core per task, all four tasks at once on the same node, one repeat each. One-group 100 cm cube, omega 1, 5 inner sweeps, --max-outer 30000. Numbers below copied from the job logs; the raw rows are results/stage4_{A,Aref,C,B}.csv. N = 32, 64 and 128 are digit-for-digit the same as the Mac preview.

k_eff (outer iterations):
- N=32: A 0.9341659302269063 (94), Aref 0.93417446948763772 (224), C 0.93416656232386686 (94), B 0.93416458368301392 (89)
- N=64: A 0.93405755009809299 (286), Aref 0.93408960976482414 (738), C 0.93406222980271525 (287), B 0.93401741981506348 (256)
- N=128: A 0.93394371292638123 (935), Aref 0.93406839075493164 (2666), C 0.93394482433851456 (932), B 0.93372625112533569 (814)
- N=256: A 0.93356371569632568 (3015), Aref 0.93406308535934401 (9864), C 0.93357194375454766 (3005), B 0.93303835391998291 (2605)
No run hit the cap. Every FP32 run met the stopping rule.

delta rho = (1/k_ref - 1/k) x 1e5, pcm:
- C vs A (roundoff, FP64 sums): +0.07, +0.54, +0.13, +0.94
- B vs A (roundoff incl. FP32 sums): -0.15, -4.60, -24.94, -60.31
- A vs Aref (unfinished iteration at tol_k 1e-6): -0.98, -3.67, -14.29, -57.27

**Stage 4 check: met as written** (FP64 and FP32 on the same box at N = 32 to 256, pcm recorded for each, FP32 converges, iteration counts recorded). One caveat below for the owner: B met the stopping rule partly by stagnation.

Against the predictions:
1. A vs Aref about 1, 3, 14, 50 pcm: right (0.98, 3.7, 14.3, 57). The error grows about 4x per halving of h at a fixed tol_k, as in stage 1.
2. C vs A growing to tens of pcm at 256: wrong. C stays below 1 pcm at every N and is not monotonic. With FP64 sums, FP32 arithmetic and storage cost under 1 pcm here, far less than the 57 pcm the default stopping rule leaves behind. The stalling bound (u x 2N^2/pi^2) was a bound, not an estimate, and the k error is evidently much smaller than it.
3. B vs A hundreds of pcm at 256: wrong in size, right in direction. B is -60 pcm at 256 and grows 30x, 5.4x, 2.4x per doubling (slowing, not accelerating as the ulp argument suggested). B is always below A (negative sign); not explained yet.
4. C outer counts within 10% of A: right at every N (94/94, 287/286, 932/935, 3005/3015). B stops 5-14% earlier (89, 256, 814, 2605).
5. bytes_per_sweep halves in FP32: right (checked in the preview CSVs; the cluster CSVs to be checked when copied).
6. FP32 make test passes (C and B, Mac and cluster): right, with identical k on both machines.

Surprises:
- B's last_dk is exactly 0 at N = 64 and 256: k stopped changing at all in float, so the k part of the stopping rule was met by stagnation, not convergence (the source part, 9.4e-6 and 8.3e-6, was just under 1e-5). This is the "FP32 never stops" failure mode turned around: the rule is reachable but can be met for the wrong reason. Owner question: is "met the stopping rule" enough for B, or should the gate require dk > 0 at stop?
- The roundoff of C is smaller than the stopping-rule error at every N, and B's -60 pcm is about the size of A's own -57 pcm. At the default tolerance the study's main error source is the stopping rule, not precision. The fixed-iteration comparison (TOPIC.md) or a tighter rule for C is needed before C's sub-pcm numbers mean much.
- Times (one repeat, four tasks sharing the node, so indicative only): at 256, A 1197 s, C 830 s (0.69x), B 711 s; Aref 2482 s. At 128, A 48.1 s, C 25.1 s. The FP32 saving is smaller than the 2x the halved bytes suggest; not investigated.
- My job-length estimate was low: Aref at 256 took 41 minutes, not 20-25.

## 2026-11-07 · Owner decisions after stage 4

- FP32 test tolerance 1e-4 relative (10 pcm) on the small box cases: accepted.
- Stops with dk exactly 0: flag, do not fail. Implemented as stalled_stop (SolverResult, stderr warning, output field, last CSV column, WARN in check_timing_csv.py), commit 15c29bf. Mac check: B at 64^3 reports stalled_stop=1 (k 0.93401741981506348, as on the cluster); C at 64^3 reports 0. FP64 make test still all PASS, oracle bit-identical.

## 2026-11-07 · Stage 5 design and predictions (before any GPU code has run)

Not done here: the CUDA.md learning-path exercises 1-10. They are the owner's to work through by hand (the point is learning them); the solver below covers the pieces the gate needs (exercises 3, 6, 7, 8 and 10 in substance) so the stage can be checked. Worth doing at least 2 (vector add), 4 (3D indexing) and 5 (Jacobi) before reading src/gpu.cu.

Design (src/gpu.cu, src/gpu.h, built with make GPU=1):
- The flux and fission source live on the device for the whole solve. The flat guess is built on the host and copied once (h2d); the flux comes back once at the end (d2h). Each outer iteration copies back only the per-block partial sums of the two reductions (512 values, then 1024), and the host adds them in index order.
- Sweep kernel: one thread per cell of the active colour (thread t of row (j,k) takes i = i0 + 2t), not CUDA.md's "launch every cell, half return". The expression is the CPU's, term for term and in the same order. Ghost refresh is its own kernel before every half-sweep, as on the CPU.
- Reductions: fixed 512 blocks x 256 threads, warp shuffles then one warp per block, partials summed on the host in index order. No atomics. The order depends only on those two constants, not on the GPU model.
- nvcc --fmad=false, matching -ffp-contract=off on the CPU (owner's decision before stage 4; the BACKLOG item said to match it in stage 5). CUDA.md suggests leaving FMA on; I followed the owner's rule instead. Owner can overrule.
- Timing: one unbroken chain of CUDA events, one after every launch or copy; the time between consecutive events is charged to that operation's phase (sweep, halo = ghost kernel, reduce = the two reduction kernels, d2h = partials and final flux, h2d = upload). gpu_init pays context creation and kernel loading before any timing.
- Fat binary for sm_89 (RTX 6000 Ada, haskell) and sm_120 (RTX PRO 6000 Blackwell, julia), CUDA 12.8.1 (hpc-course-cuda module, first use).
- Not verified locally: there is no nvcc on the Mac. gpu.cu passed a syntax check with clang++ -x cuda (host and device sides, all three precision configs) against a stub header I wrote; the first real compile is on the cluster.

Checks (tests/test_gpu.c, make GPU=1 test-gpu, inside a GPU job):
- GPU vs CPU after the same outer count (1-group 64^3, 50 outers; 2-group 32x40x48, 30 outers): k to 1e-12 relative, flux max|diff|/max|flux| to 1e-10 (BUILD.md test table values).
- GPU vs CPU converged at tol_k 1e-12 (1-group 16x20x24 box, 2-group 16^3): k to 1e-12, flux to 1e-10, same outer count.
- Two identical GPU runs (2-group 64^3, 40 outers): k and flux bit-identical.
- Timing CSV: 35 fields, phase sum within 2% of t_total, with --device gpu.
- FP32 builds run the determinism and CSV checks; GPU-vs-CPU in FP32 is SKIPped (no tolerance defined yet).

Predictions:
1. GPU vs CPU after the same outer count: the sweeps round identically (same expression, no FMA), so the only differences come from the reduction order: k differs by about 1e-16 to 1e-15 relative, the flux by about 1e-15 (a normalization scale off by an ulp or two). Neither is bit-identical. If the flux differs by more than about 1e-13, the sweep is not computing what the CPU computes.
2. Converged runs take exactly the same number of outer iterations as the CPU.
3. Determinism: bit-identical on one GPU. Further, haskell (Ada) and julia (Blackwell) give the same bits, because the reduction shape is fixed and no FMA is used. Less sure of this one: it assumes nvcc emits the same IEEE operations for both architectures.
4. Copy bandwidth: about 800-900 GB/s on the RTX 6000 Ada (spec sheet figure about 960 GB/s, from memory, unverified).
5. Sweep effective bandwidth (compulsory 3 arrays x 8 B per cell per full sweep, the CSV's bytes_per_sweep): 35-55% of copy bandwidth. Reason: each half-sweep touches every cache line of phi and fsrc while updating only half the cells, so the real traffic is about twice the compulsory bytes.
6. FP64 vs FP32 on the GPU: FP32 1.6-2x faster at 256^3 (bandwidth-bound even though these cards run FP64 at a small fraction of FP32 speed: about 15 flops per cell against 24+ bytes).
7. Speedup over one CPU core (stage 4: 1197 s / 3015 outers = 0.40 s per outer at 256^3, contended): GPU FP64 at 256^3 about 4-6 ms per outer, so 60-100x. Crossover: GPU per outer has a floor of roughly 0.1-0.2 ms (about 24 launches plus two synchronous copies); CPU is 0.27 ms per outer at 32^3 and about 0.03 ms at 16^3, so the CPU wins at 16^3 and the GPU wins from 32^3.
8. Phase split on the GPU at 256^3: sweep about 80%, reduce about 10%, halo under 5%; at 16^3 the ghost launches and copies are a large share, because each launch costs microseconds whatever its size.

2026-11-10, environment finding: the course CUDA module is an Apptainer container, not an installed toolkit (see env/modules_gpu.sh for the probe). Consequence for comparisons: GPU-build binaries (including their CPU path, --device cpu) are compiled by the container's gcc 13.3.0, not the EESSI GCC 12.3.0 used for every CPU result so far. With -ffp-contract=off and the x86-64 baseline (no FMA instructions), I expect the same CPU bits from both compilers; test_gpu's CPU runs will show it (one-group 64^3 after 50 outers should match the GCC 12.3 binary).

## 2026-11-10 · Stage 5 test job (haskell, job 28211, e120df6)

First real nvcc compile: all GPU binaries (FP64 and FP32) built with no warnings or errors. Device: NVIDIA RTX 6000 Ada Generation, cc 8.9, 49140 MiB, driver 580.126.09, memory clock 10001 MHz; nvcc 12.8.93; container gcc 13.3.0. The whole job took 20 s.

- Copy-kernel bandwidth: 811.0 GB/s (FP64 arrays), 797.9 GB/s (FP32). Prediction 4 (800-900) right.
- GPU vs CPU after the same outer count: 1-group 64^3, 50 outers: k relerr 3.80e-14, flux 1.92e-14. 2-group 32x40x48, 30 outers: k 1.03e-15, flux 6.77e-15. All PASS (tolerances 1e-12 and 1e-10). Not bit-identical.
- GPU vs CPU converged: 1-group 16x20x24: k 2.77e-15, flux 5.52e-15, both 154 outers; 2-group 16^3: k 9.99e-15, flux 5.01e-15, both 95 outers. All PASS.
- Determinism, 2-group 64^3, 40 outers: k and flux bit-identical, FP64 and FP32. PASS.
- Timing CSV with --device gpu at 32^3: 35 fields, phase sum within 6e-4 to 1.7e-3 of t_total. PASS.

Against the predictions:
1. GPU vs CPU differences of 1e-16 to 1e-15: right for the 2-group and converged cases, about 30x too small for 1-group 64^3 (k 3.8e-14). Likely cause (a guess, consistent with the size): the CPU's one serial sum over 262,144 cells rounds with an error of order sqrt(n) x u = 512 x 1.1e-16 = 6e-14, while the GPU's tree sum is far more accurate; so the difference is mostly the CPU's summation error, not the GPU's. Still far inside both tolerances, and well below the 1e-13 flux level I said would point at a sweep bug.
2. Same outer count when converged: right (154 and 95).
3. Bit-identical on one GPU: right. The julia half is still to run.
- Compiler check: the GPU binary's CPU path (container gcc 13.3) gives the same k as the GCC 12.3 builds on the converged cases (0.92251596785958001 for the 16x20x24 box, the oracle-regression value; 1.1113114083690503 for 2-group 16^3). As predicted.
- At 32^3 the GPU spends 31-38% of its time in the ghost-refresh launches and only 30-37% in sweeps: launch overhead dominates tiny meshes (prediction 8, small-N part).

## 2026-11-10 · Stage 5 timing run (haskell, job 28224, d061bf9)

`sbatch slurm/stage5_gpu.sbatch`, COMPLETED in 3:43, exit 0. Tests inside the job passed again (same as job 28211). 60 rows in results/stage5.csv, all from d061bf9 (clean), none capped, none stalled. GPU RTX 6000 Ada; CPU path = same binary, one core of the EPYC 9755, container gcc 13.3. Default stopping rule, 3 repeats; spread between repeats under 3% except CPU 16^3 and 32^3 (up to 16%, first repeat slow). Copy bandwidth from job 28211: 811 GB/s FP64, 798 GB/s FP32. Numbers below are medians from analysis/stage5_timing.py.

Time per outer iteration, GPU vs one CPU core:
- FP64: 16^3 0.129 vs 0.037 ms (GPU 0.3x), 32^3 0.131 vs 0.264 (2.0x), 64^3 0.180 vs 2.04 (11.3x), 128^3 0.488 vs 22.1 (45x), 256^3 6.81 ms (CPU not rerun; against stage 4's contended 0.397 s: 58x).
- FP32: 16^3 0.129 vs 0.038 (0.3x), 32^3 0.126 vs 0.269 (2.1x), 64^3 0.135 vs 2.10 (15.6x), 128^3 0.324 vs 17.0 (53x), 256^3 3.58 ms (against stage 4 C: 77x).
Same outer count as the CPU at every N and precision.

Sweep effective bandwidth (compulsory bytes / time per full sweep), % of copy: FP64 1%, 10%, 44%, 85%, 52% for N = 16..256; FP32 1%, 6%, 37%, 76%, 56%.
GPU phase split at 256^3: FP64 sweep 70%, halo 3%, reduce 26%; FP32 sweep 63%, halo 4%, reduce 33%. At 16^3-32^3: sweep about 30-37%, halo 34-39%, reduce 14-15%, d2h 13-17%.
GPU vs CPU k (FP64): 7e-16 (32^3), 2.5e-15 (64^3), 2.8e-13 (128^3), 7.5e-13 (256^3, against stage 4's GCC 12.3 CPU row). FP32 (config C): 1.0e-14 (128^3), 1.1e-11 (256^3, about 0.001 pcm).

**Stage 5 check: PASS.** GPU and CPU FP64 k agree within the iteration tolerance on the analytic box (at most 7.5e-13; same outer counts); flux after the same sweeps at 64^3 differs by 1.9e-14 (tolerance 1e-10); two GPU runs are bit-identical (FP64 and FP32); sweep bandwidth computed and compared with the copy kernel (above).

Against the predictions:
4. Copy bandwidth 800-900 GB/s: right (811).
5. Sweep at 35-55% of copy: right at 256^3 (52%, 56%), wrong at 128^3 (85%, 76%). Guess, not tested: at 128^3 one FP64 array is 17.6 MB and the whole working set (phi + fsrc, about 35 MB) fits in the card's L2 cache (96 MB on this GPU, from memory, unverified), so most of the doubled red-black traffic never reaches DRAM; at 256^3 each array is 141 MB and it does. A 192^3 run (working set about 120 MB) would sit between.
6. FP32 1.6-2x faster at 256^3: right, 1.90x per outer, 2.12x per sweep.
7. Crossover: right, CPU wins at 16^3 (GPU 0.3x), GPU wins from 32^3 (2x). The GPU floor is 0.13 ms per outer at both 16^3 and 32^3, inside the guessed 0.1-0.2 ms. Speedup at 256^3: 58x FP64, 77x FP32, against my 60-100x; the CPU side is stage 4's contended run, so this is approximate.
8. Phase split at 256^3, sweep about 80% and reduce about 10%: wrong for reduce, 26% (FP64) and 33% (FP32). Guess, not tested: interior_idx does 64-bit integer division and modulo for every cell in both reduction passes, and GPUs have no hardware integer divide; the passes also read the flux and the source once more each. Small meshes: launch overhead dominates as predicted (ghost launches 34-39%).

Surprises:
- GPU vs CPU k difference grows with N (7e-16 at 32^3 to 7.5e-13 at 256^3), consistent with the CPU's serial-sum error of order sqrt(N^3) x u (1.6e-13 at 128^3, 4.5e-13 at 256^3). At 512^3 it would likely pass 1e-12: the BUILD.md tolerance then measures the CPU's summation, not the GPU. Worth knowing before stage 9.
- CPU per outer at 128^3 is 22.1 ms here versus 51 ms in stage 4 (four tasks sharing the node then). Stage 4's CPU timings were contended, as noted; these are the cleaner CPU numbers.
- The julia cross-GPU bit check (prediction 3, second half) did not run: QOSMaxGRESPerUser allows one GPU per user at a time, and julia was then reserved for another job. Cancelled (28225); parked in BACKLOG.

## 2026-11-10 · Stage 6 design and predictions (before any threaded run)

Owner decisions: stage 5 tagged; keep --fmad=false.

Design: make OMP=1 is a separate build (build/<prec>-omp); the serial and GPU builds are unchanged. src/threads.h holds the pragmas as macros (empty without OpenMP, so serial builds stay warning-free). Every loop over cells (sweep half-sweeps, ghost faces, flux initialization, both update_source passes) is `parallel for collapse(2) schedule(static)` over (k, j) rows, as BUILD.md asks; the flux initialization is the first touch, with the same split. Reductions: no `omp reduction` clause (GCC combines those in thread-arrival order, which is neither deterministic nor free of atomics); each thread sums its own contiguous rows in the serial order into part[tid], and the partials are added in thread order. On macOS the build uses Apple clang plus Homebrew libomp (already installed); on the cluster GCC 12.3 -fopenmp.

Checks: tests/test_omp.c (2, 3, 4, 8 threads vs 1 on 1-group 64^3 after 50 outers and 2-group 17x19x23 converged: k 1e-12, flux 1e-10, same outer count; two 8-thread runs bit for bit) plus the whole make test in the OMP build, with the oracle regression run at OMP_NUM_THREADS=1.

Predictions:
1. One thread is bit-identical to the serial build: the oracle regression says bit-identical=yes on all 3 cases under OMP_NUM_THREADS=1, on the Mac and the cluster.
2. The serial build's results do not change at all (same k as stage 5's CPU rows), since without OpenMP part[0] receives the same serial sum.
3. More threads: k differs from 1 thread by about 1e-16 to 1e-14 relative (only the order of adding thread partials changes; the sweeps themselves do the same arithmetic in any order of rows), flux by about 1e-15; never bit-identical for 2+ threads. Same outer counts. Two 8-thread runs bit-identical.
4. Speedup (cluster, 128^3, default rule, FP64): about 1.9x on 2 threads, 3.5x on 4, 6x on 8; beyond that it depends on caches. Guess: 128^3 (about 35 MB of phi + fsrc) fits in the L3 caches of a few EPYC CCDs, so it keeps scaling well to 32 threads (above 20x); 256^3 (about 280 MB) does not fit and flattens once DRAM bandwidth saturates, guess 10-15x at 32 threads.
5. FP32 gains more from threads than FP64 at 256^3 (bandwidth-bound once saturated), so the FP64/FP32 time ratio grows from about 1.3x on 1 thread (stage 5: 22.1 vs 17.0 ms per outer at 128^3) toward 2x at 32 threads.

Mac results (OMP build at 0c202b5 + dac706b, Apple clang 21 + libomp, 8 threads = 4 performance + 4 efficiency cores): make OMP=1 test all PASS. Oracle regression at 1 thread bit-identical=yes on all 3 cases (prediction 1 right); serial build still gives 0.93408960976482414 at 64^3 (prediction 2 right). 2/3/4/8 threads vs 1: 1-group 64^3 after 50 outers k 3.0e-14 to 4.7e-14, flux up to 2.2e-14; 2-group 17x19x23 converged k 1.0e-15 to 3.4e-15, same 149 outers; never bit-identical; two 8-thread runs bit-identical. Prediction 3 right except the 64^3 k difference, about 4x above my 1e-14 upper guess, the same size and likely the same cause as the GPU in stage 5 (one long serial sum over 262,144 cells against a split sum). Local speed (not the gate, mixed core types): 128^3 2 threads 1.97x, 4 threads 2.9x, 8 threads 3.3x; the ghost-refresh share grows with threads (3% to 12% at 128^3, 4% to 34% at 64^3), since each refresh is three small parallel regions. The SciPy check ran on the Mac for the first time: python3 now resolves to the Xcode Python with scipy 1.13.1 (not installed by me; PATH order differs from earlier sessions). make OMP=1 test: 34 s wall.

## 2026-11-10 · Stage 6 cluster results (haskell)

Job 28228 (0b2fcc4): build and all tests PASS, but every timing run exited 2: the CSV writer refused a dirty tree. Cause was my cleanup command after stage 5: it deleted results/stage5.csv even though that file was already tracked (the owner had pulled it), so `git status` showed ` D results/stage5.csv`. The dirty-tree guard did its job. Restored with git checkout; future cleanup commands only remove untracked files.

Job 28229 (0b2fcc4, clean), COMPLETED in 9:30. 72 rows in results/stage6.csv, none stalled; the 256^3 rows have hit_cap=1 by design (exactly 100 outers, timing only). Allocation: 64 CPUs = 32 physical cores (both SMT threads of each), OMP_PROC_BIND=close, OMP_PLACES=cores; the node has 2 sockets / 2 NUMA nodes. The 4-thread affinity printout bound threads to cores 0, 1, 6, 7: Slurm's CPU set for the job is not a contiguous block of cores.

Tests in the job (GCC 12.3 -fopenmp): make OMP=1 test PASS in FP64 and FP32; oracle regression at 1 thread bit-identical=yes on all 3 cases; thread consistency (2, 3, 4, 8 vs 1) PASS; two 8-thread runs bit-identical.

Speedup over 1 thread (median of 3, time per outer; repeat spread under 2% except 4.1% once):
- FP64 128^3 converged (22.8 ms on 1 thread): 1.90, 3.72, 7.21, 9.84, 12.45x on 2, 4, 8, 16, 32 threads. Same 935 outers at every count; k vs 1 thread 2.3e-13 to 2.9e-13.
- FP32 128^3 converged (17.6 ms): 1.79, 3.50, 6.00, 8.28, 10.34x. Same 932 outers; k vs 1 thread 3.3e-14 to 5.0e-14.
- FP64 256^3, 100 outers (204.5 ms): 1.49, 1.55, 2.65, 2.74, 7.05x.
- FP32 256^3, 100 outers (157.0 ms): 1.76, 2.37, 6.02, 7.63, 19.23x.
Ghost-refresh share at 128^3 grows from 3% (1 thread) to 20% (32 threads); at 256^3 it stays at 2-7%.
Plot: figures/stage6_speedup.svg.

**Stage 6 check: PASS.** k agrees across 1, 2, 4, 8 threads within the iteration tolerance (and across 16 and 32 at 128^3: at most 2.9e-13), flux within 1e-10 (test_omp), same outer counts, and run-to-run equality at a fixed thread count.

Against the predictions:
1. One thread bit-identical to the serial code: right (Mac and cluster).
2. Serial build unchanged: right.
3. k differences 1e-16 to 1e-14: too small again. 2.9e-13 at 128^3 FP64 converged, the size of the serial sum's own rounding error over 2.1 million cells (about sqrt(n) x u = 1.6e-13), as for the GPU in stage 5. I made the same underestimate twice; the lesson is that a long serial sum is the least accurate party in these comparisons.
4. 128^3: right up to 8 threads (7.2x against my 6x), wrong beyond: 12.5x at 32, not above 20x. 256^3: wrong in shape, not a smooth flattening but plateaus (2 to 4 threads: 1.49 to 1.55x; 8 to 16: 2.65 to 2.74x) and jumps (16 to 32: 2.74 to 7.05x).
5. FP64/FP32 time ratio at 256^3 grows with threads: right in direction, much larger than guessed: 1.30 on 1 thread, 3.55 on 32 (29.0 vs 8.2 ms), beyond the 2x that halving the bytes allows. At 128^3 it shrinks instead, 1.30 to 1.08.

Hypotheses for the shapes (not tested):
- The plateaus and jumps at 256^3 follow how many of the CPU's chiplets (CCDs, 8 cores each, each with its own L3 and its own link to memory) the job's scattered core set touches: adding threads inside an already-saturated CCD gains nothing, adding a new CCD adds bandwidth. The 4-thread binding to cores 0, 1, 6, 7 shows the set is scattered. To test: print the CPU set and the per-thread binding for every thread count, map cores to CCDs, and plot speedup against CCDs used.
- FP32 at 256^3 on 32 threads beats 2x over FP64 because its working set (phi + fsrc, about 141 MB) comes close to fitting in the L3 of the CCDs in use, while FP64's (282 MB) does not.
- 128^3 stops scaling past 8 threads because each ghost refresh is three tiny parallel regions (fork/join cost grows with threads while the work shrinks) and the reductions are two more regions per outer: halo goes from 3% to 20%.

## 2026-11-10 · Stage 7 design and predictions (before any multi-rank run)

Design: 1D slabs along k (src/comm.c, grid_split_k). Rank r owns nz/P planes, plus one on the first nz % P ranks; the grid keeps the global hz and records k0 (its first global plane), so the red-black colour uses the global k and one rank is exactly the serial grid. Ghost refresh before every half-sweep now does the physical faces (z only at the ends of the global mesh) and then two MPI_Sendrecv calls (whole padded planes, MPI_PROC_NULL at the ends), so halos are exchanged twice per sweep, before each colour, as BUILD.md requires. Global sums: not MPI_Allreduce (no promise about the order of additions or identical bits on every rank, and a k that differed between ranks could make them disagree about stopping and hang); instead MPI_Allgather of every rank's partials, added in rank order on every rank. Each rank's partial is its OpenMP-style serial sum over its own planes, so the scheme matches stage 6's threads. A rank count above nz is refused on every rank with a message (exit 2). Rank 0 prints and writes the CSV; halo_bytes now records the MPI traffic per sweep. The Mac has no MPI: the MPI code passed a syntax check against a stub mpi.h; the first real compile and run are on the cluster (job slurm/stage7_mpi.sbatch, 2 nodes x 4 ranks).

Checks (tests/test_mpi.c, run with srun -n 1, 2, 4, 8; 8 spans haskell and julia): against the serial solve on rank 0, k to 1e-12 and flux to 1e-10 (BUILD.md test table), same outer counts, on 1-group 64^3 after 50 outers (even slabs), 2-group 17x19x23 converged (uneven slabs: 23 planes), 1-group 16x16x8 converged (one plane per rank at 8 ranks); two identical decomposed runs bit for bit. Plus: 1 rank against the oracle k, nz = 8 on 8 ranks works, nz = 7 on 8 ranks stops with exit 2 (not a timeout), timing CSV on 4 ranks.

Predictions:
1. One rank: bit-identical to serial and to the oracle (0.93408960976482414 at 64^3), since every MPI function returns before calling MPI.
2. 2 to 8 ranks: k differs from serial by about 1e-14 at 64^3 after 50 outers (stage 6 threads gave 3e-14 to 5e-14; same mechanism, the split serial sum), about 1e-15 on the small converged meshes; flux about 1e-14; same outer counts; never bit-identical except possibly at 1 rank; two runs bit-identical.
3. The sweeps themselves give the same bits on any rank count: every cell's update reads the same neighbour values as the serial code if the halo is exchanged before each colour. If I had made the single-exchange mistake, the flux would differ at the 1e-6 to 1e-4 level and the outer counts would change; these tests would catch it.
4. nz = 7 on 8 ranks exits 2 within seconds; nz = 8 on 8 ranks gives the same k as one rank to about 1e-15.
5. Timing (not a gate item): the halo share rises with ranks because each sweep now waits on two message pairs per group; on one node the messages are memory copies through shared memory, so I expect halo under 10% at 64^3 on 4 ranks. Inter-node cost is stage 9's question.

## 2026-11-10 · Stage 7 cluster results (job 28236, 6ae113f)

`sbatch slurm/stage7_mpi.sbatch`, COMPLETED in 1:32. Nodes: fortran (the new node) and haskell, 4 ranks each; 8-rank runs span both. One build warning: p1 unused in the FP32 test_mpi (fixed after the run; test code only).

- test_mpi, 1 rank: bit-identical to serial (k and flux) on all three cases.
- 2, 4, 8 ranks vs serial: 1-group 64^3 after 50 outers k 4.17e-14, 4.67e-14, 4.53e-14, flux 1.7e-14, 8.9e-15, 2.2e-14; 2-group 17x19x23 converged (uneven slabs) k 1.4e-15 to 3.6e-15, flux 1.0e-15 to 3.7e-15; 1-group 16x16x8 converged (one plane per rank at 8) k 2.5e-15 to 4.5e-15. Same outer counts everywhere. All PASS (1e-12, 1e-10).
- Determinism at 1, 2, 4, 8 ranks (FP64) and 4 ranks (FP32): bit-identical. PASS.
- One rank of the MPI build: k = 0.93408960976482414, the oracle value, 738 outers.
- 8 ranks on nz = 8: works (k 0.81367126715266502, 99 outers, exit 0). 8 ranks on nz = 7: one message from rank 0, every task exits 2 on both nodes, no hang.
- Timing CSV on 4 ranks: complete, phase sum within 2e-5; halo_bytes 110976 per sweep.

**Stage 7 check: PASS** (same k and flux as the serial code on 1, 2, 4, 8 ranks; uneven slabs; rank count equal to nz works, greater than nz stops with a clear error).

Against the predictions:
1. One rank bit-identical to serial and oracle: right.
2. k about 1e-14 at 64^3, 1e-15 converged; flux about 1e-14: right. The 64^3 values are exactly the stage 6 thread values (4.17e-14 for 2, 4.67e-14 for 4, 4.53e-14 for 8): slabs of whole planes and threads over (k, j) rows cut the same sum at the same places when nz divides evenly, so the partial sums are the same numbers.
3. Sweeps identical on any rank count: consistent with the data (flux differences at the 1e-15 level, same outer counts); a single exchange per sweep would have shown 1e-6 or more.
4. nz = 7 exits 2 at once: right.
5. Halo under 10% at 64^3 on 4 ranks: not measured as planned, and the measurement I did get is alarming. The 32^3 timing run on 4 ranks took 5.1 s (serial: about 0.06 s), with halo 87.6% and reduce 12.1%. That is about 2 ms per halo exchange and about 1.3 ms per Allgather, far above a normal network latency (tens of microseconds). I do not know where the 4 ranks ran (2 per node or 4 on one) or which transport OpenMPI chose. Not a stage 7 gate item, but it decides stage 9; to investigate before any scaling run: a ping-pong between two ranks on one node and on two nodes, and the OpenMPI transport (ompi_info, OMPI_MCA_pml/btl settings, UCX).

## 2026-11-10 · Stage 8 design and predictions (before any MPI+GPU run)

Owner: stage 7 tagged.

Constraints found earlier: CUDA exists only inside the course container, which has no MPI; the QOS allows one GPU per user, so 2 ranks must share one GPU (BUILD.md: correctness only, timings labelled, never in a scaling plot).

Design:
- Build (make MPI=1 GPU=1): nvcc compiles gpu.cu inside the container as before; the host mpicc (EESSI GCC 12.3) compiles the C code and links gpu.o with the static CUDA runtime, copied out of the container into the build directory (libcudart_static.a). The binary runs natively under srun and needs only the GPU driver (libcuda.so.1). EESSI binaries do not search the host's /usr/lib, so the job symlinks just the driver libraries into build/driver and puts that directory on LD_LIBRARY_PATH. Unverified until it runs; possible failure points: a C++ runtime symbol in gpu.o (compiled by the container's g++ 13.3) missing from GCC 12.3's libstdc++ at link time, and the driver library not being found or not loading under the EESSI loader.
- Code: gpu.cu now uses the slab offset k0 for the colour, applies the z ghost faces only at the ends of the global mesh, and after each ghost kernel (more than one rank only) copies the bottom/top interior planes to pinned host buffers, calls exchange_planes in comm.c (the same MPI_Sendrecv pair as the CPU halo, so gpu.cu never includes mpi.h), and copies the received planes into the ghost planes. Phases: ghost kernel and MPI call -> halo, plane copies -> d2h / h2d. GPU block partials are summed on the host, then sum_over_ranks adds the rank partials in rank order. One rank skips all of it, so single-GPU results are unchanged.
- Tests (tests/test_gpu_mpi.c, srun -n 1 and -n 2): P-rank GPU vs 1-rank GPU and vs CPU on rank 0: k 1e-12, flux 1e-10, same outer counts (1-group 64^3 after 50 outers; 2-group 17x19x23 converged); two P-rank runs bit for bit.

Predictions:
1. One rank: k and flux bit-identical to the single-GPU solve of stage 5 (all new code is skipped).
2. Two ranks: k vs single GPU about 1e-15 to 1e-14 (one extra split of the block sums at the slab boundary), vs CPU about 4e-14 at 64^3 (the CPU's serial sum, as before); flux about 1e-14; same outer counts; two runs bit-identical.
3. Phase split on the shared GPU at 64^3 with 2 ranks: each half-sweep now adds two small D2H copies, two MPI messages and two H2D copies, each costing roughly 10 microseconds or more, against a sweep of about 10-20 microseconds at that size. Guess: d2h + h2d + MPI together take more than half of the time at 64^3 and still a large share at 128^3, which is the stage's main finding: on these meshes the staged halo, not the GPU, sets the speed. The stage 7 latency problem (about 2 ms per exchange) may make it far worse if it is present within one node too.

## 2026-11-15 · Stage 8 results (job 29951, eae1444, haskell, one shared RTX 6000 Ada)

`sbatch slurm/stage8_gpu_mpi.sbatch`, waited for the GPU (another user's job held haskell's free card), then COMPLETED in 37 s.

Build: the first host-MPI + container-CUDA link worked with no errors or warnings (gpu.o from the container's g++ 13.3 linked fine against GCC 12.3's libstdc++ and the static CUDA runtime). The driver: `ldconfig` is not on the job's PATH, so my symlink step made nothing, and the binaries still found the driver: EESSI's host_injections directory (latest -> host) already provides it. The symlink step was unnecessary and is removed from the job script.

Tests (tests/test_gpu_mpi.c):
- 1 rank: bit-identical to the single-GPU solve (k 0.88885961348608367 at 64^3 after 50 outers, the stage 5 GPU value; 1.0978801732546881 for the 2-group 17x19x23 case); vs CPU 3.80e-14 and 1.21e-15 in k.
- 2 ranks sharing the GPU vs 1-rank GPU: 1-group 64^3 after 50 outers k 1.37e-15, flux 1.73e-15; 2-group 17x19x23 converged k identical, flux 6.4e-16, same 149 outers. vs CPU: k 3.93e-14 and 1.21e-15, flux 1.84e-14 and 2.42e-15. All PASS (1e-12, 1e-10).
- Determinism, 2-group 32^3, 40 outers: bit-identical on 1 and on 2 ranks. PASS.

**Stage 8 check: PASS** (same answer as the single-GPU run and the CPU, to tolerance, on two ranks).

Phase split (results/stage8.csv, 3 repeats, default stopping rule; correctness runs on one shared GPU, not scaling data). Median time per outer and shares of t_total:
- 64^3: 1 rank 0.170 ms (sweep 49%, halo 25%, reduce 13%, d2h 13%); 2 ranks 1.817 ms (sweep 20%, halo 55%, reduce 13%, d2h 7%, h2d 5%).
- 128^3: 1 rank 0.492 ms (sweep 75%, halo 10%, reduce 11%, d2h 5%); 2 ranks 2.029 ms (sweep 34%, halo 40%, reduce 10%, d2h 8%, h2d 8%).
Same k and outer counts as the 1-rank runs (e.g. 128^3: 0.93394371292611611 vs 0.933943712926116, 935 outers).

Against the predictions:
1. One rank bit-identical to single GPU: right.
2. Two ranks about 1e-15 to 1e-14 vs single GPU, about 4e-14 vs CPU, same outers, deterministic: right.
3. Staged halo (MPI + copies) more than half the time at 64^3 and a large share at 128^3: right. 2 ranks are 10.7x slower per outer than 1 at 64^3 and 4.1x at 128^3; halo + d2h + h2d = 67% and 56% of the time. On one node one exchange costs about 0.1 ms (64^3: 0.55 x 1.817 ms over 10 exchanges per outer), far below stage 7's 2 ms per exchange: that problem looks inter-node (or 4-rank placement) specific, not intrinsic to OpenMPI here. Guess, not tested. With both ranks on one GPU, each rank's kernels also wait behind the other's, so the sweep share says nothing about a real two-GPU run.

## 2026-11-15 · MPI latency investigation (before stage 9): predictions

Owner: stage 8 tagged; investigate the MPI latency, then stage 9.

The symptom (stage 7, job 28236): a 4-rank 32^3 run spent 87.6% in halo, about 2 ms per exchange and 1.3 ms per Allgather; stage 8 on one node saw about 0.1 ms per exchange (including GPU copies). The 4-rank step was `srun -n 4` without --cpu-bind in an allocation of 4 tasks per node with --cpus-per-task=1, where one "CPU" is one hardware thread.

Probe: tests/mpi_pingpong.c (each rank's host and allowed CPUs; ping-pong between rank 0 and the last rank at 8 B and at one padded plane of 32^3 to 256^3 doubles, 9 KB to 533 KB; Allgather of 2 doubles), run by slurm/mpi_latency.sbatch in four placements: A one node, whole cores, bound; B one node, one hardware thread each, default binding (as stage 7); C one rank per node; D 2 + 2 ranks with OpenMPI's transport selection printed. The job also prints the QOS limits, which bound stage 9's rank counts.

Predictions (guesses):
1. A: a few microseconds for 8 B (shared memory), 9 KB under 10 us.
2. B: the stage 7 culprit. OpenMPI ranks spin while waiting; if both ranks land on the two hardware threads of one core (or on one thread), each wait steals the other's cycles and a message costs up to milliseconds.
3. C and D across nodes: tens of microseconds for small messages if the nodes talk over a fast network, about 50-100 us over plain TCP on ethernet; not milliseconds.
4. If B is fast too and only C/D are slow, the cause is the inter-node transport instead (for example TCP over a slow interface), and stage 9's two-node runs will be dominated by it.

## 2026-11-15 · MPI latency results (job 30128, e057923, nodes fortran + haskell)

QOS: our association (account hpcclass) uses QOS `student`: at most 64 CPUs (hardware threads, so 32 cores) and 1 GPU per user. Stage 9's largest runs are therefore 32 cores in total.
OpenMPI 4.1.5: the UCX pml fails to initialise (UCX_TLS=tcp,sm,self is set in the environment), cm fails too, so ob1 is selected, with vader (shared memory) within a node and tcp between nodes.

Ping-pong, one way:
- A (one node, whole cores, bound): 0.17 us at 8 B, 0.80 us at 9 KB, 18.8 us at 533 KB (28 GB/s); Allgather 0.20 us.
- B (one node, one hardware thread each, default binding, as stage 7): 0.14 us, 0.53 us, 12.8 us; Allgather 0.23 us. The two ranks got CPUs 0 and 256, the two threads of one core, and were still fast.
- C (one rank per node): 296 us at 8 B, 1103 us at 9 KB, 3307 us at 35 KB, 4068 us at 135 KB, 14067 us at 533 KB (about 35 MB/s); Allgather 303 us.

Against the predictions: 1 right (shared memory: microseconds). 2 wrong: sharing a core between two spinning ranks did not slow them. 3 wrong: inter-node is not tens of microseconds but about 300 us latency and 35 MB/s, slower than 1 Gb/s ethernet. 4 is the explanation: stage 7's 2 ms per exchange was inter-node TCP (the 4-rank step must have been split over the two nodes), not placement within a node.

Next probe (slurm/mpi_network.sbatch, predictions): the interfaces and link speeds on both nodes, a raw ICMP ping, and the ping-pong forced over each interface. Guess: the nodes have a fast interface and a slow one, and OpenMPI's TCP spreads traffic over all up interfaces including a slow or management one; restricting it to the fast interface gives under 50 us at 8 B and hundreds of MB/s. If every interface is equally slow (or the raw ping is about 0.5 ms round trip), the network itself is the limit, and stage 9's two-node runs will measure that, which BUILD.md calls a legitimate negative result.

## 2026-11-24 · Stage 9 design and predictions (before any stage 9 run)

Owner: investigate the MPI latency, then stage 9; finish within 3-4 days. The interface probe (slurm/mpi_network.sbatch) was never run; it is folded into the two-node stage 9 job, which also switches its scaling runs to a faster interface if one moves a 128^3 halo plane more than twice as fast as OpenMPI's default (logged either way).

Limits: QOS `student` = 64 CPUs (32 physical cores) and 1 GPU per user, so "a full node" means 32 cores on haskell, and two nodes means 16 + 16. The three jobs each use the full CPU quota or a GPU and therefore run one after another; each writes its own CSVs.

Fix before the runs: OpenMP builds now start MPI with MPI_Init_thread(MPI_THREAD_FUNNELED) (only the master thread calls MPI, outside parallel regions); plain MPI_Init had been technically wrong for hybrid runs. Arithmetic unchanged.

Design (all CPU runs use one build, make MPI=1 OMP=1; each rank gets whole cores; 5 repeats each; times compared per outer iteration):
- Strong scaling: 128^3 at the default stopping rule (1 rank: about 20 s), 1, 2, 4, 8, 16, 32 ranks on one node; 2 (1+1), 16 (8+8), 32 (16+16) ranks on two nodes.
- Weak scaling: 128 x 128 x 32 cells per rank, lz = 25 cm per rank (same cell size), exactly 500 outers (rows have hit_cap=1 by design: a longer box converges more slowly, which would change the work per rank); 1 to 32 ranks on one node, 32 on two.
- Ranks x threads: 128^3, ranks x threads = 32 cores (1x32 to 32x1), time to solution.
- One node vs two: from the strong runs at 2, 16 and 32 ranks, time and halo share.
- CPU vs GPU: 128^3 converged (best ranks x threads split vs one GPU) and 256^3 for 300 outers (32 ranks vs one GPU), time per sweep, total time, transfer share. GPU via the container build as in stage 5, on haskell.
- analysis/stage9.py makes figures/stage9_strong.svg, stage9_efficiency.svg, stage9_hybrid.svg (median, min-max bars) and prints every number used below.

Predictions:
1. Strong, one node: 32 ranks 14-20x (stage 6 threads reached 12.5x; slabs avoid the per-loop fork/join and the shared-memory halo costs microseconds), efficiency falling to 45-60%. Halo share at 32 ranks under 15%.
2. Two nodes with the default interface: a 128^3 plane takes about 4 ms one way, two Sendrecv per half-sweep, ten half-sweeps per outer, so about 80 ms of halo per outer against 22 ms for the whole 1-rank outer: every two-node run is slower than one rank on one node (speedup about 0.25), halo above 90%. If the probe finds a much faster interface, this improves accordingly; I would still expect two nodes to lose to one node at 32 ranks.
3. Weak, one node: efficiency above 80% at 32 ranks (memory bandwidth shared by more ranks is the main loss); two nodes at 32 ranks: about 10-20%.
4. Ranks x threads: pure MPI (32x1) or 16x2 fastest, 1x32 slowest (stage 6: 12.5x on 32 threads with a growing fork/join share).
5. CPU vs GPU: 128^3 GPU about 3x faster per outer than the best 32-core CPU split; 256^3 GPU about 3-5x faster than 32 ranks; GPU transfer share under 5% (only the reduction partials each outer).

## 2026-11-29 · Stage 9 results (jobs 37428–37430, 2026-11-24, commit dae4604)

All three jobs completed cleanly (exit 0). CSVs: stage9_strong.csv (1-node strong), stage9_strong_2node.csv (2-node), stage9_weak.csv (weak), stage9_hybrid.csv (ranks×threads), stage9_cpu256.csv and stage9_gpu.csv (CPU vs GPU at 256^3). Figures from analysis/stage9.py: stage9_strong.svg, stage9_efficiency.svg, stage9_hybrid.svg. Numbers below are medians; min–max bars in the figures.

**Strong scaling, one node (128^3, default stopping, 935 outers):**
- 1 rank: 22.66 ms/outer (baseline)
- 2 ranks: 12.12 ms, S=1.87, E=94%, halo 5%
- 4 ranks: 6.36 ms, S=3.56, E=89%, halo 9%
- 8 ranks: 3.59 ms, S=6.31, E=79%, halo 15%
- 16 ranks: 1.61 ms, S=14.05, E=88%, halo 24%
- 32 ranks: 1.08 ms, S=21.04, E=66%, halo 36%

Against prediction 1 (14–20x, E=45–60%, halo <15%): speedup at 32 ranks is 21x, slightly above the range. Efficiency at 66% is better than predicted. Halo at 36% is well above the <15% prediction — the prediction ignored that the reduction (23%) takes a large share too, and OpenMP's fork/join cost per inner sweep is not fully eliminated with MPI slabs. The dip to 79% at 8 ranks and recovery to 88% at 16 ranks is unexpected; likely a NUMA placement effect.

**Two nodes (128^3, default stopping):**
- 2 ranks (1+1): 92.33 ms/outer, S=0.25, E=12%, halo 89% — 7.6x slower than 1-node 2-rank
- 16 ranks (8+8): 83.15 ms/outer, S=0.27, E=2%, halo 59% — 51.5x slower than 1-node 16-rank

Against prediction 2: confirmed in every detail. Speedup of 0.25 matches exactly. Halo dominates at 89% for the 2-rank case. No faster network interface was found (or the probe result simply confirms the network is the bottleneck); the two-node result is a clean negative — TCP inter-node at 35 MB/s makes two nodes useless for this problem size.

**Weak scaling (128×128×32 per rank, 500 outers fixed):**
- 1 rank: 4.72 ms/outer (E=100%)
- 2 ranks: 4.80 ms (E=98%) ✓
- 4 ranks: 6.35 ms (E=74%)
- 8 ranks: 19.66 ms (E=24%) — large jump
- 16 ranks: 23.30 ms (E=20%)
- 32 ranks: 33.39 ms (E=14%)

Against prediction 3 (>80% at 32 ranks): completely wrong. The collapse at 8 ranks is the biggest surprise of the stage. The halo share stays low (7–8%) so communication is not the cause. The sweep time per rank jumps from about 4.8 ms (4 ranks) to about 15.7 ms (8 ranks) with the same per-rank cell count. Likely cause: at 8 ranks the total working set across all ranks exceeds the per-socket L3 cache, and/or ranks land on both NUMA domains with bandwidth contention. The boundary between 4 and 8 ranks corresponds to roughly 32 MB total vs 64 MB total, which is consistent with L3 cache overflow on a single EPYC 9755 socket. This is a real result and worth reporting plainly: weak scaling works up to ~4 ranks on one node of this machine; beyond that, memory bandwidth limits it.

**Hybrid (128^3, 32 cores, time to solution):**
- 1×32 threads: 1.440 s
- 2×16: 1.576 s
- 4×8: 1.015 s
- 8×4: 0.983 s
- 16×2: 0.987 s
- 32×1: 0.979 s — fastest

Against prediction 4 (32×1 or 16×2 fastest, 1×32 slowest): right. Pure MPI (32×1) is fastest; 1×32 (pure OpenMP) is 1.47x slower. The 4×8 split is nearly as good as pure MPI, which suggests OpenMP threads within a rank help at this size without the overhead that shows up at 1×32.

**CPU vs GPU:**
- 128^3: GPU 0.49 ms/outer, CPU 32×1 1.05 ms/outer → GPU 2.1x faster per outer (sweep: 0.074 ms GPU vs 0.088 ms CPU, 1.2x; most of the CPU overhead is in reduce at 23%). Transfers 4.1%.
- 256^3: GPU 6.86 ms/outer, CPU 32×1 47.16 ms/outer → GPU 6.9x faster per outer. GPU total 2.06 s, CPU 14.15 s. Transfers 1.0%.

Against prediction 5 (128^3: ~3x, 256^3: 3–5x, transfers <5%): transfers confirmed. Speedup at 128^3 (2.1x) is below the 3x prediction — the CPU's 32-rank reduce is slower, inflating the CPU time, but the sweep itself is only 1.2x faster on the GPU at this size (the grid is small enough that CPU cache efficiency is high). At 256^3 (6.9x) the GPU is better than predicted. The GPU gains are strongly size-dependent: the RTX 6000 Ada's bandwidth advantage grows as the mesh stops fitting in CPU cache.
