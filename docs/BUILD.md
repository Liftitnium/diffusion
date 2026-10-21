# Building the Project Solo: A Stage-by-Stage Guide

Oct 21, 2026 · @Raji Nasr Allah

Build the solver in fifteen stages, 0 to 14, and do not start a stage until the previous stage's check passes. With no deadline, the gates replace the calendar: Simple is done at stage 9, Mid at stage 12, and Ceiling is optional. The order differs from the team plan in one way: the CUDA port moves up to stage 5, right after the FP32 build, because it is the part you are learning.

## Roadmap

&#91;embedded content: build roadmap · 4 phases, 2 gates, write-up at each tier\]

Work left to right, and stop at a gate with a finished, written-up result; the Ceiling phase is optional, and stage 14 is repeated at every boundary.

## Working rules for a solo build

Without teammates to catch mistakes and without a deadline to force decisions, six habits keep the project honest and finishable.

1. **Gates, not dates.** A stage is finished when its check passes, and not before. Write the check's result into `NOTES.md` with the date and the commit hash, then tag the commit (`git tag stage-3-pass`). If a check fails, you stay in the stage.
2. **Freeze the oracle.** Once the serial FP64 solver passes stage 1, it becomes the reference every later version is compared with. Tag it, keep it building, and change it only to fix a proven bug. Every parallel, GPU and low-precision version is tested by diffing against it on small cases.
3. **Understand every line before it counts.** If an AI assistant or a tutorial wrote part of the code, read it line by line and be able to explain it, and treat it as unverified until its stage check passes. Code you cannot explain is the usual origin of bugs that surface three stages later.
4. **One change per commit, one comparison per run.** Switching the mesh, the precision and the thread count in the same run makes any difference uninterpretable. Change one thing, rerun the validation test, then the next.
5. **Write the prediction before the run.** For each experiment, add to `NOTES.md` what you expect to see and why, before you look. The hypotheses in the topic document are a start. This is the cheapest protection against explaining whatever the data show after the fact.
6. **Keep a backlog, not a to-do creep.** New ideas go into `BACKLOG.md`, not into the current stage. Look at the backlog only when a tier is complete.

**Getting an outside check.** A solo physics setup has no second pair of eyes, and the benchmark inputs are the likeliest place for a silent error. Plan one review: ask a physics or nuclear-engineering person (the plan suggests the instructor or a faculty member) to look at your cross-section table, material map and boundary conditions once, before the Mid tier results are taken seriously. Even a one-page summary of the setup and the validation results is enough for them.

**Soft pacing.** With no deadline it helps to pick a rough pace for yourself. Something like one stage per week for stages 0 to 9 is a reasonable guess, but treat it as a prompt to check in rather than a promise, and notice if a stage takes three times longer than expected, which usually signals a misunderstanding worth stopping to resolve.

**What goes in `NOTES.md`.** Date, stage, what you ran (commit hash and command), what you predicted, what happened, and what surprised you. The write-up in stage 14 is largely assembled from it, and surprises recorded at the time are the ones that make the report honest.

## Repository layout and data structures

The layout follows the assignment (`src/`, `env/`, `slurm/`, `data/`, `results/`, `REPRODUCE.md`) and adds a `tests/` folder and the two notebooks from the working rules.

```text
diffusion/
├── src/
│   ├── precision.h      # typedefs: real, store_t, accum_t (one place, switched by -D flags)
│   ├── grid.h grid.c    # Grid struct, IDX macro, ghost-layer helpers
│   ├── problem.h        # cross sections per material, box or benchmark loader
│   ├── solver.c         # power iteration, red-black sweeps (CPU, serial/OpenMP)
│   ├── comm.c           # MPI decomposition and halo exchange
│   ├── gpu.cu           # CUDA sweep, reduction, halo pack
│   ├── timers.h         # MPI_Wtime wrappers, CSV row writer
│   └── main.c
├── tests/               # analytic box tests, parallel-consistency scripts
├── env/                 # module load lines, nvcc and mpicc versions, recorded at build
├── slurm/               # sbatch templates
├── data/                # benchmark input files (small)
├── results/             # raw CSVs only, never edited by hand
├── Makefile
├── REPRODUCE.md
├── NOTES.md             # dated log: prediction, result, surprise
└── BACKLOG.md           # ideas parked until a tier is complete
```

**One precision header.** Every array and accumulator uses a named type, so a compile flag switches the configuration and no kernel contains a bare `double` or `float`:

```c
// precision.h
#if defined(USE_FP32)
  typedef float  real;      // stored and computed
#else
  typedef double real;
#endif
typedef double accum_t;     // reductions; becomes 'real' for the all-FP32 configuration B
#define ACC_IS_REAL 0       // set to 1 in the build for configuration B
#define R(x) ((real)(x))    // use R(0.5) instead of 0.5 so constants never promote
```

**Grid and problem structs.** Keep the data layout dull and explicit; the same arrays go to the GPU unchanged.

```c
typedef struct {
    int  nx, ny, nz;          // interior cells per rank (slab) or global
    int  ng;                  // number of energy groups
    real hx, hy, hz;          // mesh spacing in cm
    size_t stride_j, stride_k;// (nx+2) and (nx+2)*(ny+2) for padded arrays
    size_t ngrid;             // padded cells per group: (nx+2)*(ny+2)*(nz+2)
} Grid;

#define IDX(g, i, j, k) ( (size_t)(g) * gp->ngrid + (size_t)(k) * gp->stride_k \
                          + (size_t)(j) * gp->stride_j + (i) )

typedef struct {
    real *D;        // [group][cell]  diffusion coefficient
    real *sig_r;    // [group][cell]  removal
    real *sig_s;    // [group][group][cell] scattering, or per material if small
    real *nusig_f;  // [group][cell]  nu * fission
    real  chi[8];   // fission spectrum (up to 8 groups)
    unsigned char *mat;  // [cell] material id, if cross sections are tabulated per material
} Problem;
```

Two layout decisions deserve a sentence each. Use one padded ghost layer on every side of every array, so the sweep kernels have no boundary branches and halo exchange writes straight into the ghost cells. And store the group index outermost (`g` slowest), so each group's flux is one contiguous block that can be solved and copied independently.

**Build with flags that record themselves.** The `Makefile` should take the precision as a variable (`make PREC=fp32`), put the exact compiler lines into `env/build_info.txt` at every build, and use the same optimization flags for every precision. Never edit `results/` by hand.

## Stages 0 to 4: foundation and the serial solver

These five stages produce the validated FP64 oracle and the first precision numbers, using only a CPU, so a GPU queue is never in your way.

### Stage 0: repository and cluster

**Build.** Create the layout from the previous section, a Makefile that compiles a hello-world MPI program, and a first `git` commit. On the cluster run `sinfo` and `module avail` to learn the real partition and module names. Load the assignment's `OpenMPI/4.1.5-GCC-12.3.0` module, build, and launch a two-node `srun` job. Submit one GPU job that only runs `nvidia-smi`.

**Check.** Output arrives from every rank on both nodes, hostnames differ, and the GPU job prints your GPU model and compute capability.

**Pitfalls.** Module and partition names often differ from the assignment's examples; copy the working `module load` lines into `env/modules.sh` the moment they work. Learn the queue time limits now.

### Stage 1: serial one-group FP64 solver

**Build.** The padded arrays and `IDX` macro, constant-coefficient red-black Gauss-Seidel on a box with zero flux on all faces (ghost value equal to minus the cell value), and the power iteration with normalization. One group means the fission source is just νΣ\_f times the flux.

**Check.** Four tests from the topic document, all on this stage: (1) k matches the exact discrete formula at N = 16, 32 and 64 to within the iteration tolerance; (2) k against the continuous formula improves about 4× per halving of the mesh; (3) a non-cubic box such as 80 × 100 × 120 cm passes the same tests; (4) swapping the x and z lengths and the mesh counts together gives the same k. Do not continue until all four pass.

**Pitfalls.** A ghost value with the wrong sign (plus instead of minus) gives a plausible but wrong k, off by a few percent. Forgetting to normalize the flux each iteration makes the numbers overflow slowly. A bare `0.5` constant is a `double`; use `R(0.5)`.

### Stage 2: timers and logging

**Build.** `MPI_Wtime` around the sweeps, the reductions and the (later) halo exchange, and a function that appends one CSV row per run with every field in the experiment-protocol section. Record the commit hash, node name, rank and thread counts, and precision in each row.

**Check.** A baseline `sbatch` run writes a complete row, and the phase times add up to the total within about 2 percent.

**Pitfalls.** Exclude input reading and output writing from the timed region. Call `MPI_Barrier` before starting a timer in a parallel run, or the first rank to finish will look faster than the others.

### Stage 3: the second energy group

**Build.** Add group coupling: the fast group is solved first, with the fission source on the right; the thermal group second, with the scattering source from the fast group. Add the fission spectrum χ and the loops over groups.

**Check.** (1) The exact discrete two-group formula from the topic document, on a box, to the iteration tolerance. (2) An independent check on a tiny 4 × 4 × 4 mesh: build the matrices M and F in a small Python script with `scipy.sparse`, compute the largest eigenvalue of M⁻¹F with `scipy.sparse.linalg.eigs`, and compare with your solver's k to about 1e-10. Keep the script in `tests/`.

**Pitfalls.** Solving the thermal group before the fast group, wrong scattering direction (1 → 2, not 2 → 1), and forgetting that χ₂ = 0 means the thermal group has no direct fission source.

### Stage 4: the FP32 build and the first pcm numbers

**Build.** Compile with `-DUSE_FP32` so `real` becomes `float`. Add `-Wdouble-promotion -Wconversion` to the compiler flags in FP32 builds to expose any place a `double` sneaks in, and fix each one. Keep the reductions in `double` for now (that is configuration C), and make a second build with float accumulators for configuration B.

**Check.** Run FP64 and FP32 on the same box problem for N = 32, 64, 128, 256 and record the reactivity difference in pcm for each. FP32 must converge (the stopping rule from the topic document is reachable) and the iteration counts must be recorded.

**What you get.** The first plot of the project: precision error in pcm against mesh size. The topic document predicts it grows with N; this is your first chance to be right or wrong about it. Write the prediction in `NOTES.md` before you run.

## Stages 5 and 6: the CUDA port and OpenMP

This is where the order differs from the team plan: the GPU port comes before MPI, because it is the new skill and because a validated single-GPU solver makes the later MPI-with-GPU step much smaller.

### Stage 5: CUDA port on one GPU

**Prerequisites.** Learning-path exercises 1 to 10 in the CUDA document, in particular the red-black sweep (exercise 6), the reduction (exercise 7) and the whole-GPU solver (exercise 8). The stage is mostly assembling those pieces inside your real code.

**Build.** Put the sweep kernel, the reduction and the fission-source update in `gpu.cu`. Copy the problem data to the GPU once at the start. Keep the flux on the device through the whole power iteration, copying back only k and the convergence norms each outer step and the full flux at the end. Time kernels with CUDA events, and time host-device copies separately, as the assignment asks. Launch with one rank and one GPU.

**Check.**

- On the analytic box, GPU and CPU FP64 k agree within the iteration tolerance (differences of order 1e-12 are summation-order noise and are fine; 1e-6 is a bug).
- Flux arrays differ by at most about 1e-10 relative on a 64³ mesh after the same number of sweeps.
- Two identical GPU runs give identical bits (deterministic reductions, no atomics).
- The effective bandwidth of the sweep is computed and compared with a device copy, from the CUDA document's bandwidth section; write the percentage into `NOTES.md`.

**Pitfalls.** Mixing up which array is `phi_old` after a pointer swap; forgetting to refresh ghost cells between the red and black launches when a boundary condition needs it; timing a kernel without synchronizing; reading back the whole flux every iteration, which buries the kernel time under PCIe transfers.

**A negative result is fine.** If the GPU is slower than the CPU on small meshes because launch overhead and transfers dominate, that is a result. Find the mesh size where the GPU wins, if there is one, and explain the crossover.

### Stage 6: OpenMP

**Build.** Add `#pragma omp parallel for collapse(2) schedule(static)` over the k and j loops of each color sweep. Initialize the arrays in a loop that uses the identical schedule, so that each thread's pages are placed in its own memory (first-touch placement). Pin threads with `OMP_PROC_BIND=close` and `OMP_PLACES=cores`, and set `OMP_NUM_THREADS` from Slurm's `--cpus-per-task`.

**Check.** The same k, within the iteration tolerance, on 1, 2, 4 and 8 threads, and a flux difference of order 1e-10 or less. An `omp reduction(+:sum)` adds in an order that depends on the thread count, so bitwise equality across thread counts is not expected; run-to-run equality at one fixed thread count should hold.

**What to expect.** A bandwidth-bound loop does not speed up linearly. Speedup grows until the memory channels saturate, which for a typical server socket happens at a fraction of its cores. Plot speedup against threads and compare with the STREAM measurement in the Ceiling tier: the flattening point is the evidence for the bottleneck claim.

**Pitfalls.** Initializing arrays in a serial loop, which places all pages in one thread's memory and caps scaling; a missing `schedule(static)`, which changes which thread touches which page from one loop to the next; and oversubscribing cores by running more threads than `--cpus-per-task` allows.

## Stages 7 to 9: MPI, MPI with GPUs, and the scaling runs

Stage 9 completes the Simple tier. Everything before it exists so that the scaling numbers are measured on code you have already shown correct.

### Stage 7: MPI with 1D slabs

**Build.** Split the mesh along k (the slowest-varying index, so a halo plane is contiguous). Each rank owns `nz / P` planes, with the remainder spread over the first ranks, plus one ghost plane on each side. Exchange halos with `MPI_Sendrecv` and use `MPI_PROC_NULL` for the missing neighbour at the two ends. Global quantities (fission-source sum, norms) use `MPI_Allreduce` with `MPI_DOUBLE`. The physical boundary condition applies only on the first rank's bottom and the last rank's top.

**The red-black detail that is easy to miss.** A black cell on the rank boundary reads the red cell in the neighbour's plane, which must already be updated. So halos are exchanged twice per sweep: after the red half-sweep and again after the black half-sweep (or, equivalently, before each color). A single exchange per full sweep gives a result that differs from the serial code and still converges, which makes the bug hard to notice.

**Check.**

- The same k (within the iteration tolerance) and flux (about 1e-10 relative) as the serial oracle on 1, 2, 4 and 8 ranks.
- A mesh whose nz is not divisible by the rank count, to test uneven slabs.
- A rank count equal to nz and one greater than nz: the first must work, the second must stop with a clear error, not hang.

**Pitfalls.** Posting blocking `MPI_Send` calls on every rank before any `MPI_Recv` deadlocks for large messages, so use `MPI_Sendrecv` or non-blocking calls with `MPI_Waitall`. Different summation order across rank counts makes the last bits differ; compare to a tolerance.

### Stage 8: MPI with GPUs

**Build.** One rank per GPU, the staged halo exchange from the CUDA document (device to pinned host, MPI, host to device), and the GPU reduction feeding `MPI_Allreduce`. Time the compute, the device-host copies, and the MPI call separately; the split is the main finding of this stage.

**Check.** Same answer as the single-GPU run and the CPU oracle, to tolerance, on two ranks.

**If you have only one GPU.** Two ranks can share one device for a correctness test (`cudaSetDevice(0)` on both), but timings from that setup are meaningless for scaling, so label them as correctness runs and do not put them in a scaling plot.

### Stage 9: scaling runs (Simple tier complete)

**Experiments.** Run each with at least 5 repeats and report the median with the spread.

| Experiment | What varies | What stays fixed | Reported |
| --- | --- | --- | --- |
| Strong scaling | Ranks (1, 2, 4, up to a full node, then two nodes) | The whole mesh | Speedup S = T₁ / T\_p, efficiency E = S / p |
| Weak scaling | Ranks, with the mesh growing in nz in proportion | Cells per rank | Efficiency E = T₁ / T\_p |
| Ranks × threads | The split of a fixed number of cores between MPI and OpenMP | Total cores and mesh | Time to solution |
| One node versus two | Placement of the same rank count | Rank count and mesh | Time, halo share of runtime |
| CPU versus GPU | Device | Mesh | Time per sweep, total time, transfer share |

**Check.** Plots generated from the CSVs by a script in the repository, not by hand, showing speedup and efficiency with error bars. The Simple tier is complete when these exist and `REPRODUCE.md` regenerates one of them.

**Pitfalls.**

- Choose the mesh so that the one-rank run takes at least a few seconds, otherwise timer resolution and start-up costs distort the speedup.
- 1D slabs limit strong scaling to nz ranks, and the halo share grows as slabs get thin; that is expected and is the motivation for the 3D decomposition in a later stage.
- Run the 1-rank baseline in the same allocation or on the same node type as the scaled runs, because nodes can differ.
- Report what a negative result means: a parallel efficiency of 40 percent on two nodes is a measured fact about the network and the halo size, and the explanation is part of the answer.

## Stages 10 to 12: benchmark, precision study, profiling (Mid tier)

These stages turn a working parallel solver into a research result. The order matters: validate the physics first, then measure precision, then profile and optimize.

### Stage 10: the IAEA 3D PWR benchmark

**Build.** First obtain the benchmark specification (see the topic document for what to take from it). Write a loader that reads the geometry and material map per axial layer from a small text file in `data/`, expands each assembly into n × n cells per side, and fills the per-cell cross-section arrays. Add the boundary conditions the specification states: reflective faces on the symmetry planes of the quarter core and vacuum on the outside. Use the harmonic-mean interface coefficient.

**Check, in order.**

1. A single-material version of the benchmark geometry runs and gives a k close to the bare-box formula for that shape.
2. FP64 k-eff on a mesh ladder (for example 1, 2, 4 and 8 cells per assembly side) moves toward the published reference. Plot k against refinement.
3. Assembly powers against the published distribution: report max and RMS relative difference and the peaking factor.
4. The symmetric input gives a symmetric output.
5. 1, 2 and 4 ranks agree with the serial result to tolerance.

Have the outside physics review from the working rules done before you treat these numbers as validated.

**Pitfalls.** An arithmetic instead of harmonic mean at interfaces; the vacuum boundary written as zero flux at the cell centre; misplaced control rods (an off-by-one in the axial layer map is common); mixing units between cross sections in cm⁻¹ and mesh sizes in other units; checking only k, which can be right by accident while the power shape is wrong.

### Stage 11: the remaining precision configurations (C to E)

B is already done in stage 4. Choose one fixed mesh for the whole study, fine enough that the difference against the published reference has stopped changing much, and use the same stopping rule and `omega` throughout. Write each prediction in `NOTES.md` first (the hypothesis table in the topic document lists them).

- **C. FP32 with FP64 reductions.** The compute arrays are `float`, `accum_t` is `double`. This is mostly a flag change from stage 4 if the reductions already use `accum_t`.
- **D. FP32 inner solves, FP64 outer.** Keep the flux and the residual in FP64, and solve the correction equation in FP32 with a few sweeps, then add it back in FP64. Note that this stores an FP64 flux and an FP32 correction, so memory use and bytes moved rise relative to pure FP32; count them honestly in the cost columns.
- **E. FP32 halos.** Everything stays FP64, but the halo planes are converted to FP32 before sending and back after receiving. It changes only the communication volume and one source of error, so it isolates the message effect.

**Check.** One results table covering configurations A to E with, for each: error in k in pcm, maximum and RMS power error, outer and inner iteration counts, time per iteration, time to solution, bytes moved per sweep and halo bytes per exchange. Include the FP64 noise floor from the topic document so differences below it are marked as such.

### Stage 12: profiling, one optimization, 3D decomposition

**Profile first.** Use the phase timers to split runtime into sweeps, halo exchange and reductions for the CPU and GPU runs. Add `perf` on the cluster if it is installed and an Nsight Systems timeline for a GPU run. The largest share is where the optimization goes.

**Then choose one optimization from the evidence.** Overlapping halo exchange with interior computation, sending FP32 halos, or mixed-precision refinement are the candidates in the plan. Implement one, validate that the answer is unchanged (bit-identical for pure overlap, within noise otherwise), and measure before and after with repeats.

**3D Cartesian decomposition.** Replace the slabs with `MPI_Cart_create`, `MPI_Cart_shift` and subarray datatypes for the non-contiguous faces. Check that it gives the same answer as slabs, then compare timings at a fixed rank count. Expect the benefit to show only where slab halos had become a large share of time.

**Gate.** The Mid tier is complete when there is a validated benchmark result, the A to E table, the profile, one measured optimization and the decomposition comparison. Stop adding features here unless you decide, on purpose, to start the Ceiling items.

## Stages 13 and 14: Ceiling items and the write-up

Stage 13 is optional and can be taken one item at a time in any order; stage 14 is not optional, and should be done even if you stop at Simple.

### Stage 13: Ceiling items (optional)

Start these only when stage 12's gate has passed. Each is independent, so doing two of five is a valid outcome.

| Item | What it adds | How to check it | Cost and risk |
| --- | --- | --- | --- |
| Configuration F: FP16 storage, FP32 compute | The bandwidth limit of the study; usually a partial or negative result | Flux normalized into a safe range each iteration; k error measured against FP64; stall level reported | Moderate; GPU only; needs scaling; likely stalls near 1e-3 in the flux |
| Tiled shared-memory kernel | An optimization case study | Same answer as the naive kernel; before-and-after effective bandwidth | Moderate; gain may be small on current GPUs |
| STREAM and a roofline | The evidence behind every bandwidth-bound claim | STREAM triad GB/s next to your sweep's effective GB/s; a plotted roofline | Low; high value for the report |
| PETSc and SLEPc comparison | A library baseline | Same k as your solver to tolerance; time comparison | Moderate; depends on the modules existing on the cluster |
| Performance model for the decomposition | A prediction of the best slab or 3D layout | Model prediction against measured times from stage 12 | Low to moderate |
| Transient case (for example a rod ejection) | Whether errors grow in time | Requires time-dependent diffusion with delayed-neutron precursors | High; a project of its own, so treat it as a later extension |

**Recommended order.** STREAM and the roofline first (cheap and it strengthens everything already written), then F, then the tiled kernel, then the library comparison. Leave the transient case until you have decided whether this is going toward a paper.

### Stage 14: write-up and reproducibility (all tiers)

Do this at the end of every tier, not once at the very end, so that stopping early still leaves a finished piece of work.

**Build.**

- A technology matrix: one row per technology tried (MPI, OpenMP, CUDA, and any library), with what it did, what was measured, and the verdict.
- A report that follows the assignment's 5 to 7 page structure: question, method, validation, experiments, results, bottleneck evidence, optimization, conclusions. Pull results directly from the CSVs with a script so the numbers cannot drift from the data.
- A short EuroHPC scale-up plan that justifies its request with your measured numbers: time per iteration at the largest mesh, scaling efficiency, memory per rank, communication share, and the GPU-versus-CPU gap.
- `REPRODUCE.md` with exact modules, compiler versions, build commands, one command per main figure, and the commit hash.

**Check.** A fresh clone, on a clean directory, reproduces one main figure from `REPRODUCE.md` alone, and the new number matches the old one within the documented noise floor.

**If a paper or preprint is the goal.** The novelty is not confirmed: before claiming anything, do a proper literature search (Google Scholar and the venues named in the project plan), and ask a faculty member whether they would act as a supervisor. Describe only finished, validated work on a CV and link the repository once it exists. Any public post about the project (LinkedIn, press, or similar) should go through the university's Communications team for review before it is published.

## Test table: what each test catches

Put every row below into `tests/` as a script that prints PASS or FAIL, and wire them into `make test` on small meshes, so that you run the whole suite after every change and not only the test for the stage you are in. The tolerances are starting points for FP64; tighten or loosen them once you see the real noise on your cluster, and write any change in `NOTES.md`.

| Test | Stage | What is compared | FP64 tolerance (start) | What a failure points to |
| --- | --- | --- | --- | --- |
| Hello MPI, two nodes | 0 | Ranks and hostnames in the output | Exact | Module, Slurm or launch errors |
| Discrete box k | 1, 3 | Solver k against the exact discrete formula | Iteration tolerance (about 1e-9 relative if converged tightly) | Wrong coupling, boundary sign, loop bounds |
| Convergence order | 1 | k error against the continuous formula for N = 16 to 128 | Error ratio about 4 per doubling | Boundary treatment of the wrong order, indexing |
| Non-cubic box, axes swapped | 1 | k for x and z exchanged together with their sizes | About 1e-10 relative | Swapped strides |
| Dense eigensolver | 3 | k against SciPy on a 4 × 4 × 4 mesh | About 1e-10 | Group coupling, χ, scattering direction |
| GPU against CPU | 5 | k and the flux array | k about 1e-12 relative; flux about 1e-10 | Indexing, ghost cells, a race |
| GPU determinism | 5 | Two identical runs, bit for bit | Exact | Atomics, uninitialized memory |
| Thread consistency | 6 | 1, 2, 4, 8 threads | k about 1e-12; flux about 1e-10 | Data races, missing private variables |
| Rank consistency | 7 | 1, 2, 4, 8 ranks and an uneven split | k about 1e-12; flux about 1e-10 | Halo errors, one exchange per sweep instead of two |
| Symmetry | 10 | Mirrored cells of a symmetric case | About 1e-10 | Material map or indexing error |
| Benchmark reference | 10 | k and assembly powers against the published values | Trend toward the reference on refinement; no fixed tolerance | Inputs, interface coefficient, boundary condition |
| Noise floor | 11 | FP64 across rank and thread counts | Measured spread in pcm | Sets the smallest meaningful precision error |
| Fresh clone | 14 | A main figure regenerated from `REPRODUCE.md` | Within the noise floor | Missing files or undocumented environment |

**Regression habit.** When a test fails after a change, do not debug the new feature first. Revert to the last commit where `make test` passed, apply the change in smaller pieces, and rerun after each. The tagged oracle from stage 1 is always available as ground truth for small cases.

## Experiment protocol and CSV schema

Every run appends exactly one row to a CSV in `results/`, and every plot and table in the report is generated from those CSVs by scripts in the repository. The solver writes raw measurements; errors against a reference are computed afterwards by an analysis script, so a reference can be changed without rerunning anything.

| Column | Unit or type | Notes |
| --- | --- | --- |
| run\_id | text | Unique per run, for example date plus a counter |
| date\_utc | ISO time | When the run started |
| git\_commit | hash | The exact commit; refuse to run on a dirty tree |
| build\_flags\_hash | hash | Hash of `env/build_info.txt` so flag changes are detectable |
| case | text | `box`, `iaea` or another named case |
| precision\_config | A to F | As in the precision study table |
| device | `cpu` or `gpu` |  |
| nodes, mpi\_ranks, omp\_threads | integers | As requested from Slurm |
| node\_name, cpu\_model, gpu\_model | text | Recorded from the node, not typed in |
| nx, ny, nz, groups | integers | Global mesh and number of groups |
| omega, tol\_k, tol\_src | numbers | Solver settings, identical across configurations in a comparison |
| outer\_iters, inner\_sweeps | integers | Totals for the run |
| k\_eff | 16 significant digits | Written with enough digits to recover all bits in FP64 |
| t\_total, t\_per\_outer | s | Timed region only |
| t\_sweep, t\_halo, t\_reduce | s | The phase split from the timers |
| t\_h2d, t\_d2h | s | Host-device copies, GPU runs only |
| bytes\_per\_sweep, halo\_bytes | bytes | Computed from the mesh and the storage type |
| repeat\_idx | integer | 1 to the number of repeats |

Power fields are too large for the CSV. Write the cell powers of selected runs to a binary file named by `run_id` in `results/fields/`, and have the analysis script compute the maximum error, the RMS error and the peaking factor against the FP64 reference field for the same case and mesh.

**Rules for every experiment.**

- **Repeats.** At least 5 per configuration (the plan says 5 to 10), run in the same job allocation when possible, in a randomized order so that a slow node does not bias one configuration.
- **Warm-up.** Discard or flag the first outer iteration's time, and for GPU runs do a warm-up sweep before timing.
- **Pinning and environment.** Pin ranks and threads, record the module list and compiler versions, and run each comparison on the same node type.
- **One variable at a time.** The configuration, the mesh, the rank count and the stopping rule change one at a time.
- **Report the spread.** Plot medians with minimum and maximum, or the interquartile range, and keep outliers in the data with a flag rather than deleting them.
- **Never edit raw rows.** If a run was wrong, add a column such as `valid = 0` with a reason in `NOTES.md`.
- **Predictions first.** The expected outcome is written in `NOTES.md` before the run, as the working rules say.

## Slurm templates

These are starting templates. The module name for OpenMPI and the GPU partition options come from the assignment's examples; the CUDA module name is a placeholder because I do not know your cluster, so confirm all of them with `sinfo` and `module avail` and copy the working lines into `env/modules.sh`. Keep GPU jobs short, since GPUs are shared.

**Pure MPI on CPU nodes**

```bash
#!/bin/bash
#SBATCH --job-name=diff_mpi
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh                     # module load OpenMPI/4.1.5-GCC-12.3.0 (verify)
export OMP_NUM_THREADS=1
srun --cpu-bind=cores ./diff --case box --nx 512 --ny 512 --nz 512 \
     --prec fp64 --repeat 5 --out results/scaling.csv
```

**Hybrid MPI plus OpenMP at a fixed core count**

```bash
#!/bin/bash
#SBATCH --job-name=diff_hybrid
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4               # ranks
#SBATCH --cpus-per-task=8                 # threads per rank, ranks x threads = 32 cores
#SBATCH --time=00:20:00

source env/modules.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close
export OMP_PLACES=cores
srun --cpu-bind=cores ./diff --case box --nx 512 --ny 512 --nz 512 \
     --prec fp64 --repeat 5 --out results/hybrid.csv
```

**One GPU**

```bash
#!/bin/bash
#SBATCH --job-name=diff_gpu
#SBATCH --partition=gpu                   # from the assignment example; verify
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00                   # keep short: shared GPUs

source env/modules.sh
module load CUDA                          # placeholder: check 'module avail CUDA'
nvidia-smi --query-gpu=name,compute_cap --format=csv   # recorded in the log
srun ./diff_gpu --case box --nx 256 --ny 256 --nz 256 \
     --prec fp32 --repeat 5 --out results/gpu.csv
```

**Habits for batch work.**

- Test every script first with a tiny mesh and `--time=00:02:00`, so scheduling mistakes cost minutes, not hours.
- Put the `sbatch` command, the job ID and the commit hash in `NOTES.md` when you submit.
- Check `squeue -u $USER` and `sacct -j <id> --format=JobID,Elapsed,MaxRSS,State` afterwards, and look at the `MaxRSS` column to learn your real memory use before scaling up.
- A job that is silently killed for exceeding memory or time usually leaves nothing in the output file; always read the `State` column in `sacct`.

## Failure modes and how to spot them

Most problems in this project show up as one of a dozen recognizable symptoms. Find the symptom, run the confirming check, and fix one thing at a time.

| Symptom | Likely cause | How to confirm | Stage |
| --- | --- | --- | --- |
| k wrong by a few percent but converges smoothly | Ghost-cell sign or boundary term wrong | Compare with the exact discrete box formula | 1 |
| k correct on a cube, wrong on a non-cubic box | Swapped strides or loop bounds | Run the axis-swap test | 1 |
| Results change in the fourth digit with rank count | Halo exchanged once per sweep instead of once per color | Count exchanges; compare 1 and 2 ranks | 7 |
| Heterogeneous k off, uniform box correct | Arithmetic mean at material interfaces | Switch to the harmonic mean and rerun | 10 |
| k right, power shape wrong | Material map or axial layer off by one | Mirror-symmetry test; plot a slice of the map | 10 |
| FP32 run never stops | Tolerance below the FP32 resolution floor | Look at the log of changes per iteration for a plateau | 4 |
| NaN or infinity after a few iterations | Flux not normalized, FP16 overflow, uninitialized memory | `compute-sanitizer --tool initcheck`; scan the flux for NaN each phase | 5, 13 |
| GPU slower than CPU | Per-iteration copies, tiny mesh, uncoalesced access | Nsight Systems timeline; effective bandwidth of the sweep | 5 |
| Speedup flat beyond a few threads | Memory bandwidth saturated, or serial first touch | Compare with STREAM; initialize in a parallel loop | 6 |
| Two identical runs differ in the last bits | Atomic or thread-order reduction | Run twice and compare bits; fix the reduction order | 5, 6 |
| Job hangs | Blocking sends on all ranks, or more ranks than planes | Use `MPI_Sendrecv`; test with 2 ranks first | 7 |
| Efficiency collapses on two nodes | Network halo cost with thin slabs | Halo share of runtime from the timers | 9 |
| Hybrid slower than pure MPI | Threads unpinned or oversubscribed | Check `OMP_PROC_BIND`, `--cpus-per-task`, `top` on the node | 9 |
| FP32 and FP64 differ by almost nothing | A `double` slipped into the FP32 build | Build with `-Wdouble-promotion`; check bytes moved per sweep halve | 4 |

**A general debugging order.** First, does the smallest case still pass its stage check? Second, does it pass on one rank and one thread? Third, does the unit test of the new code pass in FP64? Only then look at performance. Correctness bugs that appear at scale are almost always bugs that a small case with a different shape (non-cubic, uneven slabs, odd rank counts) would have caught, so make those shapes a permanent part of `make test`.

## Done criteria and open questions

Each tier has a precise finish line, so you always know whether you are done or only tired.

| Tier | Finished when | Stages | What you can honestly say afterwards |
| --- | --- | --- | --- |
| Simple | A validated FP64 solver on a homogeneous core runs on CPU with MPI and OpenMP and on one GPU; FP32 error in pcm is measured; scaling plots exist; stage 14 write-up done | 0 to 9, and 14 | "I built and validated a hybrid CPU/GPU diffusion solver and measured how precision and parallel layout affect cost" |
| Mid | Also: the IAEA benchmark validated against its reference, configurations A to E tabulated with cost, a profile, one measured optimization, and a decomposition comparison | 10 to 12, and 14 again | "I measured the accuracy cost of reduced precision on a standard reactor benchmark" |
| Ceiling | Any of the Stage 13 items completed and written up | 13, and 14 again | Depends on which items; a preprint needs the literature check and a supervisor |

Stop at any tier boundary with a finished, reproducible piece of work. The write-up in stage 14 is what turns the code into something you can show, so do it at each boundary and not only at the end.

**Questions to settle before or during the first stages.**

- [ ] Do you still have GPU access outside the six-person group, and on which partition and GPU model? This decides whether stage 5 can use real hardware.
- [ ] What are the cluster's partitions, node counts and time limits (`sinfo`)? Grid sizes in the experiments depend on them.
- [ ] Which modules exist: CUDA, OpenMPI, PETSc and SLEPc (`module avail`)?
- [ ] Does this solo build replace the class project, sit beside it, or stand alone? If it counts for the course, check what the instructor allows for solo work.
- [ ] Where will you get the IAEA 3D PWR specification, and who can review your setup of it?
- [ ] If a paper or preprint is a goal: who could supervise, and which venue and deadline are you aiming at? Do the literature search first.

**A sensible first week.** Stage 0 in full, learning-path exercises 1 to 4 from the CUDA document, and the first three chapters of the reading in the topic document. By the end of it you will know whether the cluster, the GPU and the physics behave as the plan assumes.
