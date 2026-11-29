# Handoff: precision-aware neutron diffusion solver

Written 2026-11-29 for a new assistant session. Read this file, then `docs/BUILD.md` (the stage-by-stage spec), then the end of `NOTES.md` (the dated log of predictions and results), before doing anything.

## The project in one paragraph

A solo research and learning project by Raji, the repository owner: a 3D multigroup neutron diffusion k-eff solver (power iteration, red-black Gauss–Seidel on a 7-point stencil), built in stages as serial C, OpenMP, MPI with 1D slabs, CUDA, and MPI + CUDA. It measures how much floating-point precision k-eff and the power shape need. The specs are in `docs/`: `BUILD.md` (stages, checks, test table, CSV schema, Slurm templates), `TOPIC.md` (physics, precision configurations A–F, formulas), and `CUDA.md`. Raji is fluent in C and new to CUDA, and teaching matters as much as the code.

## Where we are

- **Stages 0–8 have passed and are tagged** (`stage-0-pass` … `stage-8-pass`).
- **Stage 9 (scaling runs, the last experiments of the Simple tier) is written but has NOT been run.**
  - Its three jobs, its analysis script and its predictions are committed and pushed at `dae4604`.
  - No `results/stage9_*.csv` exists yet.
- **After stage 9 comes stage 14**, the Simple-tier write-up (see "What remains" below).
- **The working tree is clean** and in sync with `origin/main`.
- **Raji's goal:** finish the Simple tier (stage 9 + stage 14) within a few days.

## Rules Raji set for every session (follow them exactly)

- **Gates, not dates.** A stage is done only when its check in `docs/BUILD.md` passes. Never start the next stage until Raji says the gate passed. Do only the stage(s) the prompt names; park other ideas in `BACKLOG.md`.
- **The oracle.** The serial FP64 solver tagged `stage-1-pass` is the oracle. Change it only to fix a proven bug, and say so explicitly. `tests/compare_oracle.sh` builds it from the tag and compares.
- **Commits.** One logical change per commit, with a message saying what and why. Never commit build products, CSVs of failed runs, or large binaries. End commit messages with a `Co-Authored-By` line for the assistant.
- **Evidence, not claims.** Run the tests and show their output and numbers. Never say something passes without having run it in this session. Say plainly when something is a guess.
- **Failing tests.** If a test fails, diagnose the cause. Never loosen a tolerance, delete a test or special-case the input to make it pass. Propose any tolerance change to Raji with the reason.
- **Predictions first.** Write the expected outcome of every experiment into `NOTES.md` (and commit it) *before* running, then record the result and anything surprising afterwards.
- **Stage-end report.** After each stage give:
  - what was built;
  - what was run, with the actual numbers;
  - what is unverified or approximate;
  - a short walkthrough of every new file (2–3 sentences each);
  - 5 questions Raji should be able to answer;
  - a proposed git tag on the commit whose code ran (Raji creates the tag);
  - the suggested next prompt.
- **Numerics.**
  - Precision is chosen only in `src/precision.h` (`real`, `store_t`, `accum_t`, `R(x)`). No bare `double`, `float` or floating literals in solver code.
  - Reductions use `accum_t`, with no atomics.
  - Never `-ffast-math` or `--use_fast_math`.
  - FMA contraction is pinned off: `-ffp-contract=off` for C, `--fmad=false` for nvcc. Both are Raji's decisions.
- **Environment.**
  - Inspect before assuming.
  - Never submit Slurm jobs, install software or change system settings yourself. Raji runs every cluster command.
  - Keep meshes small (up to about 128³) unless told otherwise.
  - No new dependencies without asking.
- **Org notes (IE).** Formal tone. Any external publication about the project goes to IE's Communications team for review.
- **Raji's preferences.** Direct and concise answers, no tables, targeted edits.

## How a session actually works

- **Raji runs the commands.** The assistant edits code on the Mac, commits and pushes. Raji pulls on the cluster, submits jobs, and pastes or shows the output. The assistant can read Raji's terminal tab (`read_terminal`) but cannot type into it.
- **Give exact commands.** Always start cluster commands with `cd ~/diffusion`: a fresh login lands in `~`. Raji sometimes runs a cluster command on the Mac by mistake (via `!` or the wrong tab), so say which tab each command is for.
- **Logging in:** `ssh -J hpcb05@ssh.iesci.tech hpcb05@10.205.20.10` (two passwords; login node `rust`). The SSH session drops often.
- **Copying results.** Copy CSVs from the cluster in a **Mac** tab:
  `scp -J hpcb05@ssh.iesci.tech 'hpcb05@10.205.20.10:~/diffusion/results/<file>.csv' ~/code/diffusion/results/`
  Commit them on the Mac. Then remove the cluster copy **only if git does not track it** and it matches; deleting a tracked file made the tree dirty and the CSV writer refused to run in stage 6. Safe form:
  `cd ~/diffusion && git fetch -q && f=results/X.csv; [ -e $f ] && ! git ls-files --error-unmatch $f >/dev/null 2>&1 && git show origin/main:$f | cmp -s - $f && rm $f; git pull`
- **Clean tree required.** `--out` refuses to write a CSV from a dirty tree; `--allow-dirty 1` is only for `make test`.
- **Read logs only when finished.** Slurm logs are buffered: read one only after `sacct` says COMPLETED. Use `sacct -j <id> --format=JobID,State,Elapsed,ExitCode`.
- **Exit codes from `diff`:** 0 = converged, 3 = iteration cap hit (expected for the fixed-outer-count timing runs), 2 = refused (bad arguments, dirty tree, more ranks than k-planes).

## Machines and environment (all verified)

- **Mac:** `~/code/diffusion`, private GitHub repo `Liftitnium/diffusion`.
  - Apple clang; OpenMP via Homebrew `libomp`, already installed.
  - No MPI and no CUDA locally. For syntax checks use the stub `tools/stubs/mpi.h` (`gcc -fsyntax-only -DUSE_MPI -Itools/stubs ...`); for CUDA, `clang++ -x cuda -nocudainc` plus a stub header (recreate it when needed).
  - `python3` currently resolves to the Xcode Python, which has scipy.
- **Cluster (iesci):**
  - Clone at `~/diffusion`, pulled through a read-only deploy key.
  - Nodes: haskell (2× AMD EPYC 9755, 2 sockets / 2 NUMA, 2× RTX 6000 Ada cc 8.9), julia (RTX PRO 6000 Blackwell cc 12.0) and fortran (newer node). Partitions cpu, gpu, interactive.
  - EESSI 2023.06 software. `source env/modules.sh` loads OpenMPI/4.1.5-GCC-12.3.0; for Python, load `SciPy-bundle/2023.07-gfbf-2023a`.
- **QOS `student`:** at most **64 CPUs** (hardware threads, i.e. 32 cores) and **1 GPU** per user. Jobs above that wait (QOSMaxGRESPerUser / QOSMaxCpuPerUserLimit).
- **CUDA lives only inside an Apptainer container.**
  - `env/modules_gpu.sh` loads hpc-course-cuda/12.8.1 and gives the `cuda-exec` wrapper. It works on GPU nodes only.
  - Inside the container: nvcc 12.8.93, gcc 13.3, make. No git, python or MPI.
  - `make` runs outside the container; GPU builds prefix `cuda-exec` to compile, link and run.
  - The MPI+GPU build (`make MPI=1 GPU=1`) compiles `gpu.cu` in the container, then links with the host `mpicc` against `libcudart_static.a` copied out of it. It runs natively under `srun`; the driver is found through EESSI host_injections.
- **MPI network (finding from the latency investigation):**
  - Within a node: microseconds (shared memory), whatever the placement.
  - Between nodes: about 300 µs latency and about 35 MB/s. OpenMPI falls back to the `ob1`/TCP transport because UCX fails to start (`UCX_TLS=tcp,sm,self` is set).
  - The planned probe of whether another network interface is faster is built into `slurm/stage9_node2.sbatch`.

## Build and test commands

- **Builds:**
  - `make` (FP64 serial; config A)
  - `make PREC=fp32` (config C)
  - `make PREC=fp32 ACC=real` (config B)
  - `make OMP=1`, `make MPI=1`, `make MPI=1 OMP=1`, `make GPU=1`, `make MPI=1 GPU=1`

  Each writes to its own `build/<prec>[-accreal][-mpi][-omp][-gpu]/` folder and records the compile lines in `env/build_info.txt`.
- **`make test`:** box tests, timing-CSV check, SciPy eigenvalue check, and oracle regression in FP64. With `OMP=1` it also runs `test_omp`; with `GPU=1` use `make GPU=1 test-gpu`. MPI tests run through `srun` inside the jobs (`test_mpi`, `test_gpu_mpi`).
- **Driver options:** `--n/--nx/--ny/--nz --lx/--ly/--lz`, group lists `--D --sigr --nusigf --chi --sigs`, `--omega --inner --max-outer --tol-k --tol-src --repeat --out --device cpu|gpu --allow-dirty 1`.

## Key results so far (details in NOTES.md)

- **Validation:** k matches the exact discrete formula to about 1e-12–1e-10 (1 and 2 groups) and SciPy to about 5e-13. The convergence order ratio is 3.998–4.000. The oracle comparison is bit-identical across serial, 1 thread, 1 rank and 1 GPU.
- **Stage 4 precision** (100 cm cube, tol_k 1e-6; plot `figures/stage4_pcm.svg`):
  - FP32 with FP64 sums: under 1 pcm up to 256³.
  - FP32 with float sums: −60 pcm at 256³.
  - The default stopping rule itself leaves −57 pcm, so the stopping rule dominates the error.
  - Stops where dk is exactly 0 are flagged (`stalled_stop`).
- **Stage 5 GPU:**
  - The GPU wins from 32³: 2× there, 45× at 128³, and about 58× (FP64) and 77× (FP32) at 256³ against one CPU core.
  - The sweep reaches 52–85% of copy bandwidth; GPU runs are deterministic.
- **Stage 6 OpenMP** (plot `figures/stage6_speedup.svg`): 12.5× at 32 threads on 128³; 256³ scales irregularly.
- **Stage 7 MPI:** 1–8 ranks match serial to 5e-14; uneven slabs work; 8 ranks on nz=7 stops with a clear error.
- **Stage 8 MPI+GPU** (2 ranks sharing one GPU, correctness only): matches the single GPU to 1.4e-15. The staged halo takes 56–67% of the time.

## What remains, in order

1. **Run stage 9.** On the cluster:
   `cd ~/diffusion && git pull && git status --short && sbatch slurm/stage9_node1.sbatch && sbatch slurm/stage9_node2.sbatch && sbatch slurm/stage9_gpu.sbatch`
   - They run one after another (quota) and take about an hour plus queue time.
   - Then check them: `sacct -X -u $USER -S today --name=s9_node1,s9_node2,s9_gpu --format=JobID,JobName,NodeList,State,Elapsed,ExitCode`, and grep the logs (`slurm/logs/s9_*.out`) for `exit=|FAIL|interface|ping-pong`.
   - Copy `results/stage9_*.csv` to the Mac, run `python3 analysis/stage9.py`, and commit the CSVs and `figures/stage9_*.svg`.
   - Compare the results with the predictions already in NOTES.md (2026-11-24 section) and write up results and surprises. Then give the stage-end report with the tag proposal `stage-9-pass` on the commit that ran.
   - Gate (BUILD.md): plots generated by a script with error bars, and `REPRODUCE.md` regenerates one of them. The stage 9 section of `REPRODUCE.md` is already written.
2. **Stage 14: the Simple-tier write-up.** From BUILD.md:
   - a technology matrix (MPI, OpenMP, CUDA: what each did, what was measured, verdict);
   - a 5–7 page report (question, method, validation, experiments, results, bottleneck evidence, optimization, conclusions) with numbers pulled from the CSVs by a script;
   - a short EuroHPC scale-up plan justified by the measured numbers;
   - a full `REPRODUCE.md` (modules, compiler versions, build commands, one command per main figure, commit hash);
   - check: a fresh clone reproduces one main figure from `REPRODUCE.md` alone.
3. **Open items parked in BACKLOG.md** (not part of the Simple tier):
   - a fixed-iteration precision comparison;
   - the julia cross-GPU bit check;
   - the reduction kernel's 64-bit index divisions;
   - mapping the OpenMP scaling against the CPU's chiplets;
   - merging the ghost-face parallel regions.

## Things that went wrong before (avoid repeating)

- Cleanup commands that deleted tracked files, which made the tree dirty (see the safe form above).
- Assuming `nvcc` was on the PATH: CUDA is container-only.
- Underestimating serial-sum rounding: comparisons against long serial sums differ by about sqrt(n)·u (about 1e-13 at 128³), which is not a bug.
- Treating the GPU nodes as freely available: one GPU per user, and nodes are often busy.
- Reading a log before the job finished.
