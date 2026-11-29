# REPRODUCE

This file lists the exact steps to reproduce every main figure and table in
`docs/REPORT.md` from a fresh clone of the repository. Run the analysis
scripts on any machine with Python 3 (standard library only) to regenerate
figures from the committed CSVs. Run the Slurm jobs on the iesci cluster to
regenerate the CSVs themselves.

## Commit

The CSVs for all Simple-tier stages were produced at the commit recorded in
each CSV's `git_commit` column:

- Stages 4–8: `dae4604` (see individual CSV headers)
- Stage 9 (scaling): `dae4604` (jobs 37428, 37429, 37430; 2026-11-24)
- Report and analysis: `7801386` (Simple-tier stage 14 write-up)

Tag `stage-9-pass` is at `7801386`.

## Environment

### Mac (local syntax checks only; no MPI or CUDA)

Compiler: Apple clang 21.0.0 (clang-2100.1.1.101), arm64-apple-darwin.
Python: system Python 3 (`/usr/bin/python3`), which includes scipy.

```bash
make                   # FP64 serial (config A)
make PREC=fp32         # FP32 compute, FP64 accum (config C)
make PREC=fp32 ACC=real  # FP32 throughout (config B)
make test              # box tests, timing-CSV check, SciPy eigenvalue, oracle regression
```

### iesci cluster

Login node: `rust`. SSH: `ssh -J hpcb05@ssh.iesci.tech hpcb05@10.205.20.10`

```bash
source env/modules.sh       # OpenMPI/4.1.5-GCC-12.3.0 (EESSI 2023.06, GCC 12.3.0)
```

For GPU builds and jobs, also:

```bash
source env/modules_gpu.sh   # adds hpc-course-cuda/12.8.1 (Apptainer container)
                            # inside: nvcc 12.8.93, gcc 13.3.0
```

For analysis on the cluster:

```bash
module load SciPy-bundle/2023.07-gfbf-2023a   # Python/3.11.3, scipy
```

### Build variants (cluster)

Each build writes its exact compile lines and compiler versions to
`env/build_info.txt`.

```bash
make                        # FP64 serial
make OMP=1                  # FP64 + OpenMP
make MPI=1                  # FP64 + MPI
make MPI=1 OMP=1            # FP64 + MPI + OpenMP  (used in stage 9)
make GPU=1                  # FP64 GPU  (uses cuda-exec wrapper)
make MPI=1 GPU=1            # FP64 MPI+GPU
make PREC=fp32              # FP32 compute, FP64 accum (config C)
make PREC=fp32 ACC=real     # FP32 throughout (config B)
```

## Regenerate figures from committed CSVs

All commands run from the repository root on any machine with Python 3.
No network access, no cluster, no CUDA required.

**Figure 1 — precision error in pcm (figures/stage4_pcm.svg)**

```bash
python3 analysis/stage4_pcm.py
```

Reads `results/stage4_A.csv`, `stage4_Aref.csv`, `stage4_B.csv`,
`stage4_C.csv`. Writes `figures/stage4_pcm.svg`.

**Figure 2 — GPU speedup vs 1 CPU core (figures/stage5_timing.svg)**

```bash
python3 analysis/stage5_timing.py
```

Reads `results/stage5.csv`. Writes `figures/stage5_timing.svg`.

**Figure 3 — OpenMP speedup (figures/stage6_speedup.svg)**

```bash
python3 analysis/stage6_speedup.py
```

Reads `results/stage6.csv`. Writes `figures/stage6_speedup.svg`.

**Figures 4–6 — MPI scaling, efficiency, hybrid (figures/stage9_*.svg)**

```bash
python3 analysis/stage9.py
```

Reads `results/stage9_*.csv`. Writes `figures/stage9_strong.svg`,
`figures/stage9_efficiency.svg`, `figures/stage9_hybrid.svg`, and prints
every number cited in `docs/REPORT.md` sections 5.4–5.8.

**All report numbers**

```bash
python3 analysis/stage14_numbers.py
```

Reads all stage 4–9 CSVs. Prints every labeled number from `docs/REPORT.md`.

## Rerun measurements on the cluster

From a clean checkout of the commit in the CSV's `git_commit` column:

```bash
cd ~/diffusion
git checkout dae4604
git status --short          # must be empty; solver refuses to run on a dirty tree
source env/modules.sh
```

**Stage 4 (precision):** run via the stage 4 Slurm job or interactively with:

```bash
make PREC=fp32 ACC=real && make PREC=fp32
./build/fp32real/diff --case box --nx 256 --ny 256 --nz 256 --repeat 5 \
  --out results/stage4_B.csv
./build/fp32/diff --case box --nx 256 --ny 256 --nz 256 --repeat 5 \
  --out results/stage4_C.csv
```

**Stage 9 (scaling, one node, two nodes, GPU):**

```bash
sbatch slurm/stage9_node1.sbatch    # strong, weak, hybrid, 256^3 CPU (haskell)
sbatch slurm/stage9_node2.sbatch    # two-node strong, weak (fortran + haskell)
sbatch slurm/stage9_gpu.sbatch      # GPU 128^3 and 256^3 (haskell)
```

Each job appends to its CSVs. Move old CSVs aside before rerunning.
Check job completion: `sacct -j <id> --format=JobID,State,Elapsed,ExitCode`

Copy CSVs to Mac after completion (from Mac terminal):

```bash
scp -J hpcb05@ssh.iesci.tech \
  'hpcb05@10.205.20.10:~/diffusion/results/stage9_*.csv' \
  ~/code/diffusion/results/
```

## Noise floor

Repeat-to-repeat variation in `t_per_outer` is under 5% for CPU runs and
under 1% for GPU runs (5 repeats each). Numbers in `docs/REPORT.md` are
medians; figures show min–max bars. A reproduced figure is consistent if
each median falls within the original min–max range.
