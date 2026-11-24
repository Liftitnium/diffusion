# REPRODUCE

Placeholder until stage 14. Local build: `make` (fp64), `make PREC=fp32`, `make test`.
Exact compiler lines of the last build are in `env/build_info.txt`.

## Stage 9 figures (scaling)

Regenerate the plots from the committed CSVs, on any machine with Python 3 (standard library only):

    python3 analysis/stage9.py

This reads `results/stage9_*.csv` and writes `figures/stage9_strong.svg`, `figures/stage9_efficiency.svg` and `figures/stage9_hybrid.svg`, and prints every number behind them.

Rerun the measurements on the iesci cluster (login node rust), from a clean checkout of the commit recorded in the CSVs' `git_commit` column:

    cd ~/diffusion && git checkout <commit>
    sbatch slurm/stage9_node1.sbatch     # one node: strong, weak, ranks x threads, 256^3 CPU
    sbatch slurm/stage9_node2.sbatch     # two nodes: network probe, strong, weak
    sbatch slurm/stage9_gpu.sbatch       # one GPU: 128^3 and 256^3

Modules: `source env/modules.sh` (OpenMPI/4.1.5-GCC-12.3.0, EESSI 2023.06) and, for the GPU job, `env/modules_gpu.sh` (hpc-course-cuda/12.8.1, an Apptainer container with nvcc 12.8.93 and gcc 13.3). Each build writes its exact compile lines and compiler versions to `env/build_info.txt`. Each job appends to its CSVs, so move old ones aside before a rerun.
