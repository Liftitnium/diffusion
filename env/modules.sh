# Cluster modules (iesci 'rust' login node, verified 2026-10-21 with module avail).
# Load the module's mpicc explicitly: a bare `which mpicc` finds the system /usr/bin/mpicc.
module purge
module load OpenMPI/4.1.5-GCC-12.3.0
# Later stages, not yet tested on this cluster:
#   stage 3: module load SciPy-bundle/2023.07-gfbf-2023a (loaded in slurm/stage3_tests.sbatch)
#   stage 5: module load hpc-course-cuda/12.8.1
