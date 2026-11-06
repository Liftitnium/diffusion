#!/bin/bash -l
# Stage 3 gate on the cluster: the full make test suite (one- and two-group box
# tests, timing CSV check, oracle regression) plus the SciPy eigensolver check,
# which needs the SciPy-bundle module. Serial FP64 build with the module's GCC.
#SBATCH --job-name=s3_tests
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=slurm/logs/%x_%j.out

source env/modules.sh
module load SciPy-bundle/2023.07-gfbf-2023a
module list 2>&1
python3 -c "import scipy, numpy; print('scipy', scipy.__version__, 'numpy', numpy.__version__)"
rm -rf build/oracle
make test
