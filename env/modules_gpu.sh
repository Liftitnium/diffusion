# GPU builds and jobs (stage 5): the CPU modules plus the course CUDA container.
# hpc-course-cuda/12.8.1 is an Apptainer image (nvidia/cuda:12.8.1-devel-ubuntu24.04)
# reached through the cuda-exec wrapper, on GPU nodes only. Probe job 28190 on
# haskell (2026-11-10): inside it nvcc 12.8.93, gcc 13.3.0, g++, make and
# /usr/local/cuda/lib64/libcudart.so.12; no git, no python3, no /cvmfs. So make
# and Python run outside the container and Makefile prefixes GPU builds with it.
source env/modules.sh
module load Python/3.11.3-GCCcore-12.3.0   # for tests/check_timing_csv.py on the GPU node
module load hpc-course-cuda/12.8.1
