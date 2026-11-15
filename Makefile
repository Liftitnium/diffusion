# make [PREC=fp64|fp32] [ACC=real] [MPI=1] [OMP=1 | GPU=1]   |   make test   |   make clean
# PREC=fp32 is configuration C (FP32 arithmetic, FP64 reductions);
# PREC=fp32 ACC=real is configuration B (FP32 reductions too).
# Same optimization flags for every precision; never -ffast-math.
# -ffp-contract=off: no fused multiply-add unless the source asks for one, so
# clang and GCC round the same expressions the same way.
PREC ?= fp64
ACC  ?= double
MPI  ?= 0
OMP  ?= 0
GPU  ?= 0

# GPU=1: the CUDA toolkit on this cluster exists only inside the course
# Apptainer container (module hpc-course-cuda, wrapper cuda-exec, GPU nodes
# only). make itself runs outside, so git still stamps the build; every compile,
# link and run of a GPU build goes through cuda-exec and uses the container's
# gcc 13.3 and nvcc 12.8 (the CPU builds keep the EESSI GCC 12.3).
CUDA_RUN  = $(if $(filter 1,$(GPU)),cuda-exec )
CC_SERIAL = $(CUDA_RUN)gcc
CC_MPI    = mpicc
CC        = $(if $(filter 1,$(MPI)),$(CC_MPI),$(CC_SERIAL))

CFLAGS  = -std=c11 -O2 -ffp-contract=off -Wall -Wextra -I$(BUILD)
LDLIBS  = -lm
# Warnings only, not optimization: they show any place a double sneaks into FP32.
ifeq ($(PREC),fp32)
CFLAGS += -DUSE_FP32 -Wdouble-promotion -Wconversion
endif
ifeq ($(ACC),real)
CFLAGS += -DACC_IS_REAL
endif
ifeq ($(MPI),1)
CFLAGS += -DUSE_MPI
endif
ifeq ($(GPU),1)
CFLAGS += -DUSE_CUDA
endif
# OpenMP (stage 6): GCC on the cluster; on macOS, Apple clang with Homebrew's
# libomp (already installed, not a new dependency).
ifeq ($(OMP),1)
ifeq ($(shell uname -s),Darwin)
LIBOMP  = /opt/homebrew/opt/libomp
CFLAGS += -Xpreprocessor -fopenmp -I$(LIBOMP)/include
LDLIBS += -L$(LIBOMP)/lib -lomp
else
CFLAGS += -fopenmp
endif
endif

# CUDA (GPU=1). sm_89: RTX 6000 Ada on haskell; sm_120: RTX PRO 6000 Blackwell
# on julia. --fmad=false matches -ffp-contract=off on the CPU, so a GPU sweep
# rounds like the CPU sweep. Never --use_fast_math. nvcc gets the same precision
# -D flags as the C code; the runtime library is linked with rpath to its path
# inside the container, so the binaries run with cuda-exec and nothing else.
NVCC      = $(CUDA_RUN)nvcc
CUDA_ARCH = -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
NVFLAGS   = -std=c++17 -O2 --fmad=false $(CUDA_ARCH) -I$(BUILD) \
            $(filter -DUSE_FP32 -DACC_IS_REAL,$(CFLAGS)) \
            -Xcompiler -O2,-ffp-contract=off,-Wall,-Wextra
CUDA_HOME = /usr/local/cuda
GPU_LIBS  = -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lstdc++
# MPI=1 GPU=1 (stage 8): the container has no MPI, so the host mpicc links
# instead, against the static CUDA runtime copied out of the container; the
# binary then runs natively under srun and needs only the host's GPU driver.
CUDART_A  = $(BUILD)/libcudart_static.a
ifeq ($(MPI)$(GPU),11)
GPU_LIBS  = $(CUDART_A) -ldl -lpthread -lrt -lstdc++
endif

BUILD    = build/$(PREC)$(if $(filter real,$(ACC)),-accreal,)$(if $(filter 1,$(MPI)),-mpi,)$(if $(filter 1,$(OMP)),-omp,)$(if $(filter 1,$(GPU)),-gpu,)
HEADERS  = $(wildcard src/*.h)
CORE     = src/grid.c src/problem.c src/solver.c src/timers.c src/comm.c
BUILD_ID = $(BUILD)/build_id.h
HELLO    = $(BUILD)/hello
DIFF     = $(BUILD)/diff
TEST_BOX = $(BUILD)/test_box
GPU_OBJ  = $(BUILD)/gpu.o
TEST_GPU = $(BUILD)/test_gpu
TEST_OMP = $(BUILD)/test_omp
TEST_MPI = $(BUILD)/test_mpi
TEST_GPU_MPI = $(BUILD)/test_gpu_mpi
PINGPONG = $(BUILD)/mpi_pingpong
# The GPU object and libraries, or nothing, without changing CPU compile lines.
WITH_GPU = $(if $(filter 1,$(GPU)), $(GPU_OBJ))
GPU_LINK = $(if $(filter 1,$(GPU)), $(GPU_LIBS))

# Each command is defined once, so build_info.txt records exactly what ran.
CMD_HELLO    = $(CC) $(CFLAGS) src/hello.c -o $(HELLO)
CMD_DIFF     = $(CC) $(CFLAGS) src/main.c $(CORE)$(WITH_GPU) -o $(DIFF) $(LDLIBS)$(GPU_LINK)
CMD_TEST_OMP = $(CC_SERIAL) $(filter-out -DUSE_MPI,$(CFLAGS)) tests/test_omp.c $(CORE) -o $(TEST_OMP) $(LDLIBS)
CMD_TEST_MPI = $(CC) $(CFLAGS) tests/test_mpi.c $(CORE) -o $(TEST_MPI) $(LDLIBS)
CMD_PINGPONG = $(CC) $(CFLAGS) tests/mpi_pingpong.c -o $(PINGPONG)
CMD_TEST_GPU_MPI = $(CC) $(CFLAGS) tests/test_gpu_mpi.c $(CORE) $(GPU_OBJ) -o $(TEST_GPU_MPI) $(LDLIBS) $(GPU_LIBS)
CMD_GPU_OBJ  = $(NVCC) $(NVFLAGS) -c src/gpu.cu -o $(GPU_OBJ)
CMD_TEST_GPU = $(CC_SERIAL) $(filter-out -DUSE_MPI,$(CFLAGS)) tests/test_gpu.c $(CORE) $(GPU_OBJ) -o $(TEST_GPU) $(LDLIBS) $(GPU_LIBS)
# test_box never calls MPI_Init, so it is always a serial build (no MPI_Wtime).
CMD_TEST_BOX = $(CC_SERIAL) $(filter-out -DUSE_MPI,$(CFLAGS)) tests/test_box.c $(CORE) -o $(TEST_BOX) $(LDLIBS)

all: $(HELLO) $(DIFF) $(TEST_BOX) $(if $(filter 1,$(GPU)),$(TEST_GPU)) $(if $(filter 1,$(OMP)),$(TEST_OMP)) $(if $(filter 1,$(MPI)),$(TEST_MPI) $(PINGPONG)) $(if $(filter 11,$(MPI)$(GPU)),$(TEST_GPU_MPI)) env/build_info.txt

$(BUILD):
	mkdir -p $(BUILD)

$(HELLO): src/hello.c src/precision.h | $(BUILD)
	$(CMD_HELLO)

$(DIFF): src/main.c $(CORE) $(HEADERS) $(BUILD_ID)$(WITH_GPU) $(if $(filter 11,$(MPI)$(GPU)),$(CUDART_A)) | $(BUILD)
	$(CMD_DIFF)

$(CUDART_A): | $(BUILD)
	cuda-exec cp $(CUDA_HOME)/lib64/libcudart_static.a $@

$(TEST_GPU_MPI): tests/test_gpu_mpi.c $(CORE) $(HEADERS) $(GPU_OBJ) $(CUDART_A) | $(BUILD)
	$(CMD_TEST_GPU_MPI)

$(GPU_OBJ): src/gpu.cu $(HEADERS) | $(BUILD)
	$(CMD_GPU_OBJ)

$(PINGPONG): tests/mpi_pingpong.c | $(BUILD)
	$(CMD_PINGPONG)

$(TEST_MPI): tests/test_mpi.c $(CORE) $(HEADERS) | $(BUILD)
	$(CMD_TEST_MPI)

$(TEST_OMP): tests/test_omp.c $(CORE) $(HEADERS) | $(BUILD)
	$(CMD_TEST_OMP)

$(TEST_GPU): tests/test_gpu.c $(CORE) $(HEADERS) $(GPU_OBJ) $(if $(filter 11,$(MPI)$(GPU)),$(CUDART_A)) | $(BUILD)
	$(CMD_TEST_GPU)

# Commit, dirty flag and a hash of the compile line plus compiler version, baked
# into the binary for the CSV. Rewritten only when it changes, so it triggers a
# rebuild only when one of those changes. The flags hash leaves out the date and
# commit on purpose: it should change when the flags or compiler change, not daily.
$(BUILD_ID): FORCE | $(BUILD)
	@commit=$$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown); \
	 if git diff --quiet HEAD -- 2>/dev/null; then dirty=0; else dirty=1; fi; \
	 flags=$$( { echo '$(CMD_DIFF)'; $(CC) --version; \
	             $(if $(filter 1,$(GPU)),echo '$(CMD_GPU_OBJ)'; $(NVCC) --version;) } | cksum | cut -d' ' -f1); \
	 printf '#define GIT_COMMIT "%s"\n#define GIT_DIRTY %s\n#define BUILD_FLAGS_HASH "%s"\n' \
	        "$$commit" "$$dirty" "$$flags" > $@.tmp; \
	 if cmp -s $@.tmp $@; then rm $@.tmp; else mv $@.tmp $@; fi

$(TEST_BOX): tests/test_box.c $(CORE) $(HEADERS) | $(BUILD)
	$(CMD_TEST_BOX)

# Recorded on every build so a result can be traced to its exact compiler lines.
.PHONY: env/build_info.txt
env/build_info.txt: $(HELLO) $(DIFF) $(TEST_BOX) $(if $(filter 1,$(GPU)),$(TEST_GPU)) $(if $(filter 1,$(OMP)),$(TEST_OMP)) $(if $(filter 1,$(MPI)),$(TEST_MPI)) $(if $(filter 11,$(MPI)$(GPU)),$(TEST_GPU_MPI))
	@mkdir -p env
	@{ echo "date_utc: $$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	   echo "git_commit: $$(git rev-parse --short HEAD)$$(git diff --quiet HEAD || echo '-dirty')"; \
	   echo "PREC=$(PREC) ACC=$(ACC) MPI=$(MPI) OMP=$(OMP) GPU=$(GPU)"; \
	   echo "OMP_NUM_THREADS=$$OMP_NUM_THREADS OMP_PROC_BIND=$$OMP_PROC_BIND OMP_PLACES=$$OMP_PLACES"; \
	   sed -n 's/#define BUILD_FLAGS_HASH "\(.*\)"/build_flags_hash: \1/p' $(BUILD_ID); \
	   echo "compile lines:"; \
	   echo "  $(CMD_HELLO)"; echo "  $(CMD_DIFF)"; echo "  $(CMD_TEST_BOX)"; \
	   $(if $(filter 1,$(GPU)),echo "  $(CMD_GPU_OBJ)"; echo "  $(CMD_TEST_GPU)";) \
	   $(if $(filter 1,$(OMP)),echo "  $(CMD_TEST_OMP)";) \
	   $(if $(filter 1,$(MPI)),echo "  $(CMD_TEST_MPI)";) \
	   $(if $(filter 11,$(MPI)$(GPU)),echo "  $(CMD_TEST_GPU_MPI)";) \
	   echo "compiler version:"; $(CC) --version 2>&1 | sed 's/^/  /'; \
	   $(if $(filter 1,$(GPU)),echo "nvcc version:"; $(NVCC) --version 2>&1 | sed 's/^/  /';) \
	   echo "uname: $$(uname -srm)"; } > $@

# GPU=1: the GPU checks only (the CPU suite is make test without GPU=1). Run it
# inside a GPU job: the solver, the timing CSV with --device gpu, and test_gpu.
# Python runs outside the container (it has none).
test-gpu: all
	@rm -f $(BUILD)/test_timing.csv
	@$(CUDA_RUN)$(DIFF) --device gpu --n 32 --repeat 2 $(TIMING_TOL) --allow-dirty 1 \
	         --out $(BUILD)/test_timing.csv > /dev/null
	@python3 tests/check_timing_csv.py $(BUILD)/test_timing.csv
	@$(CUDA_RUN)$(TEST_GPU)

# The timing run checks CSV rows, not k. FP32 cannot resolve 1e-12 (it would run
# to the iteration cap), so it uses the spec default stopping rule.
TIMING_TOL = $(if $(filter fp32,$(PREC)),--tol-k 1e-6 --tol-src 1e-5,--tol-k 1e-12 --tol-src 1e-10)

# The box tests pick FP64 or FP32 tolerances themselves; the SciPy check and the
# oracle regression compare at FP64 resolution, so they run only in FP64.
test: all
	@sh tests/test_hello.sh $(PREC) $(HELLO)
	@rm -f $(BUILD)/test_timing.csv
	@$(DIFF) --n 32 --repeat 2 $(TIMING_TOL) --allow-dirty 1 \
	         --out $(BUILD)/test_timing.csv > /dev/null
	@python3 tests/check_timing_csv.py $(BUILD)/test_timing.csv
	@$(TEST_BOX)
ifeq ($(OMP),1)
	@$(TEST_OMP)
endif
ifeq ($(PREC),fp64)
	@python3 tests/eig_scipy.py $(DIFF)
	@OMP_NUM_THREADS=1 sh tests/compare_oracle.sh $(DIFF) $(CC_SERIAL)
else
	@echo "SKIP scipy eigensolver and oracle regression for PREC=$(PREC): FP64 resolution"
endif

clean:
	rm -rf build env/build_info.txt

.PHONY: all test test-gpu clean FORCE
FORCE:
