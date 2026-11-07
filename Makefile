# make [PREC=fp64|fp32] [ACC=real] [MPI=1]   |   make test   |   make clean
# PREC=fp32 is configuration C (FP32 arithmetic, FP64 reductions);
# PREC=fp32 ACC=real is configuration B (FP32 reductions too).
# Same optimization flags for every precision; never -ffast-math.
# -ffp-contract=off: no fused multiply-add unless the source asks for one, so
# clang and GCC round the same expressions the same way.
PREC ?= fp64
ACC  ?= double
MPI  ?= 0

CC_SERIAL = gcc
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

BUILD    = build/$(PREC)$(if $(filter real,$(ACC)),-accreal,)$(if $(filter 1,$(MPI)),-mpi,)
HEADERS  = $(wildcard src/*.h)
CORE     = src/grid.c src/problem.c src/solver.c src/timers.c
BUILD_ID = $(BUILD)/build_id.h
HELLO    = $(BUILD)/hello
DIFF     = $(BUILD)/diff
TEST_BOX = $(BUILD)/test_box

# Each command is defined once, so build_info.txt records exactly what ran.
CMD_HELLO    = $(CC) $(CFLAGS) src/hello.c -o $(HELLO)
CMD_DIFF     = $(CC) $(CFLAGS) src/main.c $(CORE) -o $(DIFF) $(LDLIBS)
# test_box never calls MPI_Init, so it is always a serial build (no MPI_Wtime).
CMD_TEST_BOX = $(CC_SERIAL) $(filter-out -DUSE_MPI,$(CFLAGS)) tests/test_box.c $(CORE) -o $(TEST_BOX) $(LDLIBS)

all: $(HELLO) $(DIFF) $(TEST_BOX) env/build_info.txt

$(BUILD):
	mkdir -p $(BUILD)

$(HELLO): src/hello.c src/precision.h | $(BUILD)
	$(CMD_HELLO)

$(DIFF): src/main.c $(CORE) $(HEADERS) $(BUILD_ID) | $(BUILD)
	$(CMD_DIFF)

# Commit, dirty flag and a hash of the compile line plus compiler version, baked
# into the binary for the CSV. Rewritten only when it changes, so it triggers a
# rebuild only when one of those changes. The flags hash leaves out the date and
# commit on purpose: it should change when the flags or compiler change, not daily.
$(BUILD_ID): FORCE | $(BUILD)
	@commit=$$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown); \
	 if git diff --quiet HEAD -- 2>/dev/null; then dirty=0; else dirty=1; fi; \
	 flags=$$( { echo '$(CMD_DIFF)'; $(CC) --version; } | cksum | cut -d' ' -f1); \
	 printf '#define GIT_COMMIT "%s"\n#define GIT_DIRTY %s\n#define BUILD_FLAGS_HASH "%s"\n' \
	        "$$commit" "$$dirty" "$$flags" > $@.tmp; \
	 if cmp -s $@.tmp $@; then rm $@.tmp; else mv $@.tmp $@; fi

$(TEST_BOX): tests/test_box.c $(CORE) $(HEADERS) | $(BUILD)
	$(CMD_TEST_BOX)

# Recorded on every build so a result can be traced to its exact compiler lines.
.PHONY: env/build_info.txt
env/build_info.txt: $(HELLO) $(DIFF) $(TEST_BOX)
	@mkdir -p env
	@{ echo "date_utc: $$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	   echo "git_commit: $$(git rev-parse --short HEAD)$$(git diff --quiet HEAD || echo '-dirty')"; \
	   echo "PREC=$(PREC) ACC=$(ACC) MPI=$(MPI)"; \
	   sed -n 's/#define BUILD_FLAGS_HASH "\(.*\)"/build_flags_hash: \1/p' $(BUILD_ID); \
	   echo "compile lines:"; \
	   echo "  $(CMD_HELLO)"; echo "  $(CMD_DIFF)"; echo "  $(CMD_TEST_BOX)"; \
	   echo "compiler version:"; $(CC) --version 2>&1 | sed 's/^/  /'; \
	   echo "uname: $$(uname -srm)"; } > $@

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
ifeq ($(PREC),fp64)
	@python3 tests/eig_scipy.py $(DIFF)
	@sh tests/compare_oracle.sh $(DIFF) $(CC_SERIAL)
else
	@echo "SKIP scipy eigensolver and oracle regression for PREC=$(PREC): FP64 resolution"
endif

clean:
	rm -rf build env/build_info.txt

.PHONY: all test clean FORCE
FORCE:
