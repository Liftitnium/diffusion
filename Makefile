# make [PREC=fp64|fp32] [MPI=1]   |   make test   |   make clean
# Same optimization flags for every precision; never -ffast-math.
PREC ?= fp64
MPI  ?= 0

CC_SERIAL = gcc
CC_MPI    = mpicc
CC        = $(if $(filter 1,$(MPI)),$(CC_MPI),$(CC_SERIAL))

CFLAGS  = -std=c11 -O2 -Wall -Wextra
LDLIBS  = -lm
ifeq ($(PREC),fp32)
CFLAGS += -DUSE_FP32
endif
ifeq ($(MPI),1)
CFLAGS += -DUSE_MPI
endif

BUILD    = build/$(PREC)$(if $(filter 1,$(MPI)),-mpi,)
HEADERS  = $(wildcard src/*.h)
CORE     = src/grid.c src/solver.c
HELLO    = $(BUILD)/hello
DIFF     = $(BUILD)/diff
TEST_BOX = $(BUILD)/test_box

# Each command is defined once, so build_info.txt records exactly what ran.
CMD_HELLO    = $(CC) $(CFLAGS) src/hello.c -o $(HELLO)
CMD_DIFF     = $(CC) $(CFLAGS) src/main.c $(CORE) -o $(DIFF) $(LDLIBS)
CMD_TEST_BOX = $(CC) $(CFLAGS) tests/test_box.c $(CORE) -o $(TEST_BOX) $(LDLIBS)

all: $(HELLO) $(DIFF) $(TEST_BOX) env/build_info.txt

$(BUILD):
	mkdir -p $(BUILD)

$(HELLO): src/hello.c src/precision.h | $(BUILD)
	$(CMD_HELLO)

$(DIFF): src/main.c $(CORE) $(HEADERS) | $(BUILD)
	$(CMD_DIFF)

$(TEST_BOX): tests/test_box.c $(CORE) $(HEADERS) | $(BUILD)
	$(CMD_TEST_BOX)

# Recorded on every build so a result can be traced to its exact compiler lines.
.PHONY: env/build_info.txt
env/build_info.txt: $(HELLO) $(DIFF) $(TEST_BOX)
	@mkdir -p env
	@{ echo "date_utc: $$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	   echo "git_commit: $$(git rev-parse --short HEAD)$$(git diff --quiet HEAD || echo '-dirty')"; \
	   echo "PREC=$(PREC) MPI=$(MPI)"; \
	   echo "compile lines:"; \
	   echo "  $(CMD_HELLO)"; echo "  $(CMD_DIFF)"; echo "  $(CMD_TEST_BOX)"; \
	   echo "compiler version:"; $(CC) --version 2>&1 | sed 's/^/  /'; \
	   echo "uname: $$(uname -srm)"; } > $@

# The box tests use FP64 tolerances; FP32 tolerances are defined in stage 4.
test: all
	@sh tests/test_hello.sh $(PREC) $(HELLO)
ifeq ($(PREC),fp64)
	@$(TEST_BOX)
else
	@echo "SKIP box tests for PREC=$(PREC): FP32 tolerances are set in stage 4"
endif

clean:
	rm -rf build env/build_info.txt

.PHONY: all test clean
