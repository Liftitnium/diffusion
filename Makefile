# make [PREC=fp64|fp32] [MPI=1]   |   make test   |   make clean
# Same optimization flags for every precision; never -ffast-math.
PREC ?= fp64
MPI  ?= 0

CC_SERIAL = gcc
CC_MPI    = mpicc
CC        = $(if $(filter 1,$(MPI)),$(CC_MPI),$(CC_SERIAL))

CFLAGS  = -std=c11 -O2 -Wall -Wextra
ifeq ($(PREC),fp32)
CFLAGS += -DUSE_FP32
endif
ifeq ($(MPI),1)
CFLAGS += -DUSE_MPI
endif

BUILD = build/$(PREC)$(if $(filter 1,$(MPI)),-mpi,)
SRCS  = $(wildcard src/*.c)
HELLO = $(BUILD)/hello

all: $(HELLO) env/build_info.txt

$(BUILD):
	mkdir -p $(BUILD)

$(HELLO): src/hello.c src/precision.h | $(BUILD)
	$(CC) $(CFLAGS) src/hello.c -o $@

# Recorded on every build so a result can be traced to its exact compiler lines.
.PHONY: env/build_info.txt
env/build_info.txt: $(HELLO)
	@mkdir -p env
	@{ echo "date_utc: $$(date -u +%Y-%m-%dT%H:%M:%SZ)"; \
	   echo "PREC=$(PREC) MPI=$(MPI)"; \
	   echo "compile line: $(CC) $(CFLAGS) src/hello.c -o $(HELLO)"; \
	   echo "compiler version:"; $(CC) --version 2>&1 | sed 's/^/  /'; \
	   echo "uname: $$(uname -srm)"; } > $@

test: all
	@sh tests/test_hello.sh $(PREC) $(HELLO)

clean:
	rm -rf build env/build_info.txt
