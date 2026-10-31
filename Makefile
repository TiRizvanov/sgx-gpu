# CPU reference for seminumerical exchange.
# make test runs the three small systems without a GPU.

SHELL := /bin/bash -o pipefail

CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
OMPFLAGS = -fopenmp
ifeq ($(shell uname -s),Darwin)
# Apple clang has no OpenMP runtime of its own: brew install libomp
LIBOMP := $(shell brew --prefix libomp 2>/dev/null)
OMPFLAGS = -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp
endif

HEADERS = $(wildcard src/*.h)
HOST_SRC = src/system.cpp src/harness.cpp
SMALL_SYSTEMS = data/water1_sto3g data/water1_631gs data/water4_631gs

.PHONY: test clean

sgx_cpu: src/sgx_cpu.cpp $(HOST_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) src/sgx_cpu.cpp $(HOST_SRC) $(OMPFLAGS) -o $@

test: sgx_cpu
	for d in $(SMALL_SYSTEMS); do ./sgx_cpu $$d | tail -n 1 || exit 1; done

clean:
	rm -f sgx_cpu
