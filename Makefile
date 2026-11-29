# Seminumerical exchange (sgX): GPU code and CPU reference.
#
#   make                  GPU build for the course V100 nodes (sm_70), compile on the head node
#   make sgx_gpu_debug    -G -g build for cuda-gdb and compute-sanitizer (never time it)
#   make sgx_cpu          CPU reference with OpenMP
#   make sgx_cpu_pairs    the same with the GPU's screened, precomputed pair data (idea 1)
#   make libsgx_gpu.so    the GPU pipeline as a shared library for python/sgx_gpu.py (C API: src/sgx_lib.h)
#   make test             sgx_cpu on the three small systems: a quick check without a GPU
#   make test-pairs       sgx_cpu_pairs on the three small systems
#   make test-regressions  driver and batch-script checks (Python 3, no GPU needed)
#   make test-python      python/sgx_gpu.py against K_ref and PySCF (GPU node; PYTHON with PySCF)
#   make clean

SHELL := /bin/bash -o pipefail

CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
ARCH = -gencode arch=compute_70,code=sm_70
NVCCFLAGS = -O3 -std=c++17 $(ARCH) -Wno-deprecated-gpu-targets -lineinfo --ptxas-options=-v -Xcompiler -Wall
NVCC_DEBUG_FLAGS = -O0 -g -G -std=c++17 $(ARCH) -Wno-deprecated-gpu-targets

CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
OMPFLAGS = -fopenmp
ifeq ($(shell uname -s),Darwin)
# Apple clang has no OpenMP runtime of its own: brew install libomp
LIBOMP := $(shell brew --prefix libomp 2>/dev/null)
OMPFLAGS = -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp
endif

HEADERS = $(wildcard src/*.h)
HOST_SRC = src/system.cpp src/harness.cpp
# GPU_SRC = src/sgx_gpu.cu src/contract_potential.cu  # v2f
GPU_SRC = src/sgx_gpu_main.cu src/sgx_gpu.cu src/contract_potential.cu
# py1: the same pipeline behind the C API instead of the driver
LIB_SRC = src/sgx_lib.cu src/sgx_gpu.cu src/contract_potential.cu src/system.cpp
SMALL_SYSTEMS = data/water1_sto3g data/water1_631gs data/water4_631gs
PYTHON ?= .venv/bin/python

# .PHONY: test test-regressions clean  # v1
# .PHONY: test test-pairs test-regressions clean  # v2f
.PHONY: test test-pairs test-regressions test-python clean

sgx_gpu: $(GPU_SRC) $(HOST_SRC) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $(HOST_SRC) -lcublas -o $@ 2>&1 | tee make.out

sgx_gpu_debug: $(GPU_SRC) $(HOST_SRC) $(HEADERS)
	$(NVCC) $(NVCC_DEBUG_FLAGS) $(GPU_SRC) $(HOST_SRC) -lcublas -o $@

# Same flags as sgx_gpu, so the library runs the same code as the timed driver.
libsgx_gpu.so: $(LIB_SRC) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -shared -Xcompiler -fPIC $(LIB_SRC) -lcublas -o $@ 2>&1 | tee make_lib.out

sgx_cpu: src/sgx_cpu.cpp $(HOST_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) src/sgx_cpu.cpp $(HOST_SRC) $(OMPFLAGS) -o $@

sgx_cpu_pairs: src/sgx_cpu.cpp $(HOST_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) -DPRECOMPUTED_PAIRS src/sgx_cpu.cpp $(HOST_SRC) $(OMPFLAGS) -o $@

test: sgx_cpu
	for d in $(SMALL_SYSTEMS); do ./sgx_cpu $$d | tail -n 1 || exit 1; done

test-pairs: sgx_cpu_pairs
	for d in $(SMALL_SYSTEMS); do ./sgx_cpu_pairs $$d | tail -n 1 || exit 1; done

test-regressions:
	CXX="$(CXX)" python3 tests/test_regressions.py

test-python: libsgx_gpu.so
	$(PYTHON) tests/test_python.py

clean:
#	rm -f sgx_gpu sgx_gpu_debug sgx_cpu make.out  # v1
#	rm -f sgx_gpu sgx_gpu_debug sgx_cpu sgx_cpu_pairs make.out  # v2f
	rm -f sgx_gpu sgx_gpu_debug sgx_cpu sgx_cpu_pairs libsgx_gpu.so make.out make_lib.out
