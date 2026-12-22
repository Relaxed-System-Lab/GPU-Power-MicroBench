CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
NVFLAGS := -O3 -std=c++17 -arch=sm_90 -lineinfo -Xcompiler=-pthread
LDLIBS := -lcublasLt -lcublas -l:libnvidia-ml.so.1
SOURCES := src/bench.cu src/gemm.cu src/stream.cu
bench: $(SOURCES) src/workloads.h
	$(NVCC) $(NVFLAGS) $(SOURCES) $(LDLIBS) -o $@
