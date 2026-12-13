NVCC ?= nvcc
NVCC_ARCH ?= -arch=native
PYTHON ?= python3
HOST_WARN_FLAGS ?= -Wall -Wextra
NVCC_WARN_FLAGS ?= -Xcompiler -Wall,-Wextra

all: build/libmflashkv_qwen4.so build/libmflashkv_qwen4_server.so build/libmflash_unified.so build/nvme_io_uring_bench

build:
	mkdir -p build

build/libmflash_unified.so: src/mflash_unified_core.cu src/mflash_unified.h src/unified/dram_eviction_policy.hpp src/unified/ngram_ssd_engine.cuh src/unified/pt_delta_builder.hpp src/unified/uva_kernels.cuh | build
	$(NVCC) -O3 -std=c++17 -shared -Xcompiler -fPIC $(NVCC_WARN_FLAGS) $(NVCC_ARCH) $< -o $@ -lpthread

build/libmflashkv_qwen4.so: src/mflashkv_qwen4_cg.cu | build
	$(NVCC) -O3 -std=c++17 -shared -Xcompiler -fPIC $(NVCC_ARCH) $< -o $@ -lpthread

build/libmflashkv_qwen4_server.so: src/mflash_cg_v2_server.cu | build
	$(NVCC) -O3 -std=c++17 -shared -Xcompiler -fPIC $(NVCC_ARCH) $< -o $@ -lpthread

build/nvme_io_uring_bench: src/nvme_io_uring_bench.cu | build
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) $< -o $@ -lpthread

build/test_unified_plugins: tests/test_unified_plugins.cpp src/mflash_unified.h src/unified/dram_eviction_policy.hpp src/unified/ngram_ssd_engine.cuh src/unified/pt_delta_builder.hpp src/unified/uva_kernels.cuh | build
	g++ -O3 -std=c++17 $(HOST_WARN_FLAGS) -Isrc $< -o $@

build/smoke_unified_core: tests/smoke_unified_core.cu build/libmflash_unified.so src/mflash_unified.h | build
	$(NVCC) -O3 -std=c++17 $(NVCC_WARN_FLAGS) -Isrc $(NVCC_ARCH) $< -Lbuild -lmflash_unified -Xlinker -rpath,'$$ORIGIN' -o $@ -lpthread

test: build/libmflashkv_qwen4.so
	$(PYTHON) scripts/test_cuda_graph_parity.py

plots:
	$(PYTHON) scripts/plot_figures.py
	$(PYTHON) scripts/plot_arch_overlay.py
	$(PYTHON) scripts/plot_frontier_quality_eval.py

clean:
	rm -rf build

.PHONY: all test plots clean
