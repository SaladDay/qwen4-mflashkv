NVCC ?= nvcc
NVCC_ARCH ?= -arch=native
PYTHON ?= python3

all: build/libmflashkv_qwen4.so build/libmflashkv_qwen4_server.so build/nvme_io_uring_bench

build:
	mkdir -p build

build/libmflashkv_qwen4.so: src/mflashkv_qwen4_cg.cu | build
	$(NVCC) -O3 -std=c++17 -shared -Xcompiler -fPIC $(NVCC_ARCH) $< -o $@ -lpthread

build/libmflashkv_qwen4_server.so: src/mflash_cg_v2_server.cu | build
	$(NVCC) -O3 -std=c++17 -shared -Xcompiler -fPIC $(NVCC_ARCH) $< -o $@ -lpthread

build/nvme_io_uring_bench: src/nvme_io_uring_bench.cu | build
	$(NVCC) -O3 -std=c++17 $(NVCC_ARCH) $< -o $@ -lpthread

test: build/libmflashkv_qwen4.so
	$(PYTHON) scripts/test_cuda_graph_parity.py

plots:
	$(PYTHON) scripts/plot_figures.py
	$(PYTHON) scripts/plot_arch_overlay.py
	$(PYTHON) scripts/plot_frontier_quality_eval.py

clean:
	rm -rf build

.PHONY: all test plots clean
