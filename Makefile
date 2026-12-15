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

build/libmflashkv_qwen4.so: src/mflashkv_qwen4_cg.cu src/qwen_pack.cuh | build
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

# Single-GPU QSA engine with PR #27's local shared target.
MFLASHKV_ROOT ?= ../MFlashKV
LOCAL_ARCH ?= sm_120
LOCAL_DEPTH ?= 1024
# A non-default page budget gets its own binary, so it cannot replace the 15 GiB build.
LOCAL_SO = build/libmflashkv_qwen4_local$(if $(LOCAL_PAGES),_$(LOCAL_PAGES)).so
LOCAL_LIB = $(MFLASHKV_ROOT)/build/cuda-local/$(LOCAL_ARCH)/d$(LOCAL_DEPTH)/libmflashkv_cuda.a
LRU_LIB = $(MFLASHKV_ROOT)/build/lru/cuda/$(LOCAL_ARCH)/libmflashkv_lru_cuda.a

.PHONY: local
local: $(LOCAL_SO)

LOCAL_SRC = src/mflashkv_qwen4_local.cu
LOCAL_DEPS = $(LOCAL_SRC) src/qwen_pack.cuh src/qwen_pure_lru.cuh \
    $(MFLASHKV_ROOT)/include/mflashkv/lru/cuda.hpp $(LOCAL_LIB) $(LRU_LIB) Makefile
LOCAL_FLAGS = -O3 -std=c++17 -arch=$(LOCAL_ARCH) -I$(MFLASHKV_ROOT)/include \
    -DMFLASHKV_CUDA_LOCAL_ONLY -DMFLASHKV_IO_DEPTH=$(LOCAL_DEPTH)
LOCAL_LINK = $(LOCAL_LIB) $(LRU_LIB) -lcuda

$(LOCAL_SO): $(LOCAL_DEPS) | build
	$(NVCC) $(LOCAL_FLAGS) -shared -Xcompiler -fPIC \
	    $(if $(LOCAL_PAGES),-DMFLASHKV_LOCAL_PAGES=$(LOCAL_PAGES)) $< $(LOCAL_LINK) -o $@

build/test_selected: tests/selected_test.cu $(LOCAL_DEPS) | build
	$(NVCC) $(LOCAL_FLAGS) -Isrc $< $(LOCAL_LINK) -o $@
