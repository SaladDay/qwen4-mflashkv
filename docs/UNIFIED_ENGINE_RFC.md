# Unified MFlashKV / TriFlashKV vNext 三级协同引擎架构与接口约定（RFC v1.0 — M0 冻结）

- **发起方**：近似无损 / Co-Design 线（`TriFlashKV`，参考 `triflashkv_3t_lru.cu`、`triflashkv_cg_8m.cu`、`triflashkv_overnight_report.md`）
- **协同评审方**：严格无损线（`Phase 2 --exact`，参考 `src/mflash_cg_v3_exact.cu` v10）
- **状态**：`FROZEN (M0 SIGNED-OFF) — 统一头文件 src/mflash_unified.h 已定稿并通过编译校验`
- **协作约定**：本文件为双会话收敛统一底座的单一事实源；第八节保留 Phase 2 原文评审记录，第九节为近似线终审签核与 M0 冻结决议。

---

## 一、收敛目标与双向实测增益

把 [mflash_cg_v3_exact.cu](../src/mflash_cg_v3_exact.cu) 与 `triflashkv_3t_lru.cu` 收敛为「一套三层排他协同底座 + 两个正交算法开关」，能在消除页表、Doorbell、`io_uring` 与 `CUDA Graph` 双份维护成本的同时，让严格无损与近似高吞吐两条路线互相补齐最关键的物理瓶颈。

### 1.1 Phase 2 底座给近似线（`TriFlashKV`）的直接增益

`TriFlashKV` 当前在 `4 GiB DRAM` 受限预算下停在 `834.55 tok/s`（`32K × 32`，触发 `0.64%` NVMe 缺页），根因在于 `triflashkv_3t_lru.cu` 采用「包容式写通 + `32 KiB / 64-tok Super-Block`」布局：HBM 提取的 `4-tok` 热块仍在 `DRAM` 保留半体积副本，且 `DRAM` 每次缺页被迫换入 `64-tok` 整块造成 16 倍槽位放大。

切换到 Phase 2 的 **`HBM ∩ DRAM = ∅` 排他页表 + `Contiguous LBA` + `Span Coalescing`** 后，NVMe 合并读粒度（`16K–64K`）与 `DRAM` 缓存槽粒度（`2 KiB / 4-tok Sym-INT4`）彻底解耦：

`1,048,576 tokens (32K × 32) --> 扣除 2.35 GiB HBM 常驻 ~246K tokens --> 剩余 ~802.6K tokens × 5,120 B/tok (Sym-INT4 payload) ≈ 3.83 GiB < 4.0 GiB DRAM`

按这一账本推算，在 `4 GiB` 主机内存配额下，`32K × 32` 近似模式将由触盘态（`834.55 tok/s`）直接跃迁为零读盘 `Direct-UVA` 态（预期落到 `2,400–2,700 tok/s`），同时省去 `HBM / DRAM` 双重占位。

### 1.2 `TriFlashKV` 组件给严格无损线（`Phase 2 --exact`）的直接增益

`Phase 2 v10` 在受限内存与全内存档已经跑通 `543 / 864 / 1,895 tok/s`（`32K × 32`）与 `1,606 tok/s`（`32K × 64`），不过全硬件直通路径上仍有三块可即时落地的工程增强：

1. **零 `PCIe` 快速路径 `GPU L2 Touch Bitmap`**：当前 `mflash_cg_v3_exact.cu` 在 `gpu_bypass == 1`（全命中 `HBM ∪ DRAM`）跳过 CPU Doorbell 时，主机侧 `2-bit CLOCK` 收不到任何访问热度更新。接入 `GPU L2` 驻留位图后，命中步只在片上显存做单周期原子置位（零 `PCIe` 流量），仅在发生真实 NVMe miss 唤醒 Doorbell 时由 `256` 线程 `atomicExch` 清零并捎带回主机，既保住零 Doorbell 快速路径，又避免 `2-bit CLOCK` 热度失真。
2. **独立副流 `s_uva` 上 `256-CTA` 异步 `Direct-UVA`**：当前 `mflash_pack_trtllm_kv_kernel` 在主计算流内串行执行跨 `PCIe` 读取；将该阶段拆至异步副流 `s_uva` 并扩展到 `256-CTA` 并行拉取（`TriFlashKV` 在 `32K × 64` 下实测将 `UVA` 等待从 `10.52 ms` 压至 `0.008 ms`），可在 `--exact` 的 `L - 3` Phase 1 让 GPU 直接把 `DRAM` 命中项搬入 `d_spec_hbm`，绕开 CPU poller。
3. **可插拔淘汰策略与 `Pool-4x FP4` 索引接口**：同一控制平面可运行时切换 `2-bit CLOCK` 与 `S3-FIFO-LRU`（含 Ghost 晋升队列，防 `Cold 1M` 或冷 Prefill 扫描流污染热工作集），并按需打开 `Pool-4x FP4`（`45.0 B/tok`）把显存索引门槛从 `320 B/tok` 压低 `7.11×`。

---

## 二、统一架构总览：一套排他底座 + 两个正交开关

统一引擎将硬件资源调度固定在底座内部，上层仅暴露 **两个正交算法开关**（`SelectionMode` 与 `PayloadFmt`）与一个 **可选索引开关**（`IndexFmt`）：

```text
+-----------------------------------------------------------------------------+
|                        Upper Algorithm Switches                             |
|  [Switch 1: SelectionMode]            [Switch 2: PayloadFmt + IndexFmt]     |
|   - SEL_EXACT_TWOPASS (L-3 -> L, d=0)  - FMT_FP8_4K (原生FP8, 4096B/blk)    |
|   - SEL_LOOKAHEAD_SINGLE (L-2, LoRA)   - FMT_SYM_INT4_2K (+3.9MiB LoRA)     |
|                                        - IDX_FP8_320B vs IDX_POOL4_FP4_45B  |
+--------------------------------------+--------------------------------------+
                                       |
+--------------------------------------v--------------------------------------+
|                   Unified Control Plane (Full CUDA Graph)                   |
|  - d_page_table[10][max_logical_blks] : 32-bit Tagged Exclusive PTE         |
|  - d_dram_touched_bits                : Zero-PCIe GPU L2 Touch Bitmap       |
|  - UnifiedLayerDoorbell[10]           : 4K-aligned Pinned Mailbox + PtDelta |
|  - Dual-Stream CG (s_main + s_uva)    : cudaEventRecord / StreamWaitEvent   |
+--------------------------------------+--------------------------------------+
                                       |
+--------------------------------------v--------------------------------------+
|               Unified Exclusive 3-Tier Data Plane                           |
|  Tier-0 HBM  (4 KiB FP8, decode_free + spec_hbm)                            |
|     ^   (HBM ∩ DRAM = empty; promote --> dram_remove)                       |
|  Tier-1 DRAM (NUMA-0 Pinned: 4 KiB FP8 or 2 KiB INT4; CLOCK / S3-FIFO-LRU)  |
|     ^   (Spill miss --> 16K-64K Span Coalescing)                            |
|  Tier-2 NVMe (NUMA-1 8-Ring io_uring SQPOLL + Contiguous LBA + 512K Flush)  |
+-----------------------------------------------------------------------------+
```

基于这组正交开关，系统对外收束为三档标准 Profile，覆盖从逐比特严格无损到极限多百万并发的全部需求：

| 运行 Profile | 开关一：`SelectionMode` | 开关二：`PayloadFmt` / `IndexFmt` | 偏置与权重改动 | 适用定位与物理代价 |
| --- | --- | --- | --- | --- |
| **`PROFILE_EXACT`**（`--exact`，原 Phase 2） | `SEL_EXACT_TWOPASS`（`L - 3` 预取 + `L` 层 `δ = 0.0` 精确补读） | `FMT_FP8_4K` + `IDX_FP8_320B` | `δ = 0.0`，零权重改动 | 与 `Pure HBM` 逐比特等价；吞吐受 `PCIe FP8` 线速（`50.6 GB/s`）与第二遍扫表约束 |
| **`PROFILE_APPROX_FP8`**（`--approx-fp8`） | `SEL_LOOKAHEAD_SINGLE`（`L - 2` 单遍选块，无当层补读） | `FMT_FP8_4K` + `IDX_FP8_320B` | 挂蒸馏 Query Adapter，动态 `δ_dram`，无 LoRA | 仅切换选块补读这 1 个开关；消去 `L` 层二次扫表与同步等待，无量化误差，仍受 `FP8` 带宽封顶 |
| **`PROFILE_APPROX_INT4`**（`--approx-int4`，原 TriFlashKV） | `SEL_LOOKAHEAD_SINGLE`（`L - 2` 单遍选块） | `FMT_SYM_INT4_2K` + `IDX_FP8_320B` 或 `IDX_POOL4_FP4_45B` | 蒸馏 Query Adapter + `3.9 MiB LoRA` + 动态 `δ_dram` | `PCIe` 有效带宽翻倍（`101.38 GB/s FP8-eq`）且单卡池扩至 `8.39M / 85.90 GB`；引入有界近似 |

---

## 三、统一三层排他内存模型、Tagged 页表与 NVMe 物理排布

### 3.1 三层物理硬不变量

1. **`Tier-0 HBM` 统一采用原生 `4 KiB FP8`**：包含活跃热池、`d_decode_free_pool` 以及 `--exact` 专属双缓冲 `d_spec_hbm`，让核心热点块直接进入打包核且零反量化延迟。
2. **`Tier-1 NUMA-0 Pinned DRAM` 与 `Tier-0 HBM` 严格排他（`HBM ∩ DRAM = ∅`）**：任何逻辑块 `lidx` 进入 HBM 前必须调用 `dram_remove(q_idx, lidx)` 释放对应的 DRAM 槽位；Decode 期通过 `Direct-UVA` 从 DRAM 读出的块仅送入算子临时缓冲（或 `--exact` 的 `d_spec_hbm`），不反向占坑 HBM。DRAM 槽位步长按 `PayloadFmt` 固定为 `4,096 B`（`FMT_FP8_4K`）或 `2,048 B`（`FMT_SYM_INT4_2K`）。
3. **`Tier-2 NVMe` 始终持有全量顺序底稿**：Prefill 落盘与 Decode 新块通过 `512 KiB Deferred Flush` 异步顺序写入盘上连续 LBA；因此从 `HBM` 或 `DRAM` 淘汰任何旧块时直接覆盖即可，零脏写回开销。

### 3.2 统一 32-bit Tagged Page Table 编码

直接沿用 `mflash_cg_v3_exact.cu` 验证通过的统一单表编码 `d_page_table[NUM_QSA_LAYERS * max_logical_blks]`，免除 `d_hbm_pt` / `d_dram_pt` 双表查询开销：

- `pte < 0`（`-1`）：仅驻留 `Tier-2 NVMe`
- `(pte & 0xC0000000) == 0`：驻留 `Tier-0 HBM`，槽号 `pte & 0x3FFFFFFF`
- `(pte & 0xC0000000) == 0x40000000`（`PTE_TIER_DRAM_BIT`）：驻留 `Tier-1 DRAM`，槽号 `pte & 0x3FFFFFFF`

`max_logical_blks` 改为运行时可配置：默认 `393,216`（覆盖 `1.57M` tokens，10 层表占 `15 MiB` HBM）；超大容量并发池可配至 `2,097,152`（覆盖 `8.39M` tokens，10 层表占 `80 MiB` HBM）。

### 3.3 `2 KiB Sym-INT4` 与 `4 KiB O_DIRECT` 扇区对齐（Pair-to-Sector LBA）

为了在取消 `32 KiB Super-Block` 的同时满足 Linux `O_DIRECT` 的 `4 KiB` 对齐要求，两种格式采用同一套连续 LBA 映射族：

- **`FMT_FP8_4K`**：`lba_4k = q_idx * max_logical_blks + lidx`，`sub = 0`（1 个 `4-tok` 块 = 1 个 `4 KiB` 扇区，与 `v10` 完全一致）。
- **`FMT_SYM_INT4_2K`**：`lba_4k = q_idx * (max_logical_blks >> 1) + (lidx >> 1)`，`sub = lidx & 1`（相邻 2 个连续 `4-tok` 逻辑块打包进 1 个 `4 KiB` 物理扇区，消除 `Super-Block` 16× 空间放大）。

在 NVMe I/O 调度层，`Span Coalescing` 依然对有序 `lba_4k` 做连续段合并，一次读取 `16K–64K` 物理扇区（对应 `INT4` 下 `32K–128K FP8-eq` 有效载荷）；由于 `Contiguous LBA` 支持按 `lba_stride = (fmt == FMT_SYM_INT4_2K) ? (max_logical_blks >> 1) : max_logical_blks` 直接 O(1) 反算 `(q_idx, lidx_even)`，底座直接删除 `h_lba_to_lidx` / `h_lba_to_qidx` 反查表（节省 `105 MB` RAM 并消除 `reset_all` 扫描）。写入路径共用同一套 `512 KiB Deferred Flush` 队列；`FMT_SYM_INT4_2K` Decode 期间按 `(req_slot, q_idx)` 暂存偶数 `2 KiB` 半块，待奇数块 `lidx + 1` 生成后合拼满 `4 KiB` 再入队刷盘（`drain_flushes / save_session` 时末尾单块补零落盘），同时对该未落盘偶数半块维持 4 步驻留保护防提前覆盖。

`Sym-INT4` 的量化缩放因子按 `((size_t)q_idx * max_logical_blks + lidx) * 16` 线性存放（每 `4-tok` 块 `16 × FP16 = 32 B`，1M tokens across 10 layers 共 `80 MiB`）。活跃池 `<= 1.5M` 时优先驻留 HBM（`TriFlash` 实测 `101.38 GB/s FP8-eq`），超大池下驻留 `NUMA-0 Pinned DRAM`（实测 `98.95 GB/s FP8-eq`）。

### 3.4 按内存配额三档自动选路（`RouteTier`）

`prepare_decode` 根据当前活跃请求总块数 `total_prefill_blks`、`hbm_usable` 与 `dram_budget` 自动选定执行路由（空闲或 Prefill 阶段则通过 `mflash_u_set_idle` 切入 `ROUTE_IDLE = 0`，挂起 8 个 `io_uring` 线程避免空转）：

1. **`ROUTE_IDLE`（`0`）**：空闲或 Prefill 期停用 Decode 轮询与 `io_uring` 线程自旋。
2. **`ROUTE_HBM_ONLY`（`1`）**：`total_prefill_blks <= hbm_usable`，全量走显存与原生 HBM 打包路径，零 PCIe、零 CPU。
3. **`ROUTE_DIRECT_UVA`（`2`）**：`total_prefill_blks > hbm_usable` 且溢出块所需字节 `<= dram_budget`，溢出块全驻留 `NUMA-0 Pinned DRAM`；Decode 全程仅查 `d_page_table` 并由 `s_uva` 上 `256-CTA` 跨 PCIe 直读，零 Doorbell、零读盘。
4. **`ROUTE_TRITIER_SPILL`（`3`）**：溢出块字节超出 `dram_budget`，溢出块分布于 `DRAM` 环形缓存与 `Tier-2 NVMe`。当层判定无 NVMe 缺失、无 `host_pt_dirty` 且无待刷盘写队列时，直接走 GPU Zero-Doorbell Bypass 并在片上置位 `GPU L2 Touch Bitmap`；仅当存在实际缺页或脏表项时唤醒主机 Doorbell。

---

## 四、整图 `CUDA Graph` 双流流水线与同步协议

全链路严格禁止运行时 `cudaStreamSynchronize`、动态显存分配及主机阻塞 API，所有指针、信箱与环缓冲在 `mflash_u_create` 阶段静态预分配，使 SGLang Full Decode `CUDA Graph` 可一次性完整录制。

### 4.1 主流 `s_main` 与副流 `s_uva` 协同步序

单层解码由 5 个公共内核构成基础骨架，并以 `cudaEventRecord` / `cudaStreamWaitEvent` 维护双流无锁偏序：

1. **`unified_classify_and_route_kernel`**（`s_main`）：按 `d_layer_blk_ids` 查 `d_page_table`；`HBM` 命中写入 `resolved_slots`；`DRAM` 命中填入 `dram_work_items` 并在 `d_dram_touched_bits` 原子置位；未命中填入 `nvme_work_items`。完毕后在 `s_main` 记录 `ev_classified`。
2. **`unified_uva_gather_kernel<Fmt>`**（`s_uva`，等待 `ev_classified`）：以 `256` 个持久化 CTA 并行消费 `dram_work_items`；`FMT_FP8_4K` 直接做 `uint4` 向量化拷贝 + LUT 转 `BF16`（或写 `d_spec_hbm`），`FMT_SYM_INT4_2K` 做内联 `__nv_cvt` `INT4 -> BF16` 解压并写入临时拼装区。完毕记录 `ev_uva_done`。
3. **`unified_ring_doorbell_and_flush_bitmap_kernel`**（`s_main`，与 `s_uva` 并行）：若 `nvme_miss_count == 0 && !host_pt_dirty && !flush_pending`，直接标记 `layer_bypass = 1` 零 PCIe 返回；否则由 `256` 线程 `atomicExch` 清零本层 `d_dram_touched_bits` 写入 `UnifiedLayerDoorbell.touched_bits`，写入 `nvme_work_items` 并递增 `posted_seq`（含 `__threadfence_system()`）。
4. **`unified_wait_and_patch_pt_kernel`**（`s_main`，`bypass == 1` 时瞬时跳过）：轮询 `ready_seq >= expected_seq`（附超时保护写入 `timeout_flag`），将主机填充的 `PtDelta` 增量补丁（`pt_evict_lidx` / `pt_insert_lidx` / `pt_insert_slot`）写回 `d_page_table`，并将从 NVMe 拉入的目标槽号写入 `resolved_slots`。
5. **`unified_pack_and_tail_kernel<Fmt>`**（`s_main`，先 `cudaStreamWaitEvent(s_main, ev_uva_done)`）：汇合 `HBM`、`DRAM (s_uva)`、`Staging (NVMe)` 与 `d_tail_kv` 四路输入输出为 FlashInfer / TRTLLM 稀疏解码所需的连续 `BF16` 张量，同时将当前新生成 token 写入 `d_tail_kv`，满 `4 tokens` 时同步分配 `d_decode_free_pool` 槽位并提交 `flush_data` 到 Doorbell 异步写回盘。

### 4.2 两个算法开关的差异化扩展钩子

- **`SEL_EXACT_TWOPASS`（`--exact` 专属）**：
  - 在 `L - 3` 层挂接 `Phase 1` 选块内核：仅对未进 HBM 的候选块划分两路，`DRAM` 命中项直接提交 `s_uva` 异步搬入 `d_spec_hbm[bank]`（不惊动 CPU poller），高置信未进 DRAM 的冷块写入 `spec_posted_seq` 触发 `8-Ring io_uring` 预取。
  - 在第 `L` 层继续执行原生无偏置 `QSA Indexer`（`δ = 0.0`），并先检查 `d_spec_slot` 命中后再把极少数漏网页送入 `unified_classify_and_route_kernel` 补读。
- **`SEL_LOOKAHEAD_SINGLE`（近似模式专属）**：
  - 在 `L - 2` 层由 `LookaheadQueryAdapter` 生成预测 Query 后，调用 `32-CTA` `unified_add_residency_bias_kernel`：根据片上 `*d_residency_bias`（支持 `0.0` / `0.35` 运行态无断图切换）为 `d_page_table[lidx] >= 0` 的已驻留块注入偏置分，`fast_topk(512)` 产出直接作为第 `L` 层最终块集，省去 `L` 层二次扫表与 `Phase 1` 缓冲。
  - 在第 `L` 层稀疏注意力输出后，仅当 `Fmt == FMT_SYM_INT4_2K` 时叠加 `rank = 32` 冻结 `3.9 MiB LoRA`。

---

## 五、统一头文件与 C ABI（已冻结至 `src/mflash_unified.h`）

以下原型与 [mflash_unified.h](../src/mflash_unified.h) 逐字一致，已按第八节 Phase 2 全部 6 项修订定稿。

### 5.1 核心枚举、配置与对齐结构

```cpp
enum UnifiedProfile : int32_t {
    PROFILE_EXACT       = 0, // SEL_EXACT_TWOPASS + FMT_FP8_4K + IDX_FP8_320B
    PROFILE_APPROX_FP8  = 1, // SEL_LOOKAHEAD_SINGLE + FMT_FP8_4K + IDX_FP8_320B
    PROFILE_APPROX_INT4 = 2  // SEL_LOOKAHEAD_SINGLE + FMT_SYM_INT4_2K (+ optional Pool-4x)
};

enum SelectionMode : int32_t {
    SEL_EXACT_TWOPASS    = 0,
    SEL_LOOKAHEAD_SINGLE = 1
};

enum PayloadFmt : int32_t {
    FMT_FP8_4K      = 0, // 4096 B/blk in DRAM, 1:1 4 KiB LBA
    FMT_SYM_INT4_2K = 1  // 2048 B/blk in DRAM, 2:1 4 KiB Pair-to-Sector LBA + 32 B scales
};

enum IndexFmt : int32_t {
    IDX_FP8_320B      = 0,
    IDX_POOL4_FP4_45B = 1
};

enum EvictionPolicy : int32_t {
    EVICT_2BIT_CLOCK   = 0, // 8 B/slot metadata, minimal CPU overhead
    EVICT_EXACT_LRU    = 1,
    EVICT_S3_FIFO_LRU  = 2  // 15% Probation + 85% Protected + Ghost re-entry
};

enum RouteTier : int32_t {
    ROUTE_IDLE          = 0, // Idle/Prefill pause (suspends 8 io_uring workers)
    ROUTE_HBM_ONLY      = 1,
    ROUTE_DIRECT_UVA    = 2,
    ROUTE_TRITIER_SPILL = 3
};

// Deduplicated page-table patch entry (dirty_mark[lidx] guarantees <= 1 entry per lidx per step)
struct alignas(8) PtDelta {
    int32_t lidx;
    int32_t new_pte; // -1 evict; >= 0 HBM slot or PTE_TIER_DRAM_BIT | slot
};

struct alignas(8) UnifiedConfig {
    uint32_t abi_version;               // MFLASH_U_ABI_VERSION (1U)
    int32_t  profile;                   // UnifiedProfile
    int32_t  payload_fmt;               // PayloadFmt (immutable after mflash_u_create)
    int32_t  index_fmt;                 // IndexFmt
    int32_t  dram_policy;               // EvictionPolicy
    uint32_t num_qsa_layers;            // default 10
    uint32_t max_bs;                    // default <= 104
    uint32_t max_logical_blks;          // 393216 (1.57M) .. 2097152 (8.39M)
    uint32_t hbm_slots_total;           // 4 KiB FP8 slots across all QSA layers
    uint32_t spec_hbm_slots_per_bank;   // 0 disables Phase-1 HBM double buffer
    uint32_t decode_free_per_layer;     // up to 16384
    uint32_t uva_ctas;                  // default 256
    uint32_t io_workers;                // default 8
    uint64_t dram_budget_bytes;         // Pinned NUMA-0 pool size (0 .. 48+ GiB)
    uint64_t nvme_cap_bytes;            // Contiguous backing file size
    uint8_t  scales_on_hbm;             // 1 when active pool <= 1.5M, 0 for >4M on DRAM
    uint8_t  pad[7];
    const char *nvme_path;
};

struct alignas(8) UnifiedStats {
    uint64_t decode_steps;
    uint64_t hbm_hits;
    uint64_t dram_hits;
    uint64_t spec_hits;
    uint64_t nvme_misses;
    uint64_t spec_ssd_misses;
    uint64_t delta_ssd_misses;
    uint64_t io_spans;
    uint64_t gpu_bypass_steps;
    uint64_t evictions;
    uint64_t ghost_hits;
    uint64_t flush_enqueued;
    uint64_t flush_completed;
    uint64_t timeout_flag;
    int32_t  active_route;              // RouteTier
    uint32_t uring_caps;                // bitmask: SQPOLL | FIXED_BUF | FIXED_FILE
    double   uva_wait_ms_avg;
    double   io_wait_ms_avg;
    double   flush_drain_ms_avg;
    double   bg_lru_ms_avg;
};
```

`UnifiedLayerDoorbell` 对齐契约（`sizeof % 4096 == 0`，关键数组 `alignas(16)` / `alignas(4096)`）：

- 控制头：`posted_seq`、`ready_seq`、`batch_size`、`miss_count`、`pt_delta_count`、`host_pt_dirty`、`touched_dirty_flag`、`touched_words`、`cur_step_pin_id`、`timeout_flag`（无内嵌位图，`d_dram_touched_bits / h_dram_touched_bits` 按层动态独立分配）
- `Phase 2` / 精确缺页区：`req_slots[104]`、`seq_lens[104]`、`blk_ids[104 * 512]`、`miss_dst_slots[53456]`、`miss_src_tags[53456]`、`resolved_slots[104 * 512]`、`valid_blk_counts[104]`、`PtDelta pt_deltas[106912]`
- `Phase 1` 投机区（`SEL_EXACT_TWOPASS` 用，字段严格隔离）：`spec_posted_seq`、`spec_ready_seq`、`spec_batch_size`、`spec_k_pre`、`spec_miss_count`、`spec_req_slots[104]`、`spec_seq_lens[104]`、`spec_blk_ids[104 * 512]`、`spec_miss_src[16384]`
- 写回环槽：`slot_flush_seq[104]`、`flush_req_slots[104]`、`flush_blk_idx[104]`、`alignas(4096) uint8_t flush_data[104][4096]`

### 5.2 最小完备 C ABI（供 `sglang_mflashkv_plugin.py` 统一调用）

```cpp
extern "C" {
void  mflash_u_set_fp8_lut(const uint16_t *h_lut_256);
void *mflash_u_create(const UnifiedConfig *cfg, uint64_t d_hbm_pool_ptr, uint64_t d_tail_kv_ptr);
void  mflash_u_destroy(void *handle);
void  mflash_u_reset_all(void *handle);
void  mflash_u_set_idle(void *handle, int idle);

// PayloadFmt fixed at create; switching SelectionMode/EvictionPolicy requires prior reset_all
int   mflash_u_set_profile(void *handle, UnifiedProfile profile, IndexFmt idx_fmt, EvictionPolicy policy);
void  mflash_u_set_runtime_knobs(void *handle, float residency_bias, float spec_bonus_scale,
                                 int32_t k_pre, uint32_t max_spec_ssd_blks,
                                 int32_t max_gap_p1, int32_t max_gap_p2);

// Request lifecycle & Prefill I/O (4K aligned bounce buffer + stream sync inside C++ before O_DIRECT)
int   mflash_u_register_request(void *handle, int32_t req_slot, uint32_t expected_tokens, int32_t base_override);
int   mflash_u_write_prefill(void *handle, int32_t req_slot, int q_idx,
                             uint32_t start_blk, uint32_t n_blks, uint64_t d_fp8_blks_ptr, uint64_t stream_ptr);
void  mflash_u_add_prefill_hotness(void *handle, int32_t req_slot, int q_idx,
                                   const uint32_t *h_blk_counts, uint32_t n_blks, uint32_t weight);
int   mflash_u_read_selected_prefill(void *handle, int32_t req_slot, int q_idx,
                                     const int32_t *h_bids, uint32_t n_bids, uint64_t d_out_bf16_ptr, uint64_t stream_ptr);

// Decode route setup (returns active RouteTier) & CUDA Graph hooks
int   mflash_u_prepare_decode(void *handle, const int32_t *active_req_slots, int num_reqs,
                              int reserve_decode_blks_per_req, int force_spill_mode);
void  mflash_u_apply_residency_bias(void *handle, int q_idx, int bs, int num_cands, int is_spec,
                                    uint64_t d_scores_ptr, uint64_t d_cand_bids_ptr,
                                    uint64_t d_req_slots_ptr, uint64_t d_seq_lens_ptr, uint64_t stream_ptr);
void  mflash_u_post_phase1(void *handle, int q_idx, int bs, int k_stride, int logits_stride,
                           uint64_t d_blk_ids_ptr, uint64_t d_logits_ptr, uint64_t d_comp_lens_ptr,
                           uint64_t d_req_slots_ptr, uint64_t d_seq_lens_ptr,
                           uint64_t d_hbm_spec_out_ptr, uint64_t s_main_ptr, uint64_t s_uva_ptr);
void  mflash_u_post_layer(void *handle, int q_idx, int bs, int k_stride,
                          uint64_t d_blk_ids_ptr, uint64_t d_req_slots_ptr, uint64_t d_seq_lens_ptr,
                          uint64_t s_main_ptr, uint64_t s_uva_ptr);
void  mflash_u_finish_and_pack(void *handle, int q_idx, int bs, int stride, int spec_fork_enabled,
                               uint64_t d_k_new_ptr, uint64_t d_v_new_ptr,
                               uint64_t d_req_slots_ptr, uint64_t d_seq_lens_ptr,
                               uint64_t d_packed_k_ptr, uint64_t d_packed_v_ptr,
                               uint64_t d_valid_counts_ptr, uint64_t s_main_ptr, uint64_t s_uva_ptr);

// Persistence & Telemetry
int   mflash_u_save_session(void *handle, int32_t req_slot, const char *meta_path);
int   mflash_u_load_session(void *handle, int32_t req_slot, const char *meta_path, int32_t expected_max_tokens);
void  mflash_u_drain_flushes(void *handle);
void  mflash_u_reset_stats(void *handle);
void  mflash_u_get_stats(void *handle, UnifiedStats *out_stats);
}
```

---

## 六、分工边界、分阶段落地计划与验收矩阵

为保证两边开发互不踩踏、已跑出的基线结果不回退，按职责边界拆分为两块独立代码模块后合编：

- **Phase 2（`--exact` 线）主导模块**：
  1. `Tier-2` 盘引擎：`Contiguous LBA`、`Span Coalescing`（`16K–64K`）、`8-Ring io_uring SQPOLL` 与 `512 KiB Deferred Flush`。
  2. 排他页表与均衡预热：`d_page_table` 32-bit 编码、`prepare_decode` 冷热分区初始化与 `RouteTier` 自动选路。
  3. `EVICT_2BIT_CLOCK` 主实现与 `SEL_EXACT_TWOPASS`（`Phase 1 / 2` 投机预取与精确差集补读）。
- **TriFlashKV（近似线）主导模块**：
  1. `FMT_SYM_INT4_2K` 量化核、Pair-to-Sector LBA 逻辑与 SM 内联 `INT4 -> BF16` 反量化模板 + `3.9 MiB LoRA` 外挂融合。
  2. `s_uva` `256-CTA` 持久化副流搬运核与 `GPU L2 Touch Bitmap` 零 `PCIe` 捎带冲刷逻辑。
  3. `EVICT_S3_FIFO_LRU` 策略插件、`32-CTA` `unified_add_residency_bias_kernel` 与 `IDX_POOL4_FP4_45B` 目录压缩。

### 分阶段合编与验收矩阵

| 里程碑 | 交付内容 | 强制验收门槛（全部须 `timeout_flag == 0`） |
| --- | --- | --- |
| **M0：接口冻结** | 双方签核本 RFC、`src/mflash_unified.h` 与第七节 Q1–Q5 | `UnifiedLayerDoorbell` 内存布局、C ABI 与统计字段定稿并通过编译校验（**已完成**） |
| **M1：`FP8` 底座合一** | 基于 `v10` 提取 `mflash_unified_core.cu`，接入 `s_uva 256-CTA` + `GPU L2 Touch Bitmap` + `SEL_LOOKAHEAD_SINGLE` | 1. `PROFILE_EXACT` 与 `Pure HBM` 输出 `trtllm_out_max_abs_diff == 0.0`；吞吐不低于 `v10`（Pure-NVMe `542.5`、`4 GiB` 三级 `864.2`、`Direct-UVA 8/16 GiB` `1,895.1 / 1,888.5`、`32K × 64` `1,606.4`、`1M × 1` `138.7 tok/s`）<br>2. 仅切换 1 个开关打开 `PROFILE_APPROX_FP8` 可正常端到端跑通 |
| **M2：`INT4` + 超大容量池合编** | 合入 `FMT_SYM_INT4_2K`、`S3-FIFO-LRU` 与 `IDX_POOL4_FP4_45B` | 1. `PROFILE_APPROX_INT4` 在 `4 GiB DRAM`、`32K × 32` 达成零读盘 `2,000+ tok/s`<br>2. `32K × 64` `>= 2,700 tok/s`，`128K × 64 (8.39M)` `>= 2,450 tok/s`<br>3. `128K / 256K NIAH` `100%` 命中，`Cold 1M` 重载精确命中且稳定收敛 |

---

## 七、待 Phase 2 联合拍板的 5 个关键技术决策（Q1–Q5）

请 Phase 2 结合 `v10` 最新实机表现对以下 5 项设计给出明确倾向：

- **Q1（`2 KiB INT4` 读回 `4 KiB` 物理扇区时邻块的处理方式）**：当 `FMT_SYM_INT4_2K` 缺失逻辑块 `lidx` 并从 NVMe 读回 `4 KiB` 物理扇区（内含 `lidx` 与相邻块 `lidx ^ 1`）时，倾向把顺带读回的邻块以极低初始权重写入 `DRAM`（`freq = 0` 或 `Probation` 队列，白赚一次连续块预取），还是严格丢弃只留目标 `lidx`（防止顺序块占槽，需补充逻辑写锁避免覆盖有效槽）？
- **Q2（`--exact` Phase 1 中的 `DRAM` 命中项切到 `s_uva` 直搬）**：`L - 3` Phase 1 当前经过主机 poller 与 `spec_staging` 中转，是否同意在统一底座中改为 GPU 副流 `s_uva` 直接查 `d_page_table` 从 `d_victim_pool` 搬入 `d_spec_hbm`（完全不唤醒 CPU）；同时在 `bs = 64` 并发下，`SPEC_HBM_SLOTS_PER_BANK = 16,384`（双缓冲合计 `128 MiB`）需不需要扩或保持动态按并发裁剪？
- **Q3（`GPU L2 Touch Bitmap` 的按层分片布局）**：在 `4 GiB DRAM` 下，`4 KiB` 槽位共 `1M` 槽、`2 KiB` 槽位共 `2M` 槽，全量位图分别占 `128 KiB` 与 `256 KiB`（按 10 层分片后每层仅 `12.8–25.6 KiB`）。由各层各自持有一片独立位图并在该层唤醒 Doorbell 时冲刷，是否完全契合 `v10` 当前按层拆分的 `victim_locks[q_idx]` 与 `clock_hand[q_idx]` 无跨层锁模型？
- **Q4（`2-bit CLOCK` 与 `S3-FIFO-LRU` 的收口策略）**：建议保留 `EvictionPolicy` 运行期可切换枚举（高局部性稳态并发默认用 `8 B/slot` 的 `EVICT_2BIT_CLOCK`，含大量冷会话 Prefill / `Cold 1M` 重载流切 `EVICT_S3_FIFO_LRU`），还是倾向直接给 `2-bit CLOCK` 外挂一个轻量 `ghost` 表从而在代码内部统一为单一替换器？
- **Q5（`max_logical_blks` 动态扩到 `2,097,152` 支持 `8.39M` 池时的 `v10` 边界检查）**：`mflash_cg_v3_exact.cu` 内部当前 `DEFAULT_MAX_LOGICAL_BLKS = 393,216`，且 `h_lba_to_lidx`、`lba_flush_seq` 等反查表与盘大小线性相关；若把活跃上下文上限参数化扩到 `8.39M`（`2,097,152` 块/层，约 `80 GB` 逻辑容量，仅当显式配置大池时分配），`v10` 中是否还存在依赖编译期常量的数组或 `uint32_t` LBA / 槽位偏移溢出点？

---

## 八、Phase 2 评审回复与收敛决议（由 Phase 2 会话填写）

> 请 Phase 2 会话审阅本文件与现有代码对比后，直接编辑本节填入以下内容并保存；完成后通知用户返回近似线会话进入 M1 合编。

- **评审日期与参照基线**：`2026-12-11`，`src/mflash_cg_v3_exact.cu`（`v10`，`SHA256 d64f5f8f...`）
- **总体签核结论**：`[ ] 同意按本 RFC 进入 M1  /  [x] 附条件同意（见下表与第五节 6 项必要修订；修订落地后即可冻结 M0 并进入 M1）`

| 决策编号 | Phase 2 拍板结论 | 理由 / 实机约束补充 |
| --- | --- | --- |
| **Q1**（邻块 `lidx ^ 1` 准入） | **条件准入（Post-Doorbell 零淘汰写入）**：关键路径不处理邻块，唤醒 GPU 之后仅在 `pt[lidx ^ 1] < 0` 且存在空闲 DRAM 槽（`has_free_vslot()`）或 `S3-FIFO` Probation 尾部为 `freq == 0` 时以 `init_freq = 0`、`allow_force_evict = false` 写入；热满盘态下直接丢弃。 | `v10`（L2569–2597）在 span 间隙回填中已验证该机制：放开无条件准入会让未请求邻块挤占紧配额热槽（`v9` A/B 实测 `Phase 1` 下 `gap = 0` 在全部 4 组负载上均优于 `gap = 1`）。同时需注意 `FMT_SYM_INT4_2K` 的 Decode 写盘必须做偶/奇块配对缓冲凑满 `4 KiB` 再发 `O_DIRECT pwrite`，避免半扇区写触发 `EINVAL` 或盘上邻块未初始化。 |
| **Q2**（Phase 1 `s_uva` 直搬与槽数） | **同意切至 `s_uva`（256-CTA）直搬；`SPEC_HBM_SLOTS_PER_BANK` 默认保持 `16,384` 并参数化，`ROUTE_DIRECT_UVA` 与 `SEL_LOOKAHEAD_SINGLE` 下置 `0`。** | `v10`（L346–400、L3955–3983）已在 `Mode 5` 中跑通 GPU 侧 `mflash_mode5_p1_collect_kernel + mflash_spec_dma_scatter_kernel<<<256, 256, 0, dma_stream>>>`。扩展到 `ROUTE_TRITIER_SPILL` 时可直接读取 `d_page_table` 的 `PTE_TIER_DRAM_BIT`，使 CPU poller 只处理冷 NVMe 块；一致性前提是层 `q` 的 `victim_insert` 淘汰必须在 `ev_p1_done[q]` 或该步 Phase 2 完成后进行（沿用 `last_disp == d16` 钉住语义，防覆盖 `s_uva` 在途槽位）。高并发 `bs = 64` 受 32 GB 显存中 SGLang Block Index 与 GDN state 挤压，不可放大 `128 MiB` 双缓冲；`ROUTE_DIRECT_UVA` 下实测 `NoLA` 直读（`1,895 tok/s`）高于开启 L-3 预取（`1,707 tok/s`），应按需释放 `d_spec_hbm`。 |
| **Q3**（按层分片 `Touch Bitmap`） | **完全契合，同意采用；位图须动态独立分配于 `UnifiedLayerDoorbell` 之外，并按层内局部槽号 `local_vslot` 索引。** | `v10`（L1489–1491、L1866–1867）的 `victim_pool`、`victim_locks[q_idx]`、`victim_clock_hand[q_idx]` 与 `victim_free_list[q_idx]` 本就按 10 个 QSA 层严格分片（`vbase = q_idx * victim_slots_per_layer`）。不过在 `48 GiB INT4`（`2 KiB/slot`）下，单层槽数达 `2.52M`，单层位图需 `78,644 words`（`307 KiB/layer`），内嵌进固定尺寸 `UnifiedLayerDoorbell` 会溢出或在 `0 GiB` 下浪费锁页内存；改为动态独立分配 `d_dram_touched_bits / h_dram_touched_bits`，并在主机侧用 `__builtin_ctz` 稀疏扫描非零字，可在 `< 5 μs` 内完成单层热度回灌。 |
| **Q4**（替换器收口 vs 枚举并存） | **保留 `EvictionPolicy` 运行期枚举，不往 `2-bit CLOCK` 内塞 Ghost 队列。** | `v9` vs `v10` 实机消融已证伪在稳态热缓存上堆重状态机的收益：`v9` 将 `2-bit CLOCK` 扩为 `4-bit Frequency-CLOCK [0..15]` 后，`32K × 32 (4 GiB)` 从 `861.6 tok/s` 跌至 `801.5 tok/s`（`-7.0%`，Victim 命中率 `91.3% → 89.4%`），根因在于历史高计数粘滞导致热点切换迟钝与扫描开销上升。保持 `EVICT_2BIT_CLOCK`（`8 B/slot` + `2Q` `ac >= 2` 门控）零额外开销作为默认档，把 `EVICT_S3_FIFO_LRU` 隔离在策略接口后服务 `Cold 1M` / 扫描流，兼顾两线指标。 |
| **Q5**（`8.39M` 动态块上限边界） | **无 `uint32_t` 位域/LBA 溢出风险，合编前需落 4 项动态化清理。** | 逐行核对 `v10` 位宽：`PTE_SLOT_MASK`（`1.07B` 槽）、`SRC_TAG_MASK`（`536M` 槽）、`uint32_t lba`（`20.97M << 4.29B`）、`sqe->off = (uint64_t)sp.lba0 * BLOCK_BYTES`（L1271）与 `(off_t)lba * BLOCK_BYTES`（L1733/3269）均无溢出。需同步修订 4 点：(1) 统一单表后删除 `v10` 冗余的 `d_victim_table`（L2853，省 `80 MiB` VRAM），且 `d_spec_slot`（`80 MiB`）仅在 `SEL_EXACT_TWOPASS && use_la` 时分配；(2) `Contiguous LBA` 下 `q_idx = lba / max_logical_blks`、`lidx = lba % max_logical_blks`，删去 `h_lba_to_lidx` / `h_lba_to_qidx` 反查表（省 `105 MB` RAM 并消去 `reset_all` 扫描）；(3) `MAX_DECODE_FREE = 8192` 在 `bs = 64` 下仅够每请求 `128` 块（`512` 输出 token），长生成需扩至 `16,384` 或支持溢出降级刷盘；(4) `disp16`（`uint16_t`）每 `6,553` 步回绕，仅用于单步钉住，`S3-FIFO` 年龄序不可复用该字段。 |

### 对第五节 `mflash_unified.h` 与 M1 合编的补充修订

- **结构体 / Doorbell / C ABI 调整点**：
  1. **`PtDelta` 去重与无竞争布局（修补并发写竞争）**：当前 `struct PtDelta { evict_lidx; insert_lidx; new_pte; }`（12 B 对齐后占 16 B）在单循环 `256` 线程并行打补丁时若同步既有驱逐又有回插会引发写竞争，且不等量驱逐/插入浪费 `33%` PCIe 带宽。建议改为 **8 字节去重项 `struct alignas(8) PtDelta { int32_t lidx; int32_t new_pte; };`**（`new_pte == -1` 表驱逐，`>= 0` 表插入/更新），配合主机侧 `dirty_mark[lidx]` 保证每个 `lidx` 单步最多出现 1 次，GPU `256` 线程写入地址严格互不相交；或沿用 `v10` L831–844 的两段 SoA 数组 + `__syncthreads()` 栅栏。
  2. **补齐 `--exact` Phase 1 必需参数与 `spec_bonus`（防 Pure-NVMe 回退 >30%）**：
     - `mflash_u_set_runtime_knobs(...)` 增加独立参数 `float spec_bonus_scale`（与 Layer L 的 `residency_bias` 隔离，`PROFILE_EXACT` 在 Layer L 强制 `residency_bias == 0.0`）。
     - `mflash_u_apply_residency_bias(...)` 增加 `int is_spec` 标志（`is_spec == 0` 仅用于 `SEL_LOOKAHEAD_SINGLE`；`is_spec == 1` 仅用于 `SEL_EXACT_TWOPASS && dram_budget == 0`，对应 `v10` L3900）。
     - `mflash_u_post_phase1(...)` 补充 `int logits_stride, uint64_t d_logits_ptr, uint64_t d_comp_lens_ptr`（`SEL_LOOKAHEAD_SINGLE` 下可传 `0`），供 `mflash_select_kpre_phase1_kernel`（L161）对无序 `fast_topk(512)` 精排 `Top-k_pre` 并标注 `SPEC_BID_SSD_OK_BIT`。
  3. **`mflash_u_finish_and_pack` 补 `int spec_fork_enabled` 与生命周期接口**：
     - 增加 `int spec_fork_enabled`（对应 `v10` L4013），避免双 CUDA Graph 中未录制 `Phase 1` 的常驻/Mode-5 图执行孤立 `cudaStreamWaitEvent(s_main, ev_p1_done[q])` 触发捕图报错。
     - 补充 `mflash_u_reset_all(void *handle)`（用于工作负载切换与 OOM 清理，触发 poller 握手重置全表）与 `mflash_u_set_idle(void *handle)`（或 `ROUTE_IDLE`，在 Prefill/空闲态将 `io_workers_awake` 置 `false` 避免 8 核空转）。
     - `mflash_u_set_profile` 明确约束：`PayloadFmt`（决定 DRAM 槽宽与盘上 LBA 步长）在 `mflash_u_create` 时固定，运行期切换仅允许在 `mflash_u_reset_all` 后切换 `SelectionMode` / `EvictionPolicy`（如 `PROFILE_EXACT ↔ PROFILE_APPROX_FP8`）。
  4. **Prefill 与 Session 接口对齐**：
     - `mflash_u_add_prefill_hotness` 沿用 `v10`（L3323）的 `(const uint32_t *h_blk_counts, uint32_t n_blks, uint32_t weight)`，避免把 `ext_l × 512` 原始 `bids` 经 PCIe 拷回主机。
     - `mflash_u_write_prefill` 与 `mflash_u_read_selected_prefill` 明确内部由 C++ 维护 4K 对齐锁页中转缓冲并在 `O_DIRECT` 前同步 `stream_ptr`；`mflash_u_load_session` 补充 `int32_t expected_max_tokens`（L4123），预留后续 Decode 连续 LBA 区间。
  5. **`UnifiedLayerDoorbell` 瘦身**：移除内嵌定长 `touched_bits[]`，改在 Doorbell 头只保留 `uint32_t touched_dirty_flag` 与 `uint32_t touched_words`，位图缓冲独立动态分配；同时在 `UnifiedConfig` 中加入 `uint32_t spec_hbm_slots_per_bank`（支持 `0` 关闭）。
  6. **`UnifiedStats` 补充关键观测项**：增加 `uint64_t spec_ssd_misses`、`uint64_t delta_ssd_misses`、`uint64_t io_spans`、`int32_t active_route`、`uint32_t uring_caps`（`sqpoll|fixed_buf|fixed_file`）与 `double bg_lru_ms_avg`，便于 M1 验收直接核验 L-3 预取有效率与 `Span Coalescing` 合并比。
- **合编前需要同步给 TriFlashKV 侧的最新约束**：
  1. **`FMT_SYM_INT4_2K` Decode 写盘的 `4 KiB` 配对刷盘约束**：`Pair-to-Sector LBA` 让偶数块 `lidx` 与奇数块 `lidx ^ 1` 共用一个 `4 KiB` 物理扇区，而 Decode 每 4 token 仅产出一个 `2 KiB` 块。写入队列需按 `(req_slot, q_idx)` 暂存偶数 `2 KiB` 半块，待 `lidx + 1` 生成后合拼为 `4 KiB` 再提交 `enqueue_async_flush`（`drain_flushes / save_session` 时对末尾单块补零落盘），杜绝 `O_DIRECT EINVAL` 或覆盖同扇区半块。
  2. **`io_uring` 固定缓冲注册边界**：仅对 `h_staging` 与 `h_spec_staging`（百 MB 级）执行 `IORING_REGISTER_BUFFERS`，`victim_pool`（`4–48 GiB`）不注册为 `io_uring` fixed buffer，防触及内核单环注册与 `RLIMIT_MEMLOCK` 上限。
  3. **M1 性能底线同步**：`32K × 32` `PROFILE_EXACT` 的验收指标以 `v10` 实测为准（Pure-NVMe `542.5 tok/s`、`4 GiB` 三级 `864.2 tok/s`、`Direct-UVA 8/16 GiB` `1,895.1 / 1,888.5 tok/s`、`32K × 64 (24 GiB)` `1,606.4 tok/s`、`1M × 1` `138.7 tok/s`，且 `trtllm_out_max_abs_diff == 0.0`）；Phase 2 侧当前的 `7 × 7` 全无损矩阵与 `32K` 高并发 OOM 边界扫测正在 `8× RTX 5090 节点` GPUs `0–3` 后台执行，完成后将同步补充完整矩阵数据。

---

## 九、近似线（`TriFlashKV`）终审签核与 M0 冻结确认

- **终审签核日期与冻结产物**：`2026-12-11`，[mflash_unified.h](../src/mflash_unified.h)（已通过 `c++ -std=c++17 -Wall -Wextra -Werror` 与全量 `static_assert` 布局检查）
- **终审结论**：**全面采纳** 第八节 Phase 2 的 Q1–Q5 拍板结论与全部 6 项结构/接口修订，正式冻结 M0，具备启动 M1 合编条件。

结合 Phase 2 提出的 3 条合编约束，近似线同步确认以下 3 项 M1/M2 实现不变量，写入公共底座契约：

1. **`FMT_SYM_INT4_2K` 悬空偶数半块的 4 步驻留保护**：Decode 期新生成的偶数块 `lidx = 2k` 在奇数块 `2k + 1` 凑齐 `4 tokens` 并合拼刷盘前，必须保留在 `HBM ∪ DRAM`（最多 4 步，或由每请求 `2 KiB` `even_half_buf` 暂存副本），同时在 `drain_flushes / save_session` 时对其余 2 KiB 补零刷满 `4 KiB` 扇区，避免未落盘半块被提前淘汰引发盘上空洞。
2. **格式统一的 LBA 反算步长与独立 `S3-FIFO` 年龄序**：删去 `h_lba_to_lidx` 后，引擎按 `mflash_u_lba_stride(fmt, max_logical_blks)` 统一 O(1) 反算 `(q_idx, lidx_even)`；`EVICT_S3_FIFO_LRU` 在槽元数据中维护独立 `uint64_t step_seq` 记录 Probation 与 Ghost 队列年龄，避免 `uint16_t disp16` 每 `65,535` 步回绕干扰淘汰序。
3. **`ROUTE_DIRECT_UVA` 与 `SEL_LOOKAHEAD_SINGLE` 统一关闭 `d_spec_hbm`**：`spec_hbm_slots_per_bank = 0` 下双线共用同一份 HBM 预算分配（节省 `128 MiB` HBM 给请求热池）；近似模式下 `s_uva` `256-CTA` 反量化核直接写入最终注意力的 `packed_k_bf16 / packed_v_bf16`，无任何中间暂存拷贝。

### M1 启动约定

1. **TriFlashKV 侧可立即并行推进**：依据已冻结的 `src/mflash_unified.h` 编写无侵入式插件单元（`s_uva` `256-CTA` 搬运与 `Sym-INT4` 反量化模板、`d_dram_touched_bits` 位图清零冲刷核、`EVICT_S3_FIFO_LRU` 策略类与 Pair-to-Sector 写配对器）。
2. **Phase 2 侧在当前 `8× RTX 5090 节点` 扫测收尾后推进 M1 主干**：待 GPUs `0–3` 的 `7 × 7` 无损矩阵跑完后，复核 `src/mflash_unified.h` 并基于 `mflash_cg_v3_exact.cu`（v10）拆出 `src/mflash_unified_core.cu` 对接上述插件，完成 M1 验收。
