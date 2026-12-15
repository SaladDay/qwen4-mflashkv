"""Reuse the entire GPU page pool for each serial prefill before loading decode pages."""

import ctypes

import torch


class PageWindow:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        size = ctrl.hbm_slots // 10
        self.layers = ctrl.hbm_pool_u8[: 10 * size].split(size)
        self.read = ctrl.lib.mflash_cg_read_prefill_to_gpu
        p, i = ctypes.c_void_p, ctypes.c_int
        self.read.argtypes = [p, i, i, p, ctypes.c_uint32, p]
        self.hits = self.reads = 0

    def store(self, layer, start, data):
        pool = self.layers[layer]
        n = min(len(data), len(pool))
        end = start + len(data)
        pages = torch.arange(end - n, end, device=data.device)
        pool.index_copy_(0, pages % len(pool), data[-n:])

    def gather(self, req, layer, prefix, pages):
        pool = self.layers[layer]
        capacity = len(pool)
        raw = pool.new_empty((len(pages), *pool.shape[1:]))
        # Page IDs are sorted, so only a single prefix can have fallen out of the window.
        misses = 0
        if prefix > capacity:
            old = pages[pages < prefix - capacity].int().cpu().numpy()
            misses = len(old)
            if misses:
                rc = self.read(self.ctrl.eng, req, layer, old.ctypes.data, misses, raw.data_ptr())
                if rc:
                    raise RuntimeError(f"prefill read failed: {rc}")
        torch.index_select(pool, 0, pages[misses:] % capacity, out=raw[misses:])
        self.hits += len(pages) - misses
        self.reads += misses
        return raw

    def materialize(self, req, layer, prefix, q, k, v, ids):
        n = len(q)
        total = prefix + n
        used = torch.zeros(total + 1, dtype=torch.bool, device=q.device)
        used.index_fill_(0, ids.flatten().long(), True)
        pages = torch.nonzero(used[:prefix].view(-1, 4).any(1)).flatten()
        history = self.gather(req, layer, prefix // 4, pages)
        table = torch.full((total,), -1, device=q.device, dtype=torch.int32)
        past = 4 * len(pages)
        rows = torch.arange(past + n, dtype=torch.int32, device=q.device)
        table[:prefix].view(-1, 4)[pages] = rows[:past].view(-1, 4)
        table[prefix:] = rows[past:]
        kv = q.new_empty((past + n, 2, 2, 256))
        kv[:past].copy_(history.view(torch.float8_e4m3fn).view(past, 2, 2, 256))
        kv[past:, 0].copy_(k[:n].reshape(n, 2, 256))
        kv[past:, 1].copy_(v[:n].reshape(n, 2, 256))
        return kv, table

    def attend(self, req, layer, prefix, q, k, v, ids, scale):
        from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_paged_prefill_triton

        kv, table = self.materialize(req, layer, prefix, q, k, v, ids)
        n = len(q)
        bounds = torch.tensor([0, n, prefix + n], device=q.device, dtype=torch.int32)
        return sparse_gqa_paged_prefill_triton(
            q.contiguous(), kv[:, 0], kv[:, 1], table[None, :], ids, bounds[:2], bounds[2:], scale, max_q=n
        )
