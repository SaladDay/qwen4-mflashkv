"""Reuse the entire GPU page pool for each serial prefill before loading decode pages."""

from contextlib import contextmanager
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


class StreamingWindow(PageWindow):
    """Read once for a chunk as soon as the early index has chosen its pages."""

    def __init__(self, ctrl):
        super().__init__(ctrl)
        self.io = torch.cuda.Stream()
        self.transfer = ctrl.lib.mflash_cg_post_prefill
        p, i = ctypes.c_void_p, ctypes.c_int
        self.transfer.argtypes = [p, i, i, i, i, p, p, p]
        self.tokens = torch.arange(4 * len(self.layers[0]), device="cuda", dtype=torch.int32)

    def post(self, layer, raw, start=0, ids=None):
        self.io.wait_stream(torch.cuda.current_stream())
        raw.record_stream(self.io)
        if ids is not None:
            ids.record_stream(self.io)
        rc = self.transfer(self.ctrl.eng, self.request, layer, start, len(raw),
                           None if ids is None else ids.data_ptr(), raw.data_ptr(), self.io.cuda_stream)
        if rc:
            raise RuntimeError(f"Prefill transfer failed: {rc}")

    def stage(self, layer, ids, batch):
        n = len(ids)
        total = int(batch.seq_lens_cpu[0])
        prefix = total - n
        if not prefix:
            return
        pool = self.layers[layer]
        if total <= len(self.tokens):
            self.plan = (pool, self.tokens[:total], prefix)
            return
        used = torch.zeros(total//4 + 2, dtype=torch.bool, device=ids.device)
        # Only complete past pages can come from SSD. A padding ID marks the sentinel.
        used.index_fill_(0, (ids[:, :2048:4] >> 2).flatten().long(), True)
        pages = torch.nonzero(used[:prefix//4]).flatten()
        cutoff = max(0, prefix//4 - len(pool))
        cold = torch.nonzero(used[:cutoff]).flatten().int()
        missing = len(cold)
        raw = pool.new_empty((len(pages) + (n+3)//4, *pool.shape[1:]))
        if missing:
            self.post(layer, raw[:missing], ids=cold)
        torch.index_select(pool, 0, pages[missing:] % len(pool), out=raw[missing:len(pages)])
        self.hits += len(pages) - missing
        self.reads += missing
        table = torch.full((total,), -1, device=ids.device, dtype=torch.int32)
        past = 4 * len(pages)
        slots = torch.arange(past+n, device=ids.device, dtype=torch.int32)
        table[:prefix].view(-1,4)[pages] = slots[:past].view(-1,4)
        table[prefix:] = slots[past:]
        self.plan = (raw, table, past)

    def attend(self, req, layer, prefix, q, k, v, ids, scale):
        from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_paged_prefill_triton

        (raw, table, past), self.plan = self.plan, None
        kv = raw.view(torch.float8_e4m3fn).view(-1, 2, 2, 256)
        n = len(q)
        kv[past:past+n, 0].copy_(k[:n].reshape(n, 2, 256))
        kv[past:past+n, 1].copy_(v[:n].reshape(n, 2, 256))
        bounds = torch.tensor([0, n, prefix+n], device=q.device, dtype=torch.int32)
        torch.cuda.current_stream().wait_stream(self.io)
        return sparse_gqa_paged_prefill_triton(
            q.contiguous(), kv[:, 0], kv[:, 1], table[None, :], ids, bounds[:2], bounds[2:], scale, max_q=n
        )


@contextmanager
def layer_prefill(window, runner, length, prefill):
    """Keep a whole prompt's KV on the GPU for each group of four-layer Qwen4 blocks."""
    from types import SimpleNamespace

    from sglang.benchmark.one_batch import extend
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

    tr = runner.torch_runner
    net = tr.model.model
    count = len(window.layers)
    pool = window.ctrl.hbm_pool_u8
    pages = (length + 3) // 4
    width = min(count, len(pool) // pages)
    if not width:
        raise ValueError("Layer prefill needs space for one full layer of one request")
    if (net.start_layer, net.end_layer) != (0, 4 * count) or any(layer.ple is not None for layer in net.layers[4:]):
        raise ValueError("Expected one Qwen4 pipeline stage with N-grams confined to its first four layers")
    if width == count:
        yield prefill
        return

    # A single pinned BF16 residual buffer serves every pass and every request.
    scratch = torch.empty((length, net.hc_count * net.hidden_size), dtype=torch.bfloat16, pin_memory=True)

    def save(block):
        states = net.last_hc_hidden_states
        if states.shape != block.shape or states.dtype != block.dtype:
            raise ValueError("Unexpected Qwen4 residual layout")
        block.copy_(states, non_blocking=True)

    class FirstPass:
        def __init__(self):
            self.chunks = []

        def __getattr__(self, name):
            return getattr(tr, name)

        def extend(self, reqs):
            return extend(reqs, self)

        def forward(self, batch):
            # Replay each original batch. The eager backend reuses metadata across chunks.
            result = tr.forward(batch)
            block = scratch[batch.extend_prefix_lens_cpu[0]:int(batch.seq_lens_cpu[0])]
            save(block)
            self.chunks.append((batch, block))
            return result

    @torch.no_grad()
    def run(runner, rid, tok_ids, chunk_size, max_new):
        step = 4 * width
        end = net.end_layer
        original = net._start_layer, net._end_layer, net.pp_group, net.has_ple
        try:
            net._end_layer = step
            first = FirstPass()
            _, _, request = prefill(first, rid, tok_ids, chunk_size, max_new)
            if sum(len(block) for _, block in first.chunks) != length:
                raise RuntimeError("Incomplete prefill")
            net.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)
            net.has_ple = False
            for start in range(step, end, step):
                net._start_layer, net._end_layer = start, min(end, start + step)
                for batch, block in first.chunks:
                    # Copies in both directions run on the model stream, in order.
                    proxy = PPProxyTensors({"hidden_states": block.cuda(non_blocking=True)})
                    out = tr.forward(batch, pp_proxy_tensors=proxy).logits_output
                    if net.end_layer < end:
                        save(block)
            return tr.sample(out, batch), out.next_token_logits, request
        finally:
            net._start_layer, net._end_layer, net.pp_group, net.has_ple = original

    # Consecutive groups may alias because the previous group has finished its last chunk.
    original_window = window.layers, window.tokens
    buffers = pool[:width * pages].split(pages)
    try:
        window.layers = tuple(buffers[i % width] for i in range(count))
        window.tokens = torch.arange(4 * pages, device=pool.device, dtype=torch.int32)
        yield run
        if window.reads:
            raise RuntimeError("Layer prefill fetched a historical KV page")
    finally:
        window.layers, window.tokens = original_window
