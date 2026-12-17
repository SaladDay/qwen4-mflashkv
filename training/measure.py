"""QSA index queries, causal page selection and matched-set statistics."""

import torch
import torch.nn.functional as F


FP8 = torch.float8_e4m3fn


def rotate(x, rope, inverse=False):
    c, s = rope[:, None, :].chunk(2, -1)
    if inverse:
        s = -s
    a, b, tail = x.split([32, 32, x.shape[-1] - 64], dim=-1)
    return torch.cat([a*c - b*s, b*c + a*s, tail], -1)


def query(raw, batch):
    x = raw.view(-1, 4, 128).float()
    # Match the native BF16 round after normalization, products and RoPE sums.
    normalized = F.rms_norm(x, (128,), batch["gain"], 1e-6)
    return rotate(normalized.bfloat16(), batch["rope"].bfloat16()).float()


def select(q, keys, lengths):
    """Score the same compressed keys with the deployment FP8 and native top-k."""
    from sglang.kernels.ops.attention.fast_topk import fast_topk
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_prefill_relative

    q = q.detach().to(FP8).contiguous()
    lengths = lengths.int().contiguous()
    zeros = torch.zeros_like(lengths)
    scores = qsa_mqa_prefill_relative(q, keys.view(FP8)[:, None], zeros, lengths, len(keys))
    return fast_topk(scores, lengths, topk=512, row_starts=zeros)


def present(pages, proposed):
    ordered = proposed.int().sort(dim=1).values
    loc = torch.searchsorted(ordered, pages.int().contiguous()).clamp_max(ordered.shape[1]-1)
    return ordered.gather(1, loc) == pages


def metrics(batch, proposed, *, local_current=True):
    """Each row is one query, irrespective of how much mass its tail receives."""
    pages = batch["pages"].int()
    mass = batch["mass"].float()
    # At L-3 the current page cannot be prefetched. It and the tail are local.
    eligible = pages < batch["pos"][:, None] // 4
    selected = present(pages, proposed)
    hit = selected & eligible
    weights = mass * eligible
    missed = (weights * ~hit).sum(1)
    core = mass.masked_fill(~eligible, -1).topk(32, dim=1).indices
    return {
        "recall": hit.sum(1) / eligible.sum(1),
        "core32": hit.gather(1, core).float().mean(1),
        "history_mass": 1 - missed / weights.sum(1).clamp_min(1e-8),
        # A shifted QK index may drop a page completed on this token.
        "total_mass": 1 - (missed if local_current else (mass * ~selected).sum(1)),
    }


def cosine(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=-1).mean()


def previous_head(h, base, state):
    """Re-evaluate the original frozen residual head only as an offline control."""
    x = F.rms_norm(h, (h.shape[-1],), state["norm.weight"], 1e-6)
    prior = base + F.linear(x, state["lin.weight"])
    z = F.silu(F.linear(x, state["down.weight"]))
    return prior + F.linear(z, state["up.weight"])
