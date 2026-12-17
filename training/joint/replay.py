"""Hard page scheduling with a differentiable prefetch objective, for training only."""

import math

import torch
import torch.nn.functional as F

from measure import FP8, present


def rounded(x):
    return x + (x.to(FP8).to(x.dtype) - x).detach()


def fuse(pred, current):
    previous = F.pad(current.detach()[:-1], (0, 0, 0, 0, 1, 0))
    return rounded((rounded(pred.float()) + rounded(previous.float())) * 0.5)


@torch.no_grad()
def scores(q, keys):
    # No materialized [token, head, page] across 1M tokens.
    y = torch.mm(q[:, 0].bfloat16(), keys.T, out_dtype=torch.float32).relu_()
    for i in range(1, 4):
        y.add_(torch.mm(q[:, i].bfloat16(), keys.T, out_dtype=torch.float32).relu_())
    return y


@torch.no_grad()
def schedule(mix, real, keys, sample, budget, *, floor=0.1):
    """A request's share of a layer's cache, warmed by the final 512 prefix decisions."""
    steps, n = len(mix), len(keys)
    device = keys.device
    prefix = n - steps // 4
    capacity = min(budget, n)
    if capacity <= 512 or prefix < 640 or steps % 4:
        raise ValueError("Invalid training cache geometry")
    # A dead slot stays below every candidate. Higher recency wins warm ties, then lower ID.
    age = torch.full((n,), -1, dtype=torch.long, device=device)
    pos = torch.arange(512, device=device)
    age.scatter_reduce_(0, sample["warm"].flatten().long(), pos.repeat_interleave(512), "amax")
    v, ids = (age * n - torch.arange(n, device=device)).topk(capacity)
    cache = torch.where(v > -n, ids, n)
    if budget >= n:
        cache = F.pad(torch.arange(prefix, device=device), (0, n - prefix), value=n)
    past = sample["pos"].long() // 4
    pages = sample["pages"].long()
    proposal = scores(mix, keys)
    proposal.masked_fill_(torch.arange(n, device=device)[None] >= past[:, None], 0.0)
    bonus = 0.15 * (proposal.sum(1) / past).clamp_min(floor)
    proposal.masked_fill_(torch.arange(n, device=device)[None] >= past[:, None], -torch.inf)
    current = F.pad(scores(rounded(real.float()), keys), (0, 1), value=-torch.inf)
    stamps = torch.arange(capacity, 0, -1, device=device)
    hot = torch.zeros(n + 1, device=device, dtype=torch.bool)
    choices, plans, cutoffs, needed, reads = [], [], [], [], []
    for step in range(steps):
        hot.zero_().scatter_(0, cache, True)
        row = proposal[step].add_(hot[:-1] * bonus[step])
        cutoff, plan = row.topk(512)
        plans.append(plan)
        cutoffs.append(cutoff[-1])
        needed.append((~hot[pages[step]]) & (pages[step] < past[step]))
        reads.append(~hot[plan])
        # A newly completed page occupies a slot even when not selected at L.
        hot.scatter_(0, plan, False)
        keep = hot[cache]
        sealed = step % 4 == 3
        ix = (keep * capacity + stamps).topk(capacity - 512 - int(sealed)).indices
        rest = torch.where(keep[ix], cache[ix], n)
        cache = torch.cat((plan, past[step : step + int(sealed)], rest))
        pick = current[step, cache].topk(512).indices
        choices.append(cache[pick])
    chosen = torch.stack(choices)
    if (chosen >= ((sample["pos"] + 1) // 4)[:, None]).any() or (chosen.sort(1).values.diff(1) == 0).any():
        raise ValueError("Noncausal or repeated selection")
    return chosen, torch.stack(plans), torch.stack(cutoffs), torch.stack(needed), torch.stack(reads)


def utility(mix, keys, sample, plan, cutoff, needed, reads):
    """Learn the admission boundary, omitting pages already in the cache."""
    teacher = sample["pages"].long()
    # Focus on critical cold pages. Penalize cold fetches outside the teacher's set.
    ids = torch.cat((teacher, plan), 1)
    k = keys[ids]
    logits = torch.bmm(mix.float(), k.transpose(1, 2).float()).relu().sum(1)
    margin = (logits - cutoff[:, None]) / math.sqrt(128)
    pos, neg = margin.chunk(2, 1)
    weight = sample["mass"].float() * needed
    useless = reads & ~present(plan, teacher)
    miss_loss = (F.softplus(0.25 - pos) * weight).sum() / weight.sum().clamp_min(1.0)
    read_loss = (F.softplus(0.25 + neg) * useless).sum() / useless.sum().clamp_min(1)
    return miss_loss + 0.25 * read_loss


@torch.no_grad()
def full_selection(q, keys, pos):
    """The unchanged late query can rank all pages sealed through this token."""
    logits = scores(rounded(q.float()), keys)
    valid = torch.arange(len(keys), device=q.device)[None] < (pos[:, None] + 1) // 4
    return logits.masked_fill_(~valid, -torch.inf).topk(512).indices


def routing_loss(mix, late, keys, pages, mass, valid, past, labels):
    """Distill both uses of Q. Weight a row by the probability the teacher gives visible pages."""
    x = torch.cat((mix, rounded(late.float())), dim=1)
    k = keys[pages].float()
    logits = torch.bmm(x, k.transpose(1, 2)).view(len(x), 2, 4, -1).relu().sum(2) / math.sqrt(128)

    def divergence(pred, mask):
        weight = mass * mask
        ref = F.normalize(weight, p=1, dim=1)
        logp = pred.masked_fill(~mask, -torch.inf).log_softmax(1).masked_fill(~mask, 0)
        return F.kl_div(logp, ref, reduction="none").sum(1) * weight.sum(1)

    early = valid & (pages < past[:, None])
    # Prior-step Q isn't captured at the very first step of a window.
    lookahead = divergence(logits[:, 0], early)[max(1, labels.start):labels.stop]
    rerank = divergence(logits[:, 1], valid)[labels]
    return 0.5 * (lookahead.mean() + rerank.mean())
