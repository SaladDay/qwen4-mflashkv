"""Backpropagate through the current continuation while reusing a real Qwen4 prefix."""

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file, save_file

from backbone import BF, FP8, TextModel, q4
from examples import WINDOW
from lookahead import load_heads
from measure import metrics, present
from train import alignment
from replay import rounded, fuse, schedule, utility, full_selection, routing_loss

LAYERS = tuple(range(3, 40, 4))


class State:
    """Read-only initial condition for FLA, n-gram embeddings and the two short convolutions."""

    def __init__(self, i, states, prev, device):
        parts = [states[f"conv.{i}"].to(device)]
        if i == 1:
            parts += [states["ple"].to(device), prev.to(device)]
        self.layers = {
            i: SimpleNamespace(
                conv_states=parts, recurrent_states=[states[f"recurrent.{i}"].to(device).float()]
            )
        }

    def has_previous_state(self, *a, **kw):
        return True

    def update_conv_state(self, x, layer, state_idx=0, **kw):
        return torch.cat([self.layers[layer].conv_states[state_idx], x], -1)

    def update_recurrent_state(self, *a, **kw):
        pass


def page_data(current, history, pages, offset):
    """Gather the selected pages plus the causal tail. New KV keeps its gradients."""
    t, width = pages.shape
    slots = torch.arange(offset, offset + t, device=pages.device)
    page = torch.cat((pages, (len(history) + slots[:, None] // 4)), 1)
    flat = page.flatten()
    raw = history.index_select(0, flat.clamp_max(len(history) - 1)).view(FP8).to(BF)
    online = (flat >= len(history)).nonzero().flatten()
    raw.index_copy_(0, online, current.index_select(0, flat[online] - len(history)))
    k, v = raw.view(t, -1, 2, 2, 256).transpose(1, 3).unbind(2)
    valid = torch.arange(4 * (width + 1), device=pages.device)[None] < 4 * width + (slots[:, None] + 1) % 4
    return k, v, valid


def gather(q, current, history, pages, offset):
    t = len(pages)
    k, v, valid = page_data(current, history, pages, offset)
    return F.scaled_dot_product_attention(
        q.view(t, 2, 8, 256), k, v, attn_mask=valid[:, None, None]
    ).reshape(1, t, 4096)


@torch.no_grad()
def union_target(reference, history, plan):
    """Measure main attention on all counterfactual candidates, including the student's new pages."""
    pages, q, kv = reference
    # A newly sealed page is a late candidate even if neither list retained it.
    step = torch.arange(len(plan), device=plan.device)
    options = torch.cat((plan, (len(history) + step[:, None] // 4)), dim=1)
    extra = ~present(options, pages)
    extra[:, -1] &= step % 4 == 3
    ids = torch.cat((pages, options), 1)
    valid = torch.cat((torch.ones_like(pages, dtype=torch.bool), extra), 1)
    parts = []
    for j in range(0, len(ids), 32):
        rows = slice(j, j + 32)
        k, _, mask = page_data(kv, history, ids[rows], j)
        mask[:, :-4] &= valid[rows].repeat_interleave(4, dim=1)
        logits = q[0, rows].float().reshape(-1, 2, 8, 256) @ k.float().transpose(-1, -2) / 16
        prob = logits.masked_fill_(~mask[:, None, None], -torch.inf).softmax(-1).mean((1, 2))
        parts.append(prob[:, :-4].reshape(len(prob), -1, 4).sum(2))
    return ids, torch.cat(parts), valid


def project(attn, a, rope):
    t = a.shape[1]
    q, gate = attn.q_proj(a).view(1, t, 16, 512).chunk(2, -1)
    k = attn.k_norm(attn.k_proj(a).view(1, t, 2, 256))
    q, k = q4.apply_rotary_pos_emb(attn.q_norm(q), k, *rope, unsqueeze_dim=2)
    v = attn.v_proj(a).view_as(k)
    kv = rounded(torch.stack((k, v), 2).view(-1, 4, 2, 2, 256))
    return q, gate, kv


def attend(attn, past, pages, q, gate, kv):
    t = q.shape[1]
    # Partition the temporary gather only. Every query can see all prior pages.
    y = torch.cat(
        [
            checkpoint(
                gather,
                q[:, j : j + WINDOW],
                kv,
                past,
                pages[j : j + WINDOW],
                j,
                use_reentrant=False,
                preserve_rng_state=False,
            )
            for j in range(0, t, WINDOW)
        ],
        1,
    )
    return attn.o_proj(y * gate.reshape_as(y).sigmoid())


def index(idx, a, rope, sample):
    raw = idx.index_qk_proj(a[0].detach())
    q = idx.q_layernorm(raw[:, :512].view(1, -1, 4, 128))
    q = q4.apply_rotary_pos_emb(q, cos=rope[0], sin=rope[1], unsqueeze_dim=2)[0]
    k = idx.k_layernorm(raw[:, 512:].detach().view(-1, 4, 128).float().mean(1).to(BF))
    k = q4.apply_rotary_pos_emb(k[None, None], cos=rope[0][:, ::4], sin=rope[1][:, ::4])[0, 0]
    keys = torch.cat((sample["keys"].view(FP8).to(BF), rounded(k)))
    return q, keys


class Joint(TextModel):
    def __init__(self, path, source, full=False, objective="joint", shared=None):
        super().__init__(path, torch.cuda.device_count() - 1)
        self.objective = objective
        self.shared = shared
        heads = {} if shared else load_heads(source, LAYERS, "cpu")
        self.heads = torch.nn.ModuleDict({str(i): m.to(self.devs[i]) for i, m in heads.items()})
        # The parent enables the normalization weights for its own training recipe.
        for p in self.trainable.values():
            p.requires_grad_(False)
            p.data = p.data.to(BF)
        self.trainable = {}
        for i, layer in enumerate(self.layers):
            for name, p in layer.named_parameters():
                index_weight = shared and name == "self_attn.indexer.index_qk_proj.weight"
                if objective == "response":
                    mixer = i in LAYERS and name == "attn_hyper_connection.input_mix_weight_up.weight"
                else:
                    mixer = name.endswith(("hc_norm.weight", "block_inject_weight.weight")) or (
                        full and "_hyper_connection.input_mix_weight_" in name
                    )
                if index_weight or mixer:
                    p.data = p.data.to(BF)
                    self.trainable[f"layers.{i}." + name] = p.requires_grad_()
        if shared and sum("index_qk_proj" in name for name in self.trainable) != len(LAYERS):
            raise ValueError("Expected a native index projection in every QSA layer")
        for name, p in self.heads.named_parameters():
            self.trainable["heads." + name] = p.requires_grad_()

    @torch.no_grad()
    def restore(self, path):
        tensors = load_file(path)
        if tensors.keys() != self.trainable.keys():
            raise ValueError("Expected the same full Qwen4 parameter set")
        for name, dst in self.trainable.items():
            src = tensors[name]
            if src.dtype != BF or src.shape != dst.shape or not torch.isfinite(src).all():
                raise ValueError(name)
            if name.endswith("index_qk_proj.weight") and not torch.equal(src[512:], dst[512:].cpu()):
                raise ValueError("Changed native key rows")
            dst.copy_(src)

    def load_window(self, folder, inputs, row):
        if json.loads((folder / "record.json").read_text()) != row:
            raise ValueError("Mismatched activation and continuation")
        with np.load(inputs / (row["name"] + ".npz"), allow_pickle=False) as f:
            tokens = f["tokens"]
        if sha256(tokens.tobytes()).hexdigest() != row["source_hash"]:
            raise ValueError("Wrong continuation")
        p = row["prefix"]
        states = load_file(folder / "state.safetensors")
        samples = {}
        for i in LAYERS:
            with torch.cuda.device(self.devs[i]):
                samples[i] = load_file(folder / f"{i}.safetensors", device=str(self.devs[i]))
        end = p + row.get("window", WINDOW)
        labels = slice(row.get("skip", 0), row.get("until", end - p))
        if not 0 <= labels.start < labels.stop <= end - p:
            raise ValueError("Invalid continuation bounds")
        if row.get("edge") == "end" and tokens[p + labels.stop] != 248046:
            raise ValueError("Missing assistant end-of-turn label")
        ids = torch.tensor(tokens[p - 2 : end + 1], dtype=torch.long)
        return states, samples, ids, p, labels

    @torch.no_grad()
    def unrestricted(self, batch, original):
        """Replay the same prefix with frozen weights and the full late selection."""
        return torch.func.functional_call(self, original, (batch, None))

    def forward(self, batch, budget, reference=False, guide=None):
        states, samples, ids, p, labels = batch
        full = {}
        tokens = ids[2:-1][None].to(self.devs[0])
        h = F.embedding(tokens, self.embed).repeat(1, 1, 4)
        ro = self.rope(h, torch.arange(p, p + tokens.shape[1], device=h.device)[None, None])
        tap = residual = None
        stats, aux = [], []
        for i, (layer, dev) in enumerate(zip(self.layers, self.devs)):
            with torch.cuda.device(dev):
                h = h.to(dev)
                if i % 4 != 3:
                    init = State(i, states, ids[:2][None], dev)
                    if layer.ple is not None:
                        h = h + layer.ple(h, tokens, init)
                a, h, g = layer.attn_hyper_connection(h)
                if i % 4 != 3:
                    y = layer.linear_attn(a, cache_params=init)
                else:
                    rope = tuple(x.to(dev) for x in ro)
                    idx = layer.self_attn.indexer
                    sample = samples[i]
                    main = project(layer.self_attn, a, rope)
                    with torch.set_grad_enabled(guide is not None and torch.is_grad_enabled()):
                        q, keys = index(idx, a, rope, sample)
                    early = tap.to(dev)
                    if self.shared == "residual":
                        early = layer.attn_hyper_connection(residual.to(dev))[0][0]
                    # Isolate the predictor after any target-layer input mixing.
                    if self.objective != "joint":
                        early = early.detach()
                    if self.shared:
                        # K remains at L. Both Q evaluations use these same 512 rows.
                        estimate = F.linear(early, idx.index_qk_proj.weight[:512])
                    else:
                        estimate = self.heads[str(i)](early)
                    pred = idx.q_layernorm(estimate.view(1, -1, 4, 128))
                    pred = q4.apply_rotary_pos_emb(pred, cos=rope[0], sin=rope[1], unsqueeze_dim=2)[0]
                    target = sample["q"].view(FP8).float()
                    similarity = F.cosine_similarity(pred.float(), target, dim=-1).mean()
                    if budget is None:
                        pages = full_selection(q, keys, sample["pos"])
                        full[i] = (pages, main[0], main[2])
                    elif reference:
                        pages = sample["pages"].long()
                        stats.append(
                            torch.stack(
                                [
                                    F.cosine_similarity(tap.to(dev).float(), sample["h"].float()).mean(),
                                    F.cosine_similarity(q.float(), target, dim=-1).mean(),
                                    similarity,
                                ]
                            ).detach()
                        )
                    else:
                        mix = fuse(pred, q)
                        # The old recipes used 0.1 in raw units. New runs match serving's scaled floor.
                        floor = 0.1 * 128**0.5 if guide is not None else 0.1
                        pages, plan, cutoff, needed, reads = schedule(mix, q, keys, sample, budget, floor=floor)
                        if guide is not None:
                            candidates = union_target(guide[1][i], sample["kv"], plan)
                            loss = checkpoint(
                                routing_loss, mix, q, keys, *candidates, sample["pos"] // 4, labels,
                                use_reentrant=False, preserve_rng_state=False,
                            )
                        elif self.objective in ("relative", "response"):
                            candidates = torch.cat((sample["pages"].long(), plan), 1)
                            loss = alignment(
                                mix if self.objective == "response" else pred.float(),
                                target,
                                keys.to(FP8).view(torch.uint8),
                                candidates,
                                sample["pos"] // 4,
                                sample["mass"],
                            )
                        else:
                            loss = utility(mix, keys, sample, plan, cutoff, needed, reads)
                        aux.append(loss if guide is not None else 1.0 - similarity + loss)
                        with torch.no_grad():
                            m = metrics(sample, pages, local_current=False)
                            stats.append(
                                torch.stack(
                                    [
                                        similarity,
                                        loss,
                                        reads.sum(1).float().mean(),
                                        m["history_mass"].mean(),
                                        m["core32"].mean(),
                                    ]
                                )
                            )
                    y = attend(layer.self_attn, sample["kv"], pages, *main)
                h = h + (y.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
                if self.shared == "residual" and i % 4 == 0:
                    residual = h
                x, h, g = layer.mlp_hyper_connection(h)
                if i % 4 == 0:
                    tap = x[0]
                y = checkpoint(layer.mlp, x, use_reentrant=False, preserve_rng_state=False)
                h = h + (y.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
        mixed = self.mixer(h)[0]
        if budget is None:
            return mixed, full
        t = guide[0] if guide is not None else states["output"].to(h.device)
        targets = ids[3:].to(h.device)
        with torch.no_grad():
            cosine = F.cosine_similarity(mixed.float(), t.float(), dim=-1).mean()

        def losses(x, ref, labels):
            logits = F.linear(x, self.lm).float()
            teacher = F.linear(ref, self.lm).float()
            nll = F.cross_entropy(logits, labels, reduction="sum")
            base = F.cross_entropy(teacher, labels, reduction="sum")
            kl = F.kl_div(logits.log_softmax(1), teacher.softmax(1), reduction="sum")
            return torch.stack((kl, nll, base))

        mixed, t, targets = mixed[labels], t[labels], targets[labels]
        terms = [
            checkpoint(
                losses,
                mixed[j : j + WINDOW],
                t[j : j + WINDOW],
                targets[j : j + WINDOW],
                use_reentrant=False,
                preserve_rng_state=False,
            )
            for j in range(0, len(targets), WINDOW)
        ]
        kl, ce, ref = torch.stack(terms).sum(0) / len(targets)
        stats = torch.stack([x.to(h.device) for x in stats])
        rank = torch.stack([x.to(h.device) for x in aux]).mean() if aux else 0.0
        return kl, ce, ref, rank, cosine, stats

    @torch.no_grad()
    def export(self, path):
        if path.exists():
            raise FileExistsError(path)
        weights = {k: p.detach().to(dtype=BF, device="cpu").contiguous() for k, p in self.trainable.items()}
        if not all(torch.isfinite(x).all() for x in weights.values()):
            raise ValueError("Non-finite joint weight")
        meta = {"lead": "3"}
        if self.shared:
            meta["shared"] = self.shared
        if self.objective == "response":
            meta["scope"] = "qsa"
        save_file(weights, path, metadata=meta)
