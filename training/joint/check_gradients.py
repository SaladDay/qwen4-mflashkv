"""Verify the two losses on development windows without constructing an optimizer."""

import argparse
from pathlib import Path

import torch

from examples import SEED, plan
from model import Joint


def check(active, frozen, index):
    for p in active:
        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.count_nonzero():
            raise ValueError("Missing or invalid gradient")
    if any(p.grad is not None and p.grad.count_nonzero() for p in frozen):
        raise ValueError("Gradient crossed a branch boundary")
    if any(p.grad is not None and p.grad[512:].count_nonzero() for p in index):
        raise ValueError("A key row received a gradient")


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    model = Joint(args.model, None, objective="response", shared="residual").eval()
    base = {k: p.detach().clone() for k, p in model.trainable.items()}
    index = [p for k, p in model.trainable.items() if "index_qk_proj" in k]
    mixers = [p for k, p in model.trainable.items() if "input_mix_weight_up" in k]
    if len(index) != 10 or len(mixers) != 10:
        raise ValueError("Expected ten query matrices and ten mixers")

    dev = {r["name"]: r for r in plan(args.manifest, "dev")}
    for name, slots in (("chat-00907", 10000), ("search-00379", 2621), ("zh-00003", 7782), ("zh-00003", 585)):
        data = model.load_window(args.capture / name, args.inputs, dev[name])
        guide = model.unrestricted(data, base)
        if name == "chat-00907":
            with torch.no_grad():
                direct = model(data, None)
                torch.testing.assert_close(direct[0], guide[0])
                for i in guide[1]:
                    torch.testing.assert_close(direct[1][i][0], guide[1][i][0])
                del direct
        kl, _, _, routing, *_ = model(data, slots, guide=guide)
        routing.backward()
        check(index, mixers, index)
        model.zero_grad(set_to_none=True)
        kl.backward()
        # When all pages fit, the matching distributions may give zero gradient.
        if name != "chat-00907":
            check(mixers, index, index)
        elif abs(kl.item()) > 1e-5:
            raise ValueError("Full-cache mismatch")
        model.zero_grad(set_to_none=True)
        if any(not torch.equal(p, base[k]) for k, p in model.trainable.items()):
            raise ValueError("The check changed the base weights")
        print(name, slots, kl.item(), routing.item(), flush=True)
        del data, guide, kl, routing


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/model"))
    for name in ("capture", "inputs", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
