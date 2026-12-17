"""Move Qwen4's entire index branch onto an earlier four-stream residual."""

import torch


class EarlyIndex:
    def __init__(self, source, target):
        index = target._compute_qsa_topk_indices
        self.prefetch = None
        self.stage = None
        self.stream = None
        self.ids = None

        def select(hidden_states, positions, forward_batch):
            ids = index(hidden_states, positions, forward_batch)
            if forward_batch.forward_mode.is_decode():
                if self.prefetch is not None:
                    self.prefetch(ids, forward_batch)
            elif self.stage is not None:
                self.stage(ids, forward_batch)
            return ids

        if source is target:
            # Same execution path and precision, but no head start for the SSD.
            target._compute_qsa_topk_indices = select
            return

        read = source.mlp_hyper_connection.mix
        prepare = source.ffn_boundary.prepare

        def tap(residual, *args, **kwargs):
            # The target reads the four streams with its own normalization and gates.
            self.input = target.attn_hyper_connection.mix(residual)[0]
            return read(residual, *args, **kwargs)

        def start(hidden_states, forward_batch):
            out = prepare(hidden_states, forward_batch)
            x, self.input = self.input, None
            pos = forward_batch.mrope_positions
            if pos is None:
                pos = forward_batch.positions
            if self.stream is not None and forward_batch.forward_mode.is_decode():
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    self.ids = select(x, pos, forward_batch)
                    x.record_stream(self.stream)
            else:
                self.ids = select(x, pos, forward_batch)
            return out

        source.mlp_hyper_connection.mix = tap
        source.ffn_boundary.prepare = start
        target._compute_qsa_topk_indices = self.finish

    def finish(self, hidden_states, positions, forward_batch):
        ids, self.ids = self.ids, None
        if self.stream is not None and forward_batch.forward_mode.is_decode():
            current = torch.cuda.current_stream()
            current.wait_stream(self.stream)
            ids.record_stream(current)
        return ids


@torch.no_grad()
def install(model, distance, targets, checkpoint=None):
    layers = model.model.layers
    if checkpoint:
        from safetensors import safe_open

        with safe_open(checkpoint, framework="pt") as f:
            lead = (f.metadata() or {}).get("lead")
            if lead == "3" and distance is None:
                from lookahead import joint_weights

                changes, _ = joint_weights(f)
                weights = {
                    k: model.model.get_parameter(k.replace(".self_attn.indexer.", ".indexer."))
                    for k in changes
                }
            else:
                if lead != str(distance or 1):
                    raise ValueError("The adaptation and the requested index distance disagree")
                changes = {k: f.get_tensor(k) for k in f.keys()}
                if distance and changes.keys() == set(map(str, targets)):
                    weights = {str(i): layers[i].indexer.index_qk_proj.weight for i in targets}
                else:
                    weights = {
                        f"layers.{i}.{block}_hyper_connection.hc_norm.weight": getattr(
                            layer, block + "_hyper_connection"
                        ).hc_norm.weight
                        for i, layer in enumerate(layers)
                        for block in ("attn", "mlp")
                    }
                if changes.keys() != weights.keys():
                    raise ValueError("Expected the complete mixer or projection set")
                for name, value in changes.items():
                    if value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
                        raise ValueError(f"Invalid parameter {name}")
            for name, dst in weights.items():
                if changes[name].shape != dst.shape:
                    raise ValueError(f"Wrong shape for {name}")
                if name.endswith(".index_qk_proj.weight") and not torch.equal(
                    changes[name][512:], dst[512:].cpu()
                ):
                    raise ValueError("The shared lookahead must preserve the original key rows")
                dst.copy_(changes[name])
    # L−3 and GPU-only controls retain the original index at attention.
    if distance is None:
        return {}
    return {i: EarlyIndex(layers[i - distance], layers[i]) for i in targets}
