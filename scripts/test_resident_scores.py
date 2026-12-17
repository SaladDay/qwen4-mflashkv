"""Run both resident-page scorers inside the same decode graph. Do not time this run."""

import torch
from sglang.kernels.ops.attention.fast_topk import fast_topk
from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode

import bench_fullcard_sglang as bench


class CompareScores(bench.MFlashCGController):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.counts = torch.zeros(9, device="cuda", dtype=torch.int64)

    def score_resident(self, layer, query, keys, table, lengths, rows, width):
        result = super().score_resident(layer, query, keys, table, lengths, rows, width)
        ref = qsa_mqa_decode(query, keys, table, lengths, width, min_scored_len=512)
        self.lib.mflash_cg_mask_cold(
            self.eng,
            layer,
            len(rows),
            width,
            ref.data_ptr(),
            lengths.data_ptr(),
            rows.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        active = lengths[:, None] > 512
        valid = (torch.arange(width, device="cuda") < lengths[:, None]) & active
        # fast_topk uses atomic collection. Compare membership, not output order.
        a, b, repeat = [fast_topk(x, lengths, topk=512, row_starts=None) for x in (ref, result, ref)]
        ids, other, again = (y.sort(1).values for y in (a, b, repeat))
        invalid = active & ((other < 0) | (other >= lengths[:, None]))
        scores = ref.gather(1, other.long().clamp(0, width - 1))
        expected = ref.masked_fill(~valid, -torch.inf).topk(512).values
        different = active & (ids != other).any(1, keepdim=True)
        # All scores must be bit-exact numerically. At the cutoff a tie can admit
        # several valid sets. Each one must consist of 512 distinct top scores.
        wrong = active & (scores.sort(1, descending=True).values != expected)
        self.counts += torch.stack(
            [
                valid.sum(),
                (valid & ref.isfinite()).sum(),
                (valid & (ref != result)).sum(),
                active.sum(),
                different.sum(),
                (active & (ids != again).any(1, keepdim=True)).sum(),
                (invalid | wrong).sum(),
                (active & (other[:, 1:] == other[:, :-1])).sum(),
                (active & (a != b)).sum(),
            ]
        )
        return result

    def reset_stats(self):
        super().reset_stats()
        self.counts.zero_()

    def get_stats(self):
        stats = super().get_stats()
        keys = (
            "compared",
            "resident",
            "score_diff",
            "rows",
            "set_changes",
            "control_changes",
            "bad_selection",
            "duplicates",
            "order_changes",
        )
        checks = dict(zip(keys, self.counts.tolist(), strict=True))
        print("COMPARED", checks, flush=True)
        if not 0 < checks["resident"] <= checks["compared"] or any(
            checks[k] for k in ("score_diff", "bad_selection", "duplicates")
        ):
            raise AssertionError("Resident scores differ or invalid TopK")
        return dict(stats, **checks)


if __name__ == "__main__":
    bench.MFlashCGController = CompareScores
    bench.main()
