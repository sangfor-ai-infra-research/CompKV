"""Check the CUDA implementation against a float64 reference."""

import unittest

import torch

from kv_decode.compkv.metadata import Metadata, SummaryBase
from kv_decode.compkv.resident import ResidentAttention


def reference(q, k, v, rank, budget):
    q, k, v = q.double().cpu(), k.double().cpu(), v.double().cpu()
    h, length, d = k.shape
    count = torch.tensor([min(16, length - i) for i in range(0, length, 16)], dtype=torch.float64)
    blocks = len(count)
    means = torch.stack([k[:, i : i + 16].mean(1) for i in range(0, length, 16)], 1)
    values = torch.stack([v[:, i : i + 16].mean(1) for i in range(0, length, 16)], 1)
    diag = torch.stack([k[:, i : i + 16].var(1, unbiased=False) for i in range(0, length, 16)], 1)
    groups = (
        [torch.tensor([j]) for j in range(d)]
        if rank == d
        else [
            torch.cat(
                (
                    torch.arange(r * 64 // rank, (r + 1) * 64 // rank),
                    torch.arange(r * 64 // rank + 64, (r + 1) * 64 // rank + 64),
                )
            )
            for r in range(rank)
        ]
    )
    grouped = torch.stack([diag[..., ids].mean(-1) for ids in groups], -1)
    energy = torch.stack([q[..., ids].square().sum(-1) for ids in groups], -1)
    quadratic = torch.einsum("hgr,hbr->hgb", energy, grouped)
    mean = torch.einsum("hgd,hbd->hgb", q, means) / d**0.5
    mass = (count.log() + mean + quadratic / (2 * d)).softmax(-1)
    # The selector omits the common 1/d factor when ranking blocks.
    score = (mass * quadratic).sum(1)
    target = min(budget // 16, blocks)
    mask = torch.zeros((h, blocks), dtype=torch.bool)
    forced = sorted(set([0, max(0, blocks - 2), blocks - 1]))
    mask[:, forced] = True
    for head in range(h):
        order = sorted(
            [b for b in range(blocks) if b not in forced], key=lambda b: (-float(score[head, b]), b)
        )
        mask[head, order[: target - len(forced)]] = True
    out = []
    for head in range(h):
        token_mask = mask[head, torch.arange(length) // 16]
        logits = q[head] @ k[head, token_mask].T / d**0.5
        tail = count[~mask[head]].log() + mean[head, :, ~mask[head]]
        weights = torch.cat((logits, tail), -1).softmax(-1)
        vv = torch.cat((v[head, token_mask], values[head, ~mask[head]]), 0)
        out.append(weights @ vv)
    return dict(
        count=count,
        kbar=means,
        grouped_d=grouped,
        vbar=values,
        score=score,
        mask=mask,
        output=torch.stack(out),
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CompKVTests(unittest.TestCase):
    def test_mathematical_definition_and_ranks(self):
        torch.manual_seed(71)
        key = torch.randn(2, 333, 128, device="cuda", dtype=torch.bfloat16)
        value = torch.randn_like(key)
        q = torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16)
        for rank in (1, 2, 4, 8, 16, 32, 64, 128):
            core = ResidentAttention(
                SummaryBase(key[:, :-1], value[:, :-1]), q, budget=256, rank=rank
            )
            output = core.step(q, key, value)
            expected = reference(q, key, value, rank, 256)
            for name in ("count", "kbar", "grouped_d", "vbar"):
                actual = (
                    core.state.meta[name][: core.state.blocks]
                    if name == "count"
                    else core.state.meta[name][:, : core.state.blocks]
                )
                torch.testing.assert_close(
                    actual.double().cpu(), expected[name], atol=2e-6, rtol=2e-5
                )
            torch.testing.assert_close(
                core.work["score"][:, : core.state.blocks].double().cpu(),
                expected["score"],
                atol=2e-6,
                rtol=2e-4,
            )
            self.assertTrue(
                torch.equal(core.work["mask"][:, : core.state.blocks].cpu(), expected["mask"])
            )
            torch.testing.assert_close(
                output.double().cpu(), expected["output"], atol=2e-3, rtol=1e-2
            )
            core.close()

    def test_all_selected_matches_dense(self):
        torch.manual_seed(11)
        q = torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, 257, 128, device="cuda", dtype=q.dtype)
        v = torch.randn_like(k)
        core = ResidentAttention(SummaryBase(k[:, :254], v[:, :254]), q, budget=256, rank=4)
        self.addCleanup(core.close)
        for length in (255, 256, 257):
            out = core.step(q, k[:, :length], v[:, :length])
            mask = core.work["mask"][:, :core.state.blocks]
            self.assertTrue(mask[:, [0, -2, -1]].all())
            self.assertTrue((mask.sum(1) == 16).all())
            if length <= 256:
                weights = (q.float() @ k[:, :length].float().transpose(1, 2) / 128**0.5).softmax(-1)
                dense = weights @ v[:, :length].float()
                torch.testing.assert_close(out.float(), dense, atol=2e-3, rtol=1e-2)

    def test_stable_ties(self):
        k = torch.zeros(2, 1024, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        q = torch.randn(2, 4, 128, device="cuda", dtype=torch.bfloat16)
        core = ResidentAttention(SummaryBase(k[:, :-1], v[:, :-1]), q, budget=256, rank=4)
        core.step(q, k, v)
        expected = torch.tensor(
            list(range(14)) + [62, 63], device=q.device, dtype=torch.int32
        ).expand(2, -1)
        self.assertTrue(torch.equal(core.work["ids"], expected))
        core.close()

    def test_compact_append_matches_prefill_all_ranks(self):
        torch.manual_seed(92)
        key = torch.randn(2, 49, 128, device="cuda", dtype=torch.bfloat16)
        value = torch.randn_like(key)
        current = torch.empty(2, 2, 128, device="cuda", dtype=torch.bfloat16)
        for rank in (1, 2, 4, 8, 16, 32, 64, 128):
            metadata = Metadata(SummaryBase(key[:, :31], value[:, :31]), rank, capacity=4)
            for pos in range(31, 49):
                metadata.append(key[:, pos], value[:, pos], current=current)
                self.assertTrue(torch.equal(current[0], key[:, pos]))
                self.assertTrue(torch.equal(current[1], value[:, pos]))
                if pos in (31, 32, 47, 48):
                    fresh = Metadata(SummaryBase(key[:, :pos+1], value[:, :pos+1]), rank, capacity=4)
                    self.assertTrue(torch.equal(metadata.buffer, fresh.buffer), (rank, pos))
