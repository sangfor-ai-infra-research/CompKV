from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from . import kernels
from .metadata import Metadata

VARIANTS = {"cgf_mq_native": ("cgf", True, True)}


@triton.jit(do_not_specialize=["length", "kh", "kt", "kd", "vh", "vt", "vd"])
def _gather_gpu(
    K,
    V,
    IDS,
    OUT,
    length,
    kh,
    kt,
    kd,
    vh,
    vt,
    vd,
    HEADS: tl.constexpr,
    BUDGET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    h, tile = tl.program_id(0), tl.program_id(1)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    valid_tokens = tl.minimum(length, BUDGET - (16 - length % 16) % 16)
    token, d = i // 128, i % 128
    block = tl.load(IDS + h * (BUDGET // 16) + token // 16, token < valid_tokens, other=0)
    source = block * 16 + token % 16
    valid = token < valid_tokens
    k = tl.load(K + h * kh + source * kt + d * kd, valid, other=0)
    v = tl.load(V + h * vh + source * vt + d * vd, valid, other=0)
    tl.store(OUT + (h * valid_tokens + token) * 128 + d, k, valid)
    tl.store(OUT + ((HEADS + h) * valid_tokens + token) * 128 + d, v, valid)


@triton.jit
def _select_all(
    MASK,
    IDS,
    SCORE,
    blocks,
    CAP: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    ID_CAP: tl.constexpr,
):
    h = tl.program_id(0)
    b = tl.arange(0, N)
    tl.store(MASK + h * CAP + b, True, b < blocks)
    tl.store(SCORE + h * CAP + b, 0.0, b < blocks)
    ids = tl.arange(0, K)
    tl.store(IDS + h * ID_CAP + ids, tl.minimum(ids, blocks - 1))


def select(q, meta, work, blocks, budget, rank, method, config, *, precompile=False):
    if blocks <= budget // 16:
        launch = (
            (lambda *a, **kw: _select_all.warmup(*a, grid=(q.shape[0],), **kw))
            if precompile
            else _select_all[(q.shape[0],)]
        )
        launch(
            work["mask"],
            work["ids"],
            work["score"],
            blocks,
            work["mask"].shape[1],
            budget // 16,
            triton.next_power_of_2(blocks),
            work["ids"].shape[1],
            num_warps=4,
        )
    else:
        mass_mode, use_q, _ = VARIANTS[method]
        kernels.select(
            q,
            meta,
            work,
            blocks,
            budget // 16,
            rank,
            method,
            config,
            precompile=precompile,
            mass_mode=mass_mode,
            use_q=use_q,
        )
    return work["ids"]


class ResidentAttention:
    def __init__(
        self, base, query, *, budget, rank, method="cgf_mq_native", config=None, reserve=128
    ):
        if query.shape[1] not in (1, 2, 4, 8, 16):
            raise ValueError("unsupported CompKV query group count")
        self.state = Metadata(base, rank, capacity=triton.cdiv(base.length + reserve, 16))
        self.budget, self.rank, self.method = budget, rank, method
        self.config = config or SimpleNamespace(sink_blocks=1, recent_blocks=2)
        self.work = kernels.workspace(query, self.state.capacity, budget, compensate=True)
        self.packed = torch.empty(
            (2, query.shape[0], budget, 128), device=query.device, dtype=query.dtype
        )
        self.aux = torch.cuda.Stream(device=query.device)
        self.selected_ready, self.tail_ready, self.done = (torch.cuda.Event() for _ in range(3))

    def step(self, query, key, value):
        with torch.cuda.device(query.device):
            self.state.append(key[:, -1], value[:, -1])
            if self.work["mask"].shape[1] < self.state.blocks:
                self.work = kernels.workspace(
                    query, self.state.capacity, self.budget, compensate=True
                )
            ids = select(
                query,
                self.state.meta,
                self.work,
                self.state.blocks,
                self.budget,
                self.rank,
                self.method,
                self.config,
            )
            compensate = VARIANTS[self.method][2] and self.state.blocks > self.budget // 16
            tail_ready = None
            if compensate:
                self.selected_ready.record()
                with torch.cuda.stream(self.aux):
                    self.aux.wait_event(self.selected_ready)
                    kernels.tail_attention(query, self.state.meta, self.work, self.state.blocks, 0)
                    self.tail_ready.record()
                tail_ready = self.tail_ready
            _gather_gpu[(query.shape[0], triton.cdiv(self.budget * 128, 256))](
                key,
                value,
                ids,
                self.packed,
                self.state.length,
                *key.stride(),
                *value.stride(),
                HEADS=query.shape[0],
                BUDGET=self.budget,
                BLOCK=256,
                num_warps=4,
            )
            valid = min(self.state.length, self.budget - ((-self.state.length) % 16))
            output = kernels.attention(
                query,
                self.packed,
                ids,
                self.state.meta,
                self.work,
                self.state.blocks,
                valid,
                compensate,
                tail_ready=tail_ready,
            )
            self.done.record()
            return output

    def close(self):
        self.aux.synchronize()
