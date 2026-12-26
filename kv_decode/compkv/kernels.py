import torch
import triton
import triton.language as tl

from .extension import load_extension
from .selection import _factor_score_select_kernel
from .tail import tail_partial


def _launch(kernel, grid, precompile):
    if precompile:
        return lambda *args, **kwargs: kernel.warmup(*args, grid=grid, **kwargs)
    return kernel[grid]


@triton.jit
def _compact_factor_stats_kernel(
    q_ptr,
    kbar_ptr,
    grouped_d_ptr,
    count_ptr,
    native_mean_ptr,
    mass_logit_ptr,
    diag_ptr,
    stride_qh: tl.constexpr,
    stride_qg: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_dh: tl.constexpr,
    stride_db: tl.constexpr,
    stride_dr: tl.constexpr,
    stride_nh: tl.constexpr,
    stride_ng: tl.constexpr,
    stride_nb: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mg: tl.constexpr,
    stride_mb: tl.constexpr,
    nblocks,
    scale,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    RANK_PAD: tl.constexpr,
    BAND_WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    CGF: tl.constexpr,
):
    head = tl.program_id(0)
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_g = tl.arange(0, QUERY_TILE)
    offs_d = tl.arange(0, WIDTH)
    valid_m = offs_m < nblocks
    valid_g = offs_g < GROUP
    q = tl.load(
        q_ptr + head * stride_qh + offs_g[:, None] * stride_qg + offs_d[None, :] * stride_qd,
        mask=valid_g[:, None],
        other=0.0,
    ).to(tl.float32)
    key_offsets = head * stride_kh + offs_m[None, :] * stride_kb + offs_d[:, None] * stride_kd
    kbar = tl.load(kbar_ptr + key_offsets, mask=valid_m[None, :], other=0.0).to(tl.float32)
    native_mean = tl.dot(q, kbar, input_precision="tf32x3") * scale
    quadratic = tl.zeros((QUERY_TILE, BLOCK_M), tl.float32)
    if RANK == WIDTH:
        d_offsets = head * stride_dh + offs_m[None, :] * stride_db + offs_d[:, None] * stride_dr
        grouped_d = tl.load(grouped_d_ptr + d_offsets, mask=valid_m[None, :], other=0.0).to(
            tl.float32
        )
        quadratic = tl.dot(q * q, grouped_d, input_precision="tf32x3")
    else:
        band_id = offs_d % (WIDTH // 2) // BAND_WIDTH
        for band in tl.static_range(0, RANK):
            energy = tl.sum(tl.where(band_id[None, :] == band, q * q, 0.0), axis=1)
            dispersion = tl.load(
                grouped_d_ptr + head * stride_dh + offs_m * stride_db + band * stride_dr,
                mask=valid_m,
                other=0.0,
            )
            quadratic += energy[:, None] * dispersion[None, :]
    quadratic = tl.maximum(quadratic, 0.0)
    mass_logit = native_mean + (0.5 * quadratic * scale * scale if CGF else 0.0)
    native_offsets = head * stride_nh + offs_g[:, None] * stride_ng + offs_m[None, :] * stride_nb
    mass_offsets = head * stride_mh + offs_g[:, None] * stride_mg + offs_m[None, :] * stride_mb
    output_mask = valid_g[:, None] & valid_m[None, :]
    tl.store(native_mean_ptr + native_offsets, native_mean, mask=output_mask)
    tl.store(mass_logit_ptr + mass_offsets, mass_logit, mask=output_mask)
    tl.store(diag_ptr + native_offsets, quadratic, mask=output_mask)


def workspace(q, blocks, max_budget=512, tail_tile=32, *, compensate=True):
    h, g, d = q.shape
    cap = triton.next_power_of_2(blocks)
    splits = triton.cdiv(cap, tail_tile) if compensate else 1

    def empty(shape, dtype=torch.float32):
        return torch.empty(shape, device=q.device, dtype=dtype)

    return dict(
        mean=empty((h, g, cap)) if compensate else None,
        mass=empty((h, g, cap)) if compensate else None,
        diag=empty((h, g, cap)) if compensate else None,
        score=empty((h, cap)),
        mask=empty((h, cap), torch.bool),
        ids=empty((h, max_budget // 16), torch.int32),
        partial_max=empty((h * g, splits)),
        partial_sum=empty((h * g, splits)),
        partial_out=empty((h * g, splits, d)),
        **exact_workspace(q),
    )


def select(
    q,
    meta,
    w,
    n,
    budget,
    rank,
    method,
    config,
    *,
    tile=32,
    warps=8,
    precompile=False,
    mass_mode="cgf",
    use_q=True,
):
    h, g, d = q.shape
    count, kbar, grouped = (meta["count"], meta.get("kbar"), meta.get("grouped_d"))
    _launch(_compact_factor_stats_kernel, (h, triton.cdiv(n, tile)), precompile)(
        q,
        kbar,
        grouped,
        count,
        w["mean"],
        w["mass"],
        w["diag"],
        *q.stride(),
        *kbar.stride(),
        *grouped.stride(),
        *w["mean"].stride(),
        *w["mass"].stride(),
        n,
        d ** (-0.5),
        GROUP=g,
        WIDTH=d,
        CGF=mass_mode == "cgf",
        RANK=rank,
        RANK_PAD=max(16, rank),
        BAND_WIDTH=1 if rank == d else d // (2 * rank),
        BLOCK_M=tile,
        QUERY_TILE=16,
        num_warps=warps,
    )
    _launch(_factor_score_select_kernel, (h,), precompile)(
        count,
        w["score"],
        w["mass"],
        w["diag"],
        w["score"],
        w["mask"],
        w["ids"],
        *w["score"].stride(),
        *w["mass"].stride(),
        *w["score"].stride(),
        *w["mask"].stride(),
        *w["ids"].stride(),
        n,
        GROUP=g,
        SINK_BLOCKS=config.sink_blocks,
        RECENT_BLOCKS=config.recent_blocks,
        BLOCK_M=triton.next_power_of_2(n),
        TOP_K=budget,
        Z_POWER=2 if use_q else 0,
        MASS_POWER=1,
        USE_MASS=mass_mode != "none",
        USE_V=False,
        WRITE_SCORE=True,
        num_warps=8,
    )
    return w["ids"][:, :budget]


def exact_workspace(q):
    return dict(
        exact_output=torch.empty(q.shape, device=q.device, dtype=torch.float32),
        exact_lse=torch.empty(q.shape[:2], device=q.device, dtype=torch.float32),
        exact_workspace=torch.empty(8 * 1024 * 1024, device=q.device, dtype=torch.uint8),
        output=torch.empty_like(q),
        exact_decode=load_extension().exact_decode,
    )


@triton.jit
def _finish_exact_kernel(
    EXACT,
    LSE,
    PM,
    PS,
    PO,
    OUT,
    PARTS: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    COMPENSATE: tl.constexpr,
):
    head = tl.program_id(0)
    d = tl.program_id(1) * 32 + tl.arange(0, 32)
    value = tl.load(EXACT + head * 128 + d)
    if COMPENSATE:
        p = tl.arange(0, BLOCK_P)
        tm = tl.load(PM + head * STRIDE + p, p < PARTS, other=-float("inf"))
        ts = tl.load(PS + head * STRIDE + p, p < PARTS, other=0.0)
        to = tl.load(
            PO + (head * STRIDE + p[:, None]) * 128 + d[None, :], p[:, None] < PARTS, other=0.0
        )
        exact_lse = tl.load(LSE + head) * 0.6931471805599453
        maximum = tl.maximum(exact_lse, tl.max(tm, 0))
        ew = tl.exp(exact_lse - maximum)
        tw = tl.exp(tm - maximum)
        value = (ew * value + tl.sum(tw[:, None] * to, 0)) / (ew + tl.sum(tw * ts, 0))
    tl.store(OUT + head * 128 + d, value)


def exact_attention(q, packed, w, valid_tokens, *, precompile=False):
    if not precompile:
        w["exact_decode"](
            q.contiguous(),
            packed,
            w["exact_output"],
            w["exact_lse"],
            w["exact_workspace"],
            valid_tokens,
        )


def finish_attention(q, w, tail=0, *, precompile=False):
    _launch(_finish_exact_kernel, (q.shape[0] * q.shape[1], 4), precompile)(
        w["exact_output"],
        w["exact_lse"],
        w.get("partial_max", w["exact_lse"]),
        w.get("partial_sum", w["exact_lse"]),
        w.get("partial_out", w["exact_output"]),
        w["output"],
        PARTS=tail,
        STRIDE=w["partial_max"].shape[1] if tail else 1,
        BLOCK_P=triton.next_power_of_2(max(1, tail)),
        COMPENSATE=tail > 0,
        num_warps=4,
    )
    return w["output"]


def attention(
    q,
    packed,
    local_ids,
    meta,
    w,
    n,
    valid_tokens,
    compensate,
    *,
    tail_tile=32,
    tail_ready=None,
    precompile=False,
):
    exact_attention(q, packed, w, valid_tokens, precompile=precompile)
    tail = triton.cdiv(n, tail_tile) if compensate else 0
    if compensate:
        if tail_ready is None:
            tail_attention(q, meta, w, n, 0, tail_tile, precompile=precompile)
        elif not precompile:
            torch.cuda.current_stream(q.device).wait_event(tail_ready)
    return finish_attention(q, w, tail, precompile=precompile)


def tail_attention(q, meta, w, n, exact, tail_tile=32, precompile=False):
    h, g, d = q.shape
    tail = triton.cdiv(n, tail_tile)
    pm, ps, po = (w["partial_max"], w["partial_sum"], w["partial_out"])
    _launch(tail_partial, (h, tail), precompile)(
        meta["count"],
        meta["vbar"],
        w["mean"],
        w["mask"],
        pm,
        ps,
        po,
        *meta["vbar"].stride(),
        *w["mean"].stride(),
        *w["mask"].stride(),
        *pm.stride(),
        *po.stride(),
        n,
        exact,
        GROUP=g,
        WIDTH=d,
        BLOCK_M=tail_tile,
        QUERY_TILE=16,
        num_warps=4,
    )
