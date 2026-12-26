import triton
import triton.language as tl


@triton.jit
def tail_partial(
    count_ptr,
    vbar_ptr,
    mean_ptr,
    selected_mask_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    partial_out_ptr,
    stride_vh: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mg: tl.constexpr,
    stride_mb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_pmh: tl.constexpr,
    stride_pms: tl.constexpr,
    stride_poh: tl.constexpr,
    stride_pos: tl.constexpr,
    stride_pod: tl.constexpr,
    nblocks,
    split_offset,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    QUERY_TILE: tl.constexpr,
):
    head = tl.program_id(0)
    split = tl.program_id(1)
    offs_m = split * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, WIDTH)
    valid_m = offs_m < nblocks
    selected = tl.load(
        selected_mask_ptr + head * stride_bh + offs_m * stride_bb,
        mask=valid_m,
        other=1,
    ).to(tl.int1)
    valid_tail = valid_m & ~selected
    count = tl.load(count_ptr + offs_m, mask=valid_m, other=1.0).to(tl.float32)
    value_offsets = head * stride_vh + offs_m[:, None] * stride_vb + offs_d[None, :] * stride_vd
    vbar = tl.load(vbar_ptr + value_offsets, mask=valid_tail[:, None], other=0.0)
    partial_split = split_offset + split
    if GROUP == 1:
        mean = tl.load(
            mean_ptr + head * stride_mh + offs_m * stride_mb,
            mask=valid_m,
            other=0.0,
        )
        logits = tl.where(valid_tail, tl.log(count) + mean, -float("inf"))
        maximum = tl.max(logits, axis=0)
        has_value = maximum != -float("inf")
        safe_maximum = tl.where(has_value, maximum, 0.0)
        weights = tl.where(valid_tail, tl.exp(logits - safe_maximum), 0.0)
        denominator = tl.sum(weights, axis=0)
        numerator = tl.sum(weights[:, None] * vbar, axis=0)
        scalar_offset = head * stride_pmh + partial_split * stride_pms
        output_offsets = head * stride_poh + partial_split * stride_pos + offs_d * stride_pod
        tl.store(
            partial_max_ptr + scalar_offset,
            tl.where(has_value, maximum, -float("inf")),
        )
        tl.store(partial_sum_ptr + scalar_offset, denominator)
        tl.store(partial_out_ptr + output_offsets, numerator)
    else:
        offs_g = tl.arange(0, QUERY_TILE)
        mean_offsets = head * stride_mh + offs_g[:, None] * stride_mg + offs_m[None, :] * stride_mb
        valid_group = offs_g < GROUP
        mean = tl.load(
            mean_ptr + mean_offsets,
            mask=valid_group[:, None] & valid_m[None, :],
            other=0.0,
        )
        logits = tl.where(
            valid_group[:, None] & valid_tail[None, :],
            tl.log(count)[None, :] + mean,
            -float("inf"),
        )
        maximum = tl.max(logits, axis=1)
        has_value = maximum != -float("inf")
        safe_maximum = tl.where(has_value, maximum, 0.0)
        weights = tl.where(
            valid_group[:, None] & valid_tail[None, :],
            tl.exp(logits - safe_maximum[:, None]),
            0.0,
        )
        denominator = tl.sum(weights, axis=1)
        numerator = tl.dot(weights, vbar, input_precision="tf32x3")
        output_heads = head * GROUP + offs_g
        scalar_offsets = output_heads * stride_pmh + partial_split * stride_pms
        output_offsets = (
            output_heads[:, None] * stride_poh
            + partial_split * stride_pos
            + offs_d[None, :] * stride_pod
        )
        tl.store(
            partial_max_ptr + scalar_offsets,
            tl.where(has_value, maximum, -float("inf")),
            mask=valid_group,
        )
        tl.store(partial_sum_ptr + scalar_offsets, denominator, mask=valid_group)
        tl.store(
            partial_out_ptr + output_offsets,
            numerator,
            mask=valid_group[:, None],
        )
