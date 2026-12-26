import triton
import triton.language as tl


@triton.jit
def _factor_score_select_kernel(
    count_ptr,
    sigma_v_sq_ptr,
    mass_logit_ptr,
    diag_ptr,
    score_ptr,
    mask_ptr,
    ids_ptr,
    stride_sigma_h: tl.constexpr,
    stride_sigma_b: tl.constexpr,
    stride_mh: tl.constexpr,
    stride_mg: tl.constexpr,
    stride_mb: tl.constexpr,
    stride_sh: tl.constexpr,
    stride_sb: tl.constexpr,
    stride_mask_h: tl.constexpr,
    stride_mask_b: tl.constexpr,
    stride_ih: tl.constexpr,
    stride_ib: tl.constexpr,
    nblocks,
    GROUP: tl.constexpr,
    SINK_BLOCKS: tl.constexpr,
    RECENT_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TOP_K: tl.constexpr,
    Z_POWER: tl.constexpr,
    MASS_POWER: tl.constexpr,
    USE_MASS: tl.constexpr,
    USE_V: tl.constexpr,
    WRITE_SCORE: tl.constexpr,
):
    head = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    valid = offs_m < nblocks
    count = tl.load(count_ptr + offs_m, mask=valid, other=1.0).to(tl.float32)
    log_count = tl.log(count)
    score = tl.zeros((BLOCK_M,), tl.float32)
    for group in tl.static_range(0, GROUP):
        offsets = head * stride_mh + group * stride_mg + offs_m * stride_mb
        mass_logit = tl.load(mass_logit_ptr + offsets, mask=valid, other=0.0)
        logits = tl.where(valid, log_count + mass_logit, -float("inf"))
        if USE_MASS:
            maximum = tl.max(logits, axis=0)
            normalizer = tl.sum(tl.exp(logits - maximum), axis=0)
            mass_factor = tl.exp(MASS_POWER * (logits - maximum - tl.log(normalizer)))
        else:
            mass_factor = tl.where(valid, 1.0, 0.0)
        if Z_POWER > 0:
            diag_sq = tl.load(diag_ptr + offsets, mask=valid, other=0.0)
            mass_factor *= diag_sq
            if Z_POWER == 4:
                mass_factor *= diag_sq
            elif Z_POWER == 5:
                mass_factor *= diag_sq * tl.sqrt(tl.maximum(diag_sq, 0.0))
        score += mass_factor
    if USE_V:
        score *= tl.load(
            sigma_v_sq_ptr + head * stride_sigma_h + offs_m * stride_sigma_b,
            mask=valid,
            other=0.0,
        )
    if WRITE_SCORE:
        tl.store(score_ptr + head * stride_sh + offs_m * stride_sb, score, mask=valid)

    score_bits = score.to(tl.int32, bitcast=True).to(tl.int64)
    reverse_id = 0xFFFFFFFF - offs_m.to(tl.int64)
    packed = (score_bits << 32) | reverse_id
    forced = (offs_m < SINK_BLOCKS) | (offs_m >= nblocks - RECENT_BLOCKS)
    forced_packed = (tl.full((BLOCK_M,), 0x7F800000, tl.int64) << 32) | reverse_id
    packed = tl.where(forced, forced_packed, packed)
    packed = tl.where(valid, packed, -1)
    selected = tl.topk(packed, TOP_K)
    selected_ids = (0xFFFFFFFF - (selected & 0xFFFFFFFF)).to(tl.int64)
    selected_ids = tl.sort(selected_ids, descending=False)
    tl.store(mask_ptr + head * stride_mask_h + offs_m * stride_mask_b, 0, mask=valid)
    tl.debug_barrier()
    tl.store(mask_ptr + head * stride_mask_h + selected_ids * stride_mask_b, 1)
    offs_k = tl.arange(0, TOP_K)
    tl.store(ids_ptr + head * stride_ih + offs_k * stride_ib, selected_ids)
