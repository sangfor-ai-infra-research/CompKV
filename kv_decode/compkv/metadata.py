import torch
import triton
import triton.language as tl


@triton.jit
def _store_grouped(variance, destination, offset, RANK: tl.constexpr):
    d = tl.arange(0, 128)
    if RANK == 128:
        tl.store(destination + offset + d, variance)
    else:
        group = (d % 64) // (64 // RANK)
        for r in tl.static_range(RANK):
            average = tl.sum(tl.where(group == r, variance, 0.0), 0) / (128 // RANK)
            tl.store(destination + offset + r, average)


@triton.jit(
    do_not_specialize=["kh", "kt", "kd", "vh", "vt", "vd", "ckh", "ckd", "cvh", "cvd", "length"]
)
def _summarize(
    K,
    V,
    CK,
    CV,
    ACTIVE,
    COORD,
    COUNT,
    kh,
    kt,
    kd,
    vh,
    vt,
    vd,
    ckh,
    ckd,
    cvh,
    cvd,
    length,
    HEADS: tl.constexpr,
    BLOCKS: tl.constexpr,
    APPEND: tl.constexpr,
    COMPACT_RANK: tl.constexpr = 0,
    CURRENT=None,
    WRITE_CURRENT: tl.constexpr = False,
):
    h, b = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, 128)
    if APPEND:
        offset = (length - 1) % 16
        count = offset + 1
        ck = tl.load(CK + h * ckh + d * ckd).to(tl.float32)
        cv = tl.load(CV + h * cvh + d * cvd).to(tl.float32)
        tl.store(ACTIVE + h * 16 * 128 + offset * 128 + d, ck)
        tl.store(ACTIVE + (HEADS + h) * 16 * 128 + offset * 128 + d, cv)
        if WRITE_CURRENT:
            tl.store(CURRENT + h * 128 + d, ck)
            tl.store(CURRENT + (HEADS + h) * 128 + d, cv)
    else:
        count = tl.minimum(16, length - b * 16)
    sum_k = tl.full((128,), 0.0, tl.float32)
    sum_v = tl.full((128,), 0.0, tl.float32)
    # Fixed token order avoids different reduction trees for prefill and append.
    for t in tl.static_range(16):
        if APPEND:
            k = tl.load(ACTIVE + h * 16 * 128 + t * 128 + d).to(tl.float32)
            v = tl.load(ACTIVE + (HEADS + h) * 16 * 128 + t * 128 + d).to(tl.float32)
            k = tl.where(t == offset, ck, k)
            v = tl.where(t == offset, cv, v)
        else:
            k = tl.load(K + h * kh + (b * 16 + t) * kt + d * kd, t < count, other=0).to(tl.float32)
            v = tl.load(V + h * vh + (b * 16 + t) * vt + d * vd, t < count, other=0).to(tl.float32)
            if b == BLOCKS - 1:
                tl.store(ACTIVE + h * 16 * 128 + t * 128 + d, k)
                tl.store(ACTIVE + (HEADS + h) * 16 * 128 + t * 128 + d, v)
        sum_k += tl.where(t < count, k, 0.0)
        sum_v += tl.where(t < count, v, 0.0)
    mean_k, mean_v = sum_k / count, sum_v / count
    variance = tl.full((128,), 0.0, tl.float32)
    for t in tl.static_range(16):
        if APPEND:
            k = tl.load(ACTIVE + h * 16 * 128 + t * 128 + d).to(tl.float32)
            k = tl.where(t == offset, ck, k)
        else:
            k = tl.load(K + h * kh + (b * 16 + t) * kt + d * kd, t < count, other=0).to(tl.float32)
        centered = tl.where(t < count, k - mean_k, 0.0)
        variance += centered * centered
    variance /= count
    if COMPACT_RANK:
        tl.store(COORD + 1 + h * 128 + d, mean_k)
        _store_grouped(variance, COORD + 1 + HEADS * 128, h * COMPACT_RANK, COMPACT_RANK)
        tl.store(COORD + 1 + HEADS * (128 + COMPACT_RANK) + h * 128 + d, mean_v)
        if h == 0:
            tl.store(COORD, count.to(tl.float32))
    else:
        out = (h * BLOCKS + b) * 128 + d
        tl.store(COORD + out, mean_k)
        tl.store(COORD + HEADS * BLOCKS * 128 + out, variance)
        tl.store(COORD + 2 * HEADS * BLOCKS * 128 + out, mean_v)
        if h == 0:
            tl.store(COUNT + b, count.to(tl.float32))


def views(buffer, heads, blocks, rank):
    result, offset = {}, 0
    for name, shape in (
        ("count", (blocks,)),
        ("kbar", (heads, blocks, 128)),
        ("grouped_d", (heads, blocks, rank)),
        ("vbar", (heads, blocks, 128)),
    ):
        size = 1
        for n in shape:
            size *= n
        result[name] = buffer[offset : offset + size].view(shape)
        offset += size
    return result


def size(heads, blocks, rank):
    return blocks * (1 + heads * (256 + rank))


@triton.jit
def _compact(
    COORD,
    COUNT,
    OUT_COUNT,
    K,
    D,
    V,
    source_blocks: tl.constexpr,
    destination_blocks: tl.constexpr,
    heads: tl.constexpr,
    RANK: tl.constexpr,
    offset,
    COPY_BLOCKS: tl.constexpr,
):
    h, b = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, 128)
    src = (h * source_blocks + b) * 128 + d
    dst = (h * destination_blocks + offset + b) * 128 + d
    tl.store(K + dst, tl.load(COORD + src))
    tl.store(V + dst, tl.load(COORD + 2 * heads * source_blocks * 128 + src))
    variance = tl.load(COORD + heads * source_blocks * 128 + src)
    _store_grouped(variance, D, (h * destination_blocks + offset + b) * RANK, RANK)
    if h == 0:
        tl.store(OUT_COUNT + offset + b, tl.load(COUNT + b))


@triton.jit
def _scatter_update(
    SRC,
    DST,
    block,
    heads: tl.constexpr,
    capacity: tl.constexpr,
    rank: tl.constexpr,
    N: tl.constexpr,
):
    i = tl.arange(0, N)
    width = 1 + heads * (256 + rank)
    j = i - 1
    k_size = heads * 128
    d_size = heads * rank
    key_dst = capacity + (j // 128 * capacity + block) * 128 + j % 128
    var_j = j - k_size
    var_dst = (
        capacity + k_size * capacity + (var_j // rank * capacity + block) * rank + var_j % rank
    )
    val_j = j - k_size - d_size
    val_dst = (
        capacity
        + (k_size + d_size) * capacity
        + (val_j // 128 * capacity + block) * 128
        + val_j % 128
    )
    dst = tl.where(
        i == 0,
        block,
        tl.where(j < k_size, key_dst, tl.where(j < k_size + d_size, var_dst, val_dst)),
    )
    tl.store(DST + dst, tl.load(SRC + i, i < width, other=0), i < width)


class SummaryBase:
    """Immutable prefill summaries, shared by independent rank/budget cases."""

    def __init__(self, key, value):
        self.heads, self.length, self.width = key.shape
        if key.dtype != torch.bfloat16 or self.width != 128 or value.shape != key.shape:
            raise ValueError("CompKV requires BF16 K/V with head_dim=128")
        self.blocks = triton.cdiv(self.length, 16)
        self.coordinate = torch.empty(
            (3, self.heads, self.blocks, 128), device=key.device, dtype=torch.float32
        )
        self.count = torch.empty(self.blocks, device=key.device, dtype=torch.float32)
        self.active = torch.empty((2, self.heads, 16, 128), device=key.device, dtype=key.dtype)
        with torch.cuda.device(key.device):
            _summarize[(self.heads, self.blocks)](
                key,
                value,
                key,
                value,
                self.active,
                self.coordinate,
                self.count,
                *key.stride(),
                *value.stride(),
                0,
                0,
                0,
                0,
                self.length,
                HEADS=self.heads,
                BLOCKS=self.blocks,
                APPEND=False,
                num_warps=4,
                enable_fp_fusion=False,
            )


class Metadata:
    def __init__(self, base, rank, *, capacity=None):
        if rank not in (1, 2, 4, 8, 16, 32, 64, 128):
            raise ValueError("invalid CompKV variance group count")
        self.heads, self.length, self.rank = base.heads, base.length, rank
        self.capacity = max(base.blocks, capacity or triton.next_power_of_2(base.blocks + 8))
        self.buffer = torch.zeros(
            size(self.heads, self.capacity, rank), device=base.count.device, dtype=torch.float32
        )
        self.meta = views(self.buffer, self.heads, self.capacity, rank)
        self.active = base.active.clone()
        self.update = torch.empty(
            size(self.heads, 1, rank), device=base.count.device, dtype=torch.float32
        )
        with torch.cuda.device(base.count.device):
            _compact[(self.heads, base.blocks)](
                base.coordinate,
                base.count,
                self.meta["count"],
                self.meta["kbar"],
                self.meta["grouped_d"],
                self.meta["vbar"],
                base.blocks,
                self.capacity,
                self.heads,
                rank,
                0,
                base.blocks,
                num_warps=4,
                enable_fp_fusion=False,
            )

    @property
    def blocks(self):
        return triton.cdiv(self.length, 16)

    def append(self, key, value, *, publish=True, current=None):
        if self.length // 16 >= self.capacity:
            self.grow()
        with torch.cuda.device(key.device):
            _summarize[(self.heads, 1)](
                key,
                value,
                key,
                value,
                self.active,
                self.update,
                self.update,
                0,
                0,
                0,
                0,
                0,
                0,
                *key.stride(),
                *value.stride(),
                self.length + 1,
                HEADS=self.heads,
                BLOCKS=1,
                APPEND=True,
                COMPACT_RANK=self.rank,
                CURRENT=current,
                WRITE_CURRENT=current is not None,
                num_warps=4,
                enable_fp_fusion=False,
            )
            if publish:
                _scatter_update[(1,)](
                    self.update,
                    self.buffer,
                    self.length // 16,
                    self.heads,
                    self.capacity,
                    self.rank,
                    triton.next_power_of_2(self.update.numel()),
                    num_warps=4,
                )
            self.length += 1

    def grow(self):
        capacity = self.capacity * 2
        buffer = torch.zeros(
            size(self.heads, capacity, self.rank), device=self.buffer.device, dtype=torch.float32
        )
        meta = views(buffer, self.heads, capacity, self.rank)
        for name, old in self.meta.items():
            target = meta[name][: self.blocks] if name == "count" else meta[name][:, : self.blocks]
            source = old[: self.blocks] if name == "count" else old[:, : self.blocks]
            target.copy_(source)
        self.capacity, self.buffer, self.meta = capacity, buffer, meta
