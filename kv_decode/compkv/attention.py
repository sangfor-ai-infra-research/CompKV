from functools import cache
import os
from pathlib import Path
from types import MethodType

import torch
import triton
import triton.language as tl

from .metadata import Metadata, SummaryBase

ROOT = Path(__file__).resolve().parent
CUDA_FLAGS = ["-O3", "-std=c++17", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
              "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"]


def build_directory(name):
    path = Path(os.environ.get("COMPKV_BUILD_DIR", str(Path.home() / ".cache/compkv/build"))) / name
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


@cache
def load_attention_extension():
    from torch.utils.cpp_extension import load

    return load(name="compkv_attention_ext", sources=[str(ROOT / "attention.cu")], extra_cuda_cflags=CUDA_FLAGS,
                build_directory=build_directory("attention"), verbose=True)


@cache
def load_exact_extension():
    from torch.utils.cpp_extension import load

    return load(name="compkv_paged_exact_ext", sources=[str(ROOT / "paged_exact.cu")],
                extra_include_paths=[str(ROOT / "vendor/include")], extra_cuda_cflags=CUDA_FLAGS,
                build_directory=build_directory("paged_exact"), verbose=True)


@cache
def exact_plan(heads, pages, fp32, device):
    return (load_exact_extension().PagedPlan(heads, pages, fp32, device),
            torch.tensor([0, pages - 1], dtype=torch.int32, device=f"cuda:{device}"))


@triton.jit(do_not_specialize=["start", "tokens", "kh", "kt", "kd", "vh", "vt", "vd"])
def _write_pages(K, V, P, start, tokens, kh, kt, kd, vh, vt, vd, H: tl.constexpr, TILE: tl.constexpr):
    x = tl.program_id(0) * TILE + tl.arange(0, TILE)
    d, h, t = x % 128, (x // 128) % H, x // (H * 128)
    p, offset = (start + t) // 16, (start + t) % 16
    dst = ((p * 2 * 16 + offset) * H + h) * 128 + d
    valid = t < tokens
    tl.store(P + dst, tl.load(K + h * kh + t * kt + d * kd, valid, other=0), valid)
    tl.store(P + dst + 16 * H * 128, tl.load(V + h * vh + t * vt + d * vd, valid, other=0), valid)


def adaptive_pages(blocks):
    return 32 if blocks <= 2304 else 64 if blocks <= 4608 else 128


def workspace(q, capacity, budget, compensate):
    h, g, d = q.shape
    cap = triton.next_power_of_2(capacity)
    splits = triton.cdiv(cap, 32) if compensate else 1

    def empty(shape, dtype=torch.float32):
        return torch.empty(shape, device=q.device, dtype=dtype)

    return dict(
        mean=empty((h, g, cap)) if compensate else None,
        mass=empty((h, g, cap)) if compensate else None,
        diag=empty((h, g, cap)) if compensate else None,
        score=empty((h, cap)), mask=empty((h, cap), torch.bool),
        ids=empty((h, (budget or 16) // 16), torch.int32),
        partial_max=empty((h * g, splits)), partial_sum=empty((h * g, splits)),
        partial_out=empty((h * g, splits, d)), exact_output=empty(q.shape),
        exact_lse=empty(q.shape[:2]), output=torch.empty_like(q),
    )


class CompKVAttention:
    def __init__(self, query, key, value, budget, rank=4, *, dense=False, reserve=256):
        h, length, d = key.shape
        group = query.shape[0] // h
        if (h, group, d, rank) != (8, 4, 128, 4):
            raise ValueError("the latency kernels support GQA4 with head_dim 128 and r=4")
        self.dense, self.budget, self.rank = dense, budget, rank
        self.heads, self.group = h, group
        self.length, self.capacity = length, triton.cdiv(length + reserve, 16)
        self.pages = torch.zeros((self.capacity, 2, 16, h, d), device=key.device, dtype=key.dtype)
        self._write(key, value, 0)
        self.blocks = triton.cdiv(length, 16)
        self.query = query[:, -1].reshape(h, group, d).clone(memory_format=torch.contiguous_format)
        self.work = workspace(self.query, self.capacity, budget, not dense)
        self.output = self.work["output"]
        self.aux = torch.cuda.Stream(device=key.device)
        device = key.device.index
        if dense:
            self.ids = torch.arange(self.capacity, device=key.device, dtype=torch.int32).expand(h, -1).contiguous()
            for pages in range(self.blocks, self.capacity + 1):
                exact_plan(h, pages, False, device)
            return
        if self.capacity <= budget // 16:
            raise ValueError("the context must exceed the budget")
        self.state = Metadata(SummaryBase(key, value), rank, capacity=self.capacity)
        self.meta, self.ids = self.state.meta, self.work["ids"]
        self.keys = torch.empty(h * self.capacity, device=key.device, dtype=torch.int64)
        self.partial = torch.empty((h * group, triton.cdiv(self.capacity, 8), 2), device=key.device)
        self.correction = dict(maximum=torch.empty(h * group, device=key.device),
                               denominator=torch.empty(h * group, device=key.device),
                               numerator=torch.empty((h * group, d), device=key.device))
        self.ext = load_attention_extension()
        self.schedule = self.ext.Schedule(device)
        self.mean_pages = adaptive_pages(self.blocks)
        self.joint_plans = {}
        for count in sorted({min(budget // 16, n) for n in range(self.blocks, self.capacity + 1)}):
            plan, indptr = exact_plan(h, count, True, device)
            pieces = plan.partitions
            if pieces:
                data = plan.partial_buffer.view(torch.float32)
                output = data[:pieces * 32 * 128].view(pieces, 32, 128)
                lse = data[pieces * 32 * 128:pieces * 32 * 129].view(pieces, 32)
            else:
                output = self.work["exact_output"].view(1, 32, 128)
                lse = self.work["exact_lse"].view(1, 32)
            self.joint_plans[count] = plan, indptr, output, lse

    def _write(self, key, value, start):
        _write_pages[(triton.cdiv(key.shape[1] * self.heads * 128, 256),)](
            key, value, self.pages, start, key.shape[1], *key.stride(), *value.stride(),
            H=self.heads, TILE=256, num_warps=4,
        )

    def append(self, key, value):
        self._write(key[:, None], value[:, None], self.length)
        if not self.dense:
            self.state.append(key, value)
        self.length += 1
        self.blocks = triton.cdiv(self.length, 16)

    def score(self):
        m, w = self.meta, self.work
        self.ext.stats(self.query, m["kbar"], m["grouped_d"], m["count"], w["mean"], w["mass"], w["diag"],
                       self.partial, self.blocks)

    def select(self):
        m, w = self.meta, self.work
        self.ext.select(self.partial, w["mass"], w["diag"], m["count"], w["score"], self.keys, w["mask"], w["ids"],
                        self.blocks)

    def all_mean(self):
        m, w = self.meta, self.work
        self.ext.all_mean(m["count"], m["vbar"], w["mean"], w["partial_max"], w["partial_sum"], w["partial_out"],
                          self.blocks, self.mean_pages)

    def selected_mean(self):
        m, w, c = self.meta, self.work, self.correction
        self.ext.mean_finish(w["ids"], m["count"], m["vbar"], w["mean"], w["partial_max"], w["partial_sum"],
                             w["partial_out"], triton.cdiv(self.blocks, self.mean_pages), c["maximum"],
                             c["denominator"], c["numerator"])

    def exact(self):
        if self.dense:
            plan, indptr = exact_plan(self.heads, self.blocks, False, self.query.device.index)
            plan.run(self.query, self.pages, self.ids, indptr, self.output, self.work["exact_lse"], self.length)
            return
        plan, indptr, _, _ = self.joint_plans[min(self.budget // 16, self.blocks)]
        (plan.run_partial if plan.partitions else plan.run)(
            self.query, self.pages, self.ids, indptr, self.work["exact_output"], self.work["exact_lse"], self.length)

    def merge(self):
        _, _, output, lse = self.joint_plans[min(self.budget // 16, self.blocks)]
        c = self.correction
        self.ext.merge(output, lse, c["maximum"], c["denominator"], c["numerator"], self.work["output"])

    def core(self):
        if self.dense:
            self.exact()
            return self.output
        if self.blocks <= self.budget // 16:
            raise ValueError("the context must exceed the budget")
        self.score()
        self.schedule.run(self.select, self.all_mean, self.selected_mean, self.exact, self.merge,
                          self.aux.cuda_stream)
        return self.output

    def close(self):
        self.aux.synchronize()


def dense_prefill(query, key, value):
    output, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        query, key, value, dropout_p=0.0, is_causal=True, return_debug_mask=False, scale=128**-0.5)
    return output.transpose(1, 2).contiguous()


def attention_forward(module, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None,
                      **kwargs):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    if past_key_values is not None:
        raise ValueError("the latency driver owns the KV cache; use_cache must be False")
    shape = (*hidden_states.shape[:-1], -1, module.head_dim)
    q = module.q_proj(hidden_states).view(shape).transpose(1, 2)
    k = module.k_proj(hidden_states).view(shape).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    output = module._compkv_driver.attention(module, q, k, v)
    return module.o_proj(output.reshape(*hidden_states.shape[:-1], -1).contiguous()), None


class ModelDriver:
    def __init__(self):
        self.layers, self.originals = {}, []

    def bind(self, model):
        for layer in model.layers:
            module = layer.self_attn
            self.originals.append((module, module.forward))
            module._compkv_driver = self
            module.forward = MethodType(attention_forward, module)

    def unbind(self):
        for module, forward in self.originals:
            module.forward = forward
            module._compkv_driver = None
        self.originals.clear()
