import uuid

from .config import DEFAULT_CONFIG, SUPPORTED_CGF_GROUP_RANKS
from .methods import get_method


def torch_isfinite(value):
    import torch

    return bool(torch.isfinite(value).all().item())


def new_stats():
    stats = dict(
        attention_calls=0,
        selection_calls=0,
        nonfinite=0,
        cgf_mq_native_triton_calls=0,
        compkv_flashinfer_calls=0,
        compkv_implementation="compkv-shared-cuda-v1",
        compkv_residency="gpu",
    )
    for field in ("selected_blocks", "available_blocks", "selected_tokens", "available_tokens"):
        stats[field + "_min"] = stats[field + "_max"] = None
    return stats


def causal_lower_right(query_tokens, kv_tokens):
    """Keep SDPA's symbolic causal bias without allocating a dense mask."""
    import torch
    from torch.nn.attention.bias import CausalBias, CausalVariant

    bias = torch.Tensor.__new__(CausalBias)
    CausalBias.__init__(bias, CausalVariant.LOWER_RIGHT, query_tokens, kv_tokens)
    return bias


class AttentionEngine:
    def __init__(self, config=DEFAULT_CONFIG):
        self.config = config
        self.state = {}
        self.attention_name = "compkv_" + uuid.uuid4().hex

    def register(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register(self.attention_name, self.attention_forward)
        return self.attention_name

    def start_prefill(self, methods, *, prompt_lengths=None, method_seed=None):
        for method in methods:
            get_method(method)
        self.clear()
        self.state.update(phase="prefill", pending={}, prefill_layers={}, active_layers={})

    def finalize_prefill(self, cache):
        from .compkv.metadata import SummaryBase

        for layer, group in self.state.pop("pending").items():
            current = cache.layers[layer]
            self.state["prefill_layers"][layer] = (
                SummaryBase(current.keys[0], current.values[0]),
                group,
            )

    def start_decode(self, method_name, *, budget_tokens, cgf_group_rank=None, reserve_tokens=None):
        get_method(method_name)
        rank = cgf_group_rank or self.config.cgf_group_rank
        if rank not in SUPPORTED_CGF_GROUP_RANKS:
            raise ValueError("unsupported variance-group count")
        self.config.blocks_for_budget(budget_tokens)
        self.state.update(
            phase="decode",
            budget=budget_tokens,
            rank=rank,
            reserve=reserve_tokens or self.config.default_max_new_tokens,
            active_layers={},
            stats=new_stats(),
        )

    def record_nonfinite(self):
        self.state["stats"]["nonfinite"] += 1

    def finish_decode(self):
        result = dict(self.state["stats"])
        for core in self.state["active_layers"].values():
            core.close()
        self.state.update(phase="idle", active_layers={})
        return result

    def clear(self):
        for core in self.state.get("active_layers", {}).values():
            core.close()
        self.state.clear()

    def attention_forward(
        self,
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0,
        scaling=None,
        is_causal=None,
        **kwargs,
    ):
        import torch
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        if query.shape[0] != 1:
            raise ValueError("CompKV quality evaluation requires batch_size=1")
        phase = self.state.get("phase")
        layer = int(module.layer_idx)
        if phase == "prefill":
            self.state["pending"][layer] = query.shape[1] // key.shape[1]
            if is_causal is not False and key.shape[2] > query.shape[2]:
                out = torch.nn.functional.scaled_dot_product_attention(
                    query,
                    key,
                    value,
                    attn_mask=causal_lower_right(query.shape[2], key.shape[2]),
                    dropout_p=dropout,
                    scale=scaling,
                    is_causal=False,
                    enable_gqa=True,
                )
                return out.transpose(1, 2).contiguous(), None
            return sdpa_attention_forward(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                is_causal=is_causal,
                **kwargs,
            )
        if phase != "decode" or query.shape[2] != 1 or attention_mask is not None:
            raise ValueError("decode requires one unpadded appended token")
        from .compkv.resident import ResidentAttention

        base, group = self.state["prefill_layers"][layer]
        qg = query[0, :, 0].reshape(key.shape[1], group, 128)
        with torch.cuda.device(qg.device):
            if layer not in self.state["active_layers"]:
                blocks = (base.length + self.state["reserve"] + 15) // 16
                capacity = 1 << (blocks - 1).bit_length()
                self.state["active_layers"][layer] = ResidentAttention(
                    base,
                    qg,
                    budget=self.state["budget"],
                    rank=self.state["rank"],
                    config=self.config,
                    reserve=capacity * 16 - base.length,
                )
            core = self.state["active_layers"][layer]
            if key.shape[2] != core.state.length + 1:
                raise ValueError("decode must append exactly one token")
            out = core.step(qg, key[0], value[0])
        stats = self.state["stats"]
        for name in (
            "attention_calls",
            "selection_calls",
            "cgf_mq_native_triton_calls",
            "compkv_flashinfer_calls",
        ):
            stats[name] += 1
        length, blocks = core.state.length, core.state.blocks
        values = dict(
            selected_blocks=min(self.state["budget"] // 16, blocks),
            available_blocks=blocks,
            selected_tokens=min(length, self.state["budget"] - ((-length) % 16)),
            available_tokens=length,
        )
        for name, count in values.items():
            low, high = name + "_min", name + "_max"
            stats[low] = count if stats[low] is None else min(stats[low], count)
            stats[high] = count if stats[high] is None else max(stats[high], count)
        return out.reshape(1, 1, -1, 128), None
