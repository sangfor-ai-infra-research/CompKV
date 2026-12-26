from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .config import DEFAULT_CONFIG, DecodeConfig
from .engine import AttentionEngine, torch_isfinite
from .methods import get_method

PREFILL_CHUNK_TOKENS = 8192


def normalize_eos_ids(model, tokenizer) -> set[int]:
    eos = getattr(model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        return set()
    if isinstance(eos, int):
        return {eos}
    return {int(value) for value in eos}


def available_max_memory(headroom_gb: float) -> dict[int, str]:
    import torch

    max_memory = {}
    for gpu in range(torch.cuda.device_count()):
        free_bytes, _ = torch.cuda.mem_get_info(gpu)
        gib = max(0.0, free_bytes / 1024**3 - headroom_gb)
        max_memory[gpu] = f"{gib:.1f}GiB"
    if not max_memory:
        raise RuntimeError("model loading requires at least one CUDA GPU")
    return max_memory


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling controls applied to each recurrent decode step."""

    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if self.top_k < 0:
            raise ValueError("top_k must be nonnegative")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.min_p is not None and (not 0.0 <= self.min_p < 1.0):
            raise ValueError("min_p must be in [0, 1)")
        if self.seed is not None and (not 0 <= self.seed < 2**63):
            raise ValueError("seed must be in [0, 2**63)")

    @classmethod
    def from_generation_config(
        cls, generation_config, *, seed: int | None = None
    ) -> SamplingConfig:
        return cls(
            do_sample=bool(generation_config.do_sample),
            temperature=float(generation_config.temperature or 1.0),
            top_k=int(generation_config.top_k or 0),
            top_p=float(generation_config.top_p or 1.0),
            min_p=None
            if getattr(generation_config, "min_p", None) is None
            else float(generation_config.min_p),
            seed=seed,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "do_sample": self.do_sample,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "seed": self.seed,
        }


def _sampling_processors(sampling: SamplingConfig):
    from transformers import LogitsProcessorList
    from transformers.generation.logits_process import (
        MinPLogitsWarper,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    processors = LogitsProcessorList()
    if sampling.temperature != 1.0:
        processors.append(TemperatureLogitsWarper(sampling.temperature))
    if sampling.top_k:
        processors.append(TopKLogitsWarper(sampling.top_k))
    if sampling.top_p < 1.0:
        processors.append(TopPLogitsWarper(sampling.top_p))
    if sampling.min_p is not None and sampling.min_p > 0.0:
        processors.append(MinPLogitsWarper(sampling.min_p))
    return processors


def _crop_cache(cache, prompt_tokens: int) -> None:
    crop = getattr(cache, "crop", None)
    if crop is not None:
        crop(prompt_tokens)


def recurrent_generate(
    *,
    engine: AttentionEngine,
    model,
    cache,
    first_logits,
    max_new_tokens: int,
    eos_ids: set[int],
    embed_device,
    sampling: SamplingConfig | None = None,
    forbidden_token_ids: Iterable[int] = (),
    position_start: int | None = None,
    progress_interval_tokens: int | None = None,
    progress_callback: Callable[[int], None] | None = None,
) -> tuple[list[int], str, dict[str, Any]]:
    import torch

    sampling = SamplingConfig() if sampling is None else sampling
    forbidden_token_ids = tuple(sorted({int(token_id) for token_id in forbidden_token_ids}))
    processors = _sampling_processors(sampling) if sampling.do_sample else None
    generator = None
    if sampling.do_sample and sampling.seed is not None:
        generator = torch.Generator(device=first_logits.device)
        generator.manual_seed(sampling.seed)

    def choose_token(logits) -> int:
        if forbidden_token_ids:
            logits = logits.clone()
            logits[list(forbidden_token_ids)] = torch.finfo(logits.dtype).min
        if not sampling.do_sample:
            return int(logits.argmax(-1).item())
        scores = processors(
            torch.empty((1, 0), device=logits.device, dtype=torch.long), logits.unsqueeze(0)
        )
        probabilities = torch.softmax(scores, dim=-1)
        if not torch_isfinite(probabilities) or probabilities.sum() <= 0:
            engine.record_nonfinite()
            raise FloatingPointError("nonfinite sampling probabilities")
        return int(torch.multinomial(probabilities, 1, generator=generator).item())

    token = choose_token(first_logits)
    generated = [token]
    stop_reason = "eos" if token in eos_ids else "length"
    for _ in range(1, max_new_tokens):
        if token in eos_ids:
            break
        input_ids = torch.tensor([[token]], device=embed_device, dtype=torch.long)
        forward_kwargs = _forward_kwargs(model, input_ids, past_key_values=cache, use_cache=True)
        with torch.inference_mode():
            output = model(**forward_kwargs)
        if position_start is not None:
            position_start += 1
        logits = output.logits[0, -1].float()
        if not torch_isfinite(logits):
            engine.record_nonfinite()
            raise FloatingPointError("nonfinite decode logits")
        token = choose_token(logits)
        generated.append(token)
        if (
            progress_callback is not None
            and progress_interval_tokens is not None
            and (len(generated) % progress_interval_tokens == 0)
        ):
            progress_callback(len(generated))
        if token in eos_ids:
            stop_reason = "eos"
            break
    return (generated, stop_reason, engine.finish_decode())


@dataclass(frozen=True)
class DecodeResult:
    method: str
    method_label: str
    budget_tokens: int | None
    budget_blocks: int | None
    cgf_group_rank: int | None
    token_ids: list[int]
    text: str
    stop_reason: str
    stats: dict[str, Any]

    @property
    def generated_tokens(self) -> int:
        return len(self.token_ids)


class DecodeSession:
    """One prompt prefill reused by independent recurrent rollout configurations."""

    def __init__(
        self,
        runner: DecodeRunner,
        *,
        cache,
        first_logits,
        prompt_tokens: int,
        prompt_tokens_by_row: Sequence[int] | None = None,
        captured_methods: tuple[str, ...],
        batch_size: int = 1,
    ) -> None:
        self.runner = runner
        self.cache = cache
        self.first_logits = first_logits
        self.prompt_tokens = prompt_tokens
        self.prompt_tokens_by_row = tuple(
            [prompt_tokens]
            if prompt_tokens_by_row is None
            else (int(value) for value in prompt_tokens_by_row)
        )
        self.captured_methods = captured_methods
        self.batch_size = int(batch_size)
        if len(self.prompt_tokens_by_row) != self.batch_size:
            raise ValueError("prompt token counts differ from session batch size")
        self.closed = False

    def generate(
        self,
        method_name: str,
        *,
        budget_tokens: int | None = None,
        max_new_tokens: int | None = None,
        skip_special_tokens: bool = False,
        sampling: SamplingConfig | None = None,
        forbidden_token_ids: Iterable[int] = (),
        cgf_group_rank: int | None = None,
        progress_interval_tokens: int | None = None,
        progress_callback: Callable[[int], None] | None = None,
    ) -> DecodeResult:
        if self.batch_size != 1:
            raise ValueError("CompKV evaluation requires batch_size=1")
        method = get_method(method_name)
        if method.sparse and method_name not in self.captured_methods:
            raise ValueError(f"prefill did not capture state for {method_name}")
        if method.sparse and budget_tokens is None:
            raise ValueError(f"{method_name} requires budget_tokens")
        max_tokens = (
            self.runner.config.default_max_new_tokens
            if max_new_tokens is None
            else int(max_new_tokens)
        )
        if max_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.runner.context_limit and any(
            prompt_tokens + max_tokens > self.runner.context_limit
            for prompt_tokens in self.prompt_tokens_by_row
        ):
            raise ValueError(
                f"prompt + max_new_tokens exceeds the model context limit: max prompt {max(self.prompt_tokens_by_row)} + {max_tokens} > {self.runner.context_limit}"
            )

        _crop_cache(self.cache, self.prompt_tokens)
        self.runner.engine.start_decode(
            method_name,
            budget_tokens=budget_tokens,
            cgf_group_rank=cgf_group_rank,
            reserve_tokens=max_tokens,
        )
        generated, stop_reason, stats = recurrent_generate(
            engine=self.runner.engine,
            model=self.runner.model,
            cache=self.cache,
            first_logits=self.first_logits,
            max_new_tokens=max_tokens,
            eos_ids=self.runner.eos_ids,
            embed_device=self.runner.embed_device,
            sampling=sampling,
            forbidden_token_ids=forbidden_token_ids,
            position_start=self.prompt_tokens,
            progress_interval_tokens=progress_interval_tokens,
            progress_callback=progress_callback,
        )

        text = self.runner.tokenizer.decode(
            generated, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False
        )
        return DecodeResult(
            method=method.name,
            method_label=f"{method.label} (r={cgf_group_rank})"
            if cgf_group_rank is not None
            else method.label,
            budget_tokens=budget_tokens,
            budget_blocks=None
            if budget_tokens is None
            else self.runner.config.blocks_for_budget(budget_tokens),
            cgf_group_rank=cgf_group_rank,
            token_ids=generated,
            text=text,
            stop_reason=stop_reason,
            stats=stats,
        )

    def close(self) -> None:
        if not self.closed:
            self.runner.engine.clear()
            self.cache = None
            self.first_logits = None
            self.closed = True

    def __enter__(self) -> DecodeSession:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class DecodeRunner:
    """Loaded model plus reusable prefill and recurrent generation interface."""

    def __init__(
        self,
        model,
        tokenizer,
        engine: AttentionEngine,
        *,
        model_name_or_path: str,
        max_memory: dict[int, str],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.engine = engine
        self.config = engine.config
        self.model_name_or_path = model_name_or_path
        self.max_memory = max_memory
        self.embed_device = model.get_input_embeddings().weight.device
        self.context_limit = int(
            getattr(self.config, "runtime_context_tokens", None)
            or getattr(model.config, "max_position_embeddings", 0)
        )
        if not self.context_limit:
            text_config = getattr(model.config, "text_config", None)
            self.context_limit = int(getattr(text_config, "max_position_embeddings", 0))
        if not self.context_limit:
            self.context_limit = int(getattr(model.config, "seq_length", 0))
        self.eos_ids = normalize_eos_ids(model, tokenizer)

    @classmethod
    def from_pretrained(
        cls,
        config: DecodeConfig = DEFAULT_CONFIG,
        *,
        model_name_or_path: str | None = None,
        headroom_gb: float | None = None,
        deterministic: bool = True,
    ) -> DecodeRunner:
        import torch

        if deterministic:
            torch.use_deterministic_algorithms(True)
        resolved_model = config.resolve_model(model_name_or_path)
        engine = AttentionEngine(config)
        model, tokenizer, max_memory = load_model_and_tokenizer(
            engine,
            model_name_or_path=resolved_model,
            headroom_gb=config.headroom_gb if headroom_gb is None else headroom_gb,
        )
        return cls(
            model, tokenizer, engine, model_name_or_path=resolved_model, max_memory=max_memory
        )

    def prefill_ids(
        self, input_ids, *, methods: Iterable[str] | None = None, method_seed: int | None = None
    ) -> DecodeSession:
        import torch

        method_names = self.config.methods if methods is None else tuple(methods)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("input_ids must contain one shared prompt")
        input_ids = input_ids.to(self.embed_device)
        prompt_tokens = int(input_ids.shape[1])
        if self.context_limit and prompt_tokens >= self.context_limit:
            raise ValueError(
                f"prompt has {prompt_tokens} tokens, model limit is {self.context_limit}"
            )
        self.engine.start_prefill(
            method_names, prompt_lengths=(prompt_tokens,), method_seed=method_seed
        )
        with torch.inference_mode():
            if prompt_tokens <= PREFILL_CHUNK_TOKENS:
                prefill = self.model(**_forward_kwargs(self.model, input_ids, use_cache=True))
            else:
                prefill = None
                cache = None
                for start in range(0, prompt_tokens, PREFILL_CHUNK_TOKENS):
                    chunk = input_ids[:, start : start + PREFILL_CHUNK_TOKENS]
                    forward_kwargs = _forward_kwargs(self.model, chunk, use_cache=True)
                    if cache is not None:
                        forward_kwargs["past_key_values"] = cache
                    prefill = self.model(**forward_kwargs)
                    cache = prefill.past_key_values
        if prefill is None:
            raise RuntimeError("chunked prefill produced no model output")
        cache = prefill.past_key_values
        self.engine.finalize_prefill(cache)
        first_logits = prefill.logits[0, -1].float()
        if not torch_isfinite(first_logits):
            self.engine.clear()
            raise FloatingPointError("nonfinite prefill logits")
        session = DecodeSession(
            self,
            cache=cache,
            first_logits=first_logits,
            prompt_tokens=prompt_tokens,
            prompt_tokens_by_row=(prompt_tokens,),
            captured_methods=method_names,
        )
        return session

    def prefill_text(
        self,
        prompt: str,
        *,
        methods: Iterable[str] | None = None,
        add_special_tokens: bool = True,
        method_seed: int | None = None,
    ) -> DecodeSession:
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special_tokens)
        return self.prefill_ids(encoded["input_ids"], methods=methods, method_seed=method_seed)


def _forward_kwargs(model, input_ids, **kwargs):
    return {"input_ids": input_ids, "logits_to_keep": 1, **kwargs}


def load_model_and_tokenizer(engine, *, model_name_or_path, headroom_gb):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    attention_name = engine.register()
    max_memory = available_max_memory(headroom_gb)
    model_config = AutoConfig.from_pretrained(model_name_or_path)
    expected = {
        "llama31_8b_instruct": ("llama", 32, 32),
        "qwen3_8b": ("qwen3", 36, 32),
        "qwen3_32b": ("qwen3", 64, 64),
    }[engine.config.model_profile]
    if (
        (model_config.model_type, model_config.num_hidden_layers, model_config.num_attention_heads)
        != expected
        or model_config.num_key_value_heads != 8
        or model_config.head_dim != 128
    ):
        raise ValueError("checkpoint does not match the selected model profile")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if os.environ.get("COMPKV_QWEN_YARN") == "1":
        rope_theta = float(model_config.rope_parameters["rope_theta"])
        model_config.max_position_embeddings = 131072
        model_config.rope_parameters = {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
            "rope_theta": rope_theta,
        }
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        config=model_config,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        attn_implementation=attention_name,
    )
    if any(parameter.device.type != "cuda" for parameter in model.parameters()):
        raise RuntimeError("model weights must fit on the assigned GPUs; increase worker GPUs")
    if not hasattr(model, "hf_device_map"):
        model.hf_device_map = {
            name: str(parameter.device) for name, parameter in model.named_parameters()
        }
    model.eval()
    return model, tokenizer, max_memory
