#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import time

from benchmarks import latency as window

PROTOCOLS = dict(gpu="decode-e2e-gpu-resident-llama31-window256-hostwall-v1",
                 cpu_offload="decode-e2e-cpu-offload-llama31-window256-hostwall-v1")
BATCH_PROTOCOL = "decode-e2e-gpu-resident-llama31-batch-window256-hostwall-v1"
MAX_BATCH_TOKENS = 262144
STEPS = 256
LAYERS = 32
MEMORY = {"state", "allocator_resident", "peak_allocated", "peak_reserved"}


def parser():
    p = argparse.ArgumentParser(description="End-to-end CompKV decode latency (TPOT), GPU-resident or CPU-offload.")
    window.add_common(p)
    p.add_argument("--budget", nargs="+", type=int, choices=[256, 512, 1024, 2048], default=[512])
    p.add_argument("--batch-size", nargs="+", type=int, choices=[1, 2, 4, 8],
                   help="GPU-resident static batches; a length runs batch b when b*L <= 262144")
    return p


def cases(a, context):
    base = window.cases(a, context)
    if a.batch_size is None:
        return base
    return [dict(c, batch=b) for b in a.batch_size if b * context <= MAX_BATCH_TOKENS for c in base]


def key(case):
    return window.case_key(case) + (f"-n{case['batch']}" if "batch" in case else "")


def order(a, unit):
    return window.shuffled(cases(a, unit["context"]), unit)


def contract(a):
    matrix = [c for n in a.context for c in cases(a, n)]
    windows = len(a.seed) * a.rounds
    cfg = dict(
        protocol_id=PROTOCOLS[a.residency], residency_mode=a.residency,
        shape=dict(batch_size=1, query_heads=32, kv_heads=8, group=4, head_dim=128, layers=LAYERS),
        layers="all 32 layers run CompKV", **window.common_contract(a), cases=matrix,
        input="GPU standard-normal BF16 inputs_embeds through the pretrained model: torch.manual_seed(seed), "
              "then prompt (1, L-257, 4096) and future (257, 4096)",
        window="prefill L-257 tokens (dense, untimed); one untimed eager decode step compiles every launch; "
               "then 256 timed steps at lengths L-255..L",
        step="per layer: pre-attention CUDA Graph (input RMSNorm, Q/K/V projections, RoPE) -> attention step -> "
             "post-attention CUDA Graph (O projection, residual, RMSNorm, MLP, residual); then one Graph for the "
             "final RMSNorm, lm_head and greedy argmax",
        attention=("one CUDA Graph per (layer, exact length) holding the KV/summary append and the attention module"
                   if a.residency == "gpu" else
                   "host-driven offload step: current-token update, D2H, CPU writeback, summary H2D, selection, IDs "
                   "D2H, CPU gather, selected-page H2D, Exact, Mean, merge"),
        timer="record a ready event and wait on the host -> perf_counter_ns t0 -> stage this step's embedding and "
              "RoPE row -> every launch of the step -> record a done event and wait on the host -> t1",
        included=["embedding/RoPE row staging", "all 32 layers", "KV/summary append", "attention", "MLP",
                  "final norm", "lm_head", "argmax"],
        excluded=["tokenization", "embedding lookup (inputs_embeds)", "prefill", "compilation", "Graph capture",
                  "initialization"],
        metric="arithmetic mean host wall ms per decode step (TPOT) over all steps of a case",
        expected_steps_per_case=windows * STEPS, expected_steps=len(matrix) * windows * STEPS,
        expected_units=len(window.units(a)))
    if a.batch_size is not None:
        cfg.update(
            protocol_id=BATCH_PROTOCOL, shape=dict(cfg["shape"], batch_size="per case"), batch_sizes=a.batch_size,
            max_batch_tokens=MAX_BATCH_TOKENS,
            batch="static batch: the requests of a case have equal lengths and decode in lockstep; a length runs "
                  "batch b when b*L <= max_batch_tokens",
            input="request r: torch.manual_seed(seed + 1000*r), then prompt (1, L-257, 4096) and future (257, 4096) "
                  "GPU standard-normal BF16 inputs_embeds",
            attention="one CUDA Graph per (layer, exact length) holding every request: per request in order, its "
                      "KV/summary append and attention module",
            metric="arithmetic mean host wall ms per decode step of the whole batch (TPOT) over all steps of a case; "
                   "throughput = batch / TPOT tokens/s")
    return cfg


class Decoder:
    def __init__(self, torch, model, layers, residency, cos, sin, batch):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        self.torch, self.model, self.layers, self.residency, self.batch = torch, model, layers, residency, batch
        self.ops = [op for ops in layers for op in ops]
        self.rope_table = (cos, sin)
        self.rotate = apply_rotary_pos_emb
        device = cos.device
        self.hidden = torch.zeros((batch, 1, model.config.hidden_size), device=device, dtype=torch.bfloat16)
        self.residual = torch.empty_like(self.hidden)
        self.cos, self.sin = torch.empty_like(cos[:, :1]), torch.empty_like(sin[:, :1])
        self.query = torch.empty((batch, 32, 128), device=device, dtype=torch.bfloat16)
        self.output = torch.empty_like(self.query)
        self.kv = torch.empty((batch, 2, 8, 128), device=device, dtype=torch.bfloat16)
        self.key, self.value = self.kv[:, 0], self.kv[:, 1]
        for ops in layers:
            for request, op in enumerate(ops):
                op.bind(self, request)
        self.token = torch.empty((batch, 1), device=device, dtype=torch.long)
        self.pre_graphs, self.post_graphs, self.final_graph, self.attention_graphs = [], [], None, {}
        self.ready, self.done = torch.cuda.Event(), torch.cuda.Event()
        # A timing event after every Graph launch keeps back-to-back Graph launches from leaving the GPU idle.
        self.markers = [torch.cuda.Event(enable_timing=True) for _ in range(3 * len(layers) + 1)]
        for marker in self.markers:
            marker.record()

    def pre(self, index):
        layer, batch = self.model.model.layers[index], self.batch
        attn = layer.self_attn
        self.residual.copy_(self.hidden)
        x = layer.input_layernorm(self.hidden)
        q = attn.q_proj(x).view(batch, 1, 32, 128).transpose(1, 2)
        k = attn.k_proj(x).view(batch, 1, 8, 128).transpose(1, 2)
        v = attn.v_proj(x).view(batch, 1, 8, 128).transpose(1, 2)
        q, k = self.rotate(q, k, self.cos, self.sin)
        self.query.copy_(q.reshape(batch, 32, 128))
        self.key.copy_(k.reshape(batch, 8, 128))
        self.value.copy_(v.reshape(batch, 8, 128))

    def attention(self, index):
        for op in self.layers[index]:
            op.append_key_value()
            if self.residency == "gpu":
                op.core()
            else:
                op.offload_step()

    def post(self, index):
        layer = self.model.model.layers[index]
        hidden = self.residual + layer.self_attn.o_proj(self.output.view(self.batch, 1, -1))
        self.hidden.copy_(hidden + layer.mlp(layer.post_attention_layernorm(hidden)))

    def final(self):
        logits = self.model.lm_head(self.model.model.norm(self.hidden))
        self.token.copy_(logits.argmax(-1))

    def stage(self, embedding, row):
        self.hidden.copy_(embedding[:, None])
        self.cos.copy_(self.rope_table[0][:, row:row + 1])
        self.sin.copy_(self.rope_table[1][:, row:row + 1])

    def eager_step(self, embedding, row):
        self.stage(embedding, row)
        for index in range(len(self.layers)):
            self.pre(index)
            self.attention(index)
            self.post(index)
        self.final()

    def capture(self, lengths):
        import triton

        torch = self.torch
        lengths = list(lengths)
        original = [(op.length, op.blocks) for op in self.ops]
        try:
            for length in {triton.cdiv(n, 16): n for n in lengths}.values():
                for op in self.ops:
                    op.length, op.blocks = length, triton.cdiv(length, 16)
                    op.core()
                torch.cuda.synchronize()
        finally:
            for op, (length, blocks) in zip(self.ops, original):
                op.length, op.blocks = length, blocks
        pool = torch.cuda.graph_pool_handle()
        streams = [torch.cuda.Stream() for _ in range(self.batch + 1)]

        def graph(function, avoid=frozenset()):
            stream = next(s for s in streams if s.cuda_stream not in avoid)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                g.capture_begin(pool=pool)
                function()
                g.capture_end()
            return g

        self.pre_graphs = [graph(lambda i=i: self.pre(i)) for i in range(len(self.layers))]
        self.post_graphs = [graph(lambda i=i: self.post(i)) for i in range(len(self.layers))]
        self.final_graph = graph(self.final)
        if self.residency == "gpu":
            for index, ops in enumerate(self.layers):
                avoid = {op.aux.cuda_stream for op in ops}
                for length in lengths:
                    saved = [(op.length, op.blocks, op.state.length) for op in ops]
                    for op in ops:
                        self.at(op, length - 1)
                    try:
                        self.attention_graphs[index, length] = graph(lambda i=index: self.attention(i), avoid)
                    finally:
                        for op, (length_, blocks, state) in zip(ops, saved):
                            op.length, op.blocks, op.state.length = length_, blocks, state
        torch.cuda.synchronize()

    @staticmethod
    def at(op, length):
        op.length, op.blocks = length, -(-length // 16)
        op.state.length = length

    def graph_step(self, embedding, row):
        self.stage(embedding, row)
        markers = iter(self.markers)
        for index, ops in enumerate(self.layers):
            self.pre_graphs[index].replay()
            next(markers).record()
            if self.residency == "gpu":
                self.attention_graphs[index, ops[0].length + 1].replay()
                for op in ops:
                    self.at(op, op.length + 1)
            else:
                self.attention(index)
            next(markers).record()
            self.post_graphs[index].replay()
            next(markers).record()
        self.final_graph.replay()
        next(markers).record()

    def timed_step(self, embedding, row):
        self.ready.record()
        self.ready.synchronize()
        start = time.perf_counter_ns()
        self.graph_step(embedding, row)
        self.done.record()
        self.done.synchronize()
        return time.perf_counter_ns() - start

    def close(self):
        for g in [*self.pre_graphs, *self.post_graphs, *self.attention_graphs.values()]:
            g.reset()
        if self.final_graph is not None:
            self.final_graph.reset()
        self.pre_graphs, self.post_graphs, self.attention_graphs, self.final_graph = [], [], {}, None


def prefill_driver(case, residency):
    from kv_decode.compkv.attention import CompKVAttention, ModelDriver, dense_prefill
    from kv_decode.compkv_offload.paged import OffloadAttention, Staging

    class GraphAppend(CompKVAttention if residency == "gpu" else OffloadAttention):
        def bind(self, decoder, request):
            self.decoder, self.request = decoder, request
            self.query = decoder.query[request].view_as(self.query)
            self.output = self.work["output"] = decoder.output[request].view_as(self.output)

        def append_key_value(self):
            self.append(self.decoder.key[self.request], self.decoder.value[self.request])

    class PrefillDriver(ModelDriver):
        def __init__(self):
            super().__init__()
            self.staging = Staging() if residency == "cpu_offload" else None

        def attention(self, module, query, key, value):
            extra = {} if self.staging is None else dict(staging=self.staging)
            self.layers.setdefault(int(module.layer_idx), []).append(
                GraphAppend(query[0], key[0], value[0], case["budget"], case["rank"], **extra))
            return dense_prefill(query, key, value)

    return PrefillDriver()


def run_window(torch, model, case, seed, residency):
    length, batch = case["context"], case.get("batch", 1)
    hidden = model.config.hidden_size
    prompt_length = length - STEPS - 1
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    driver = prefill_driver(case, residency)
    decoder, futures = None, []
    try:
        for request in range(batch):
            torch.manual_seed(seed + 1000 * request)
            prompt = torch.randn(1, prompt_length, hidden, dtype=torch.bfloat16, device="cuda")
            futures.append(torch.randn(STEPS + 1, hidden, dtype=torch.bfloat16, device="cuda"))
            driver.bind(model.model)
            if request == 0:
                positions = torch.arange(length, device="cuda")[None]
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated() - prompt.untyped_storage().nbytes()
            model.model(inputs_embeds=prompt, position_ids=positions[:, :prompt_length], use_cache=False,
                        return_dict=False)
            del prompt
            driver.unbind()
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated() - base
        torch.cuda.empty_cache()
        future = torch.stack(futures, 1)
        del futures
        layers = [driver.layers[i] for i in range(model.config.num_hidden_layers)]
        ops = [op for layer in layers for op in layer]
        cos, sin = model.model.rotary_emb(future, positions[:, prompt_length:length])
        decoder = Decoder(torch, model, layers, residency, cos.contiguous(), sin.contiguous(), batch)
        decoder.eager_step(future[0], 0)
        torch.cuda.synchronize()
        prefilled = time.perf_counter()
        decoder.capture(range(length - STEPS + 1, length + 1))
        captured = time.perf_counter()
        wall_ns = []
        gc.collect()
        gc.disable()
        try:
            for step in range(STEPS):
                wall_ns.append(decoder.timed_step(future[step + 1], step + 1))
        finally:
            gc.enable()
        torch.cuda.synchronize()
        decoded = time.perf_counter()
        tokens = decoder.token.flatten().tolist()
        if len(wall_ns) != STEPS or min(wall_ns) <= 0 or any(op.length != length for op in ops) \
                or not torch.isfinite(decoder.output).all():
            raise ValueError(f"{key(case)}: incomplete window or nonfinite attention output")
        record = dict(case=case, wall_ns=wall_ns, last_token=tokens[0],
                      memory=dict(state=window.storage_bytes(torch, ops), allocator_resident=resident,
                                  peak_allocated=torch.cuda.max_memory_allocated(),
                                  peak_reserved=torch.cuda.max_memory_reserved()))
        seconds = dict(prefill=prefilled - started, capture=captured - prefilled, decode=decoded - captured)
    finally:
        driver.unbind()
        if decoder is not None:
            decoder.close()
        for layer in driver.layers.values():
            for op in layer:
                op.decoder = None
                op.close()
        driver.layers.clear()
    del driver, decoder, future, positions, layers, ops
    gc.collect()
    torch.cuda.empty_cache()
    record["allocated_after_release"] = torch.cuda.memory_allocated()
    return record, seconds


def worker(a):
    torch, meta = window.start_worker()
    unit = window.units(a)[a.unit]
    ordered = order(a, unit)
    print(json.dumps(dict(event="unit_started", index=a.unit, unit=unit, residency=a.residency, **meta)), flush=True)
    model = window.load_model(torch, a.model)

    def run(case, label):
        record, seconds = run_window(torch, model, case, unit["seed"], a.residency)
        print(json.dumps(dict(event="window", label=label, unit=a.unit, case=key(case), **seconds,
                              tpot_ms=sum(record["wall_ns"]) / STEPS / 1e6,
                              peak_allocated_gib=record["memory"]["peak_allocated"] / 2**30)), flush=True)
        return record

    with torch.inference_mode():
        run(ordered[0], "warmup")
        records = [run(case, "timed") for case in ordered]
    window.write_compact(a.output / "timing" / f"unit-{a.unit:03d}.json",
                         dict(complete=True, unit=unit, case_order=ordered, warmup_case=ordered[0], runtime=meta,
                              cases=records))


def validate_unit(a, index, data):
    window.check_unit(a, index, data, order(a, window.units(a)[index]))
    for item in data["cases"]:
        if len(item["wall_ns"]) != STEPS or any(type(v) is not int or v <= 0 for v in item["wall_ns"]):
            raise ValueError(f"unit {index}: {key(item['case'])} lacks 256 positive step times")
        if set(item["memory"]) != MEMORY or type(item["allocated_after_release"]) is not int:
            raise ValueError(f"unit {index}: {key(item['case'])} lacks its memory record")


def analyze(a, cfg):
    groups, indices = {}, set()
    for path in sorted((a.output / "timing").glob("unit-*.json")):
        index = int(path.stem.removeprefix("unit-"))
        data = json.loads(path.read_text())
        validate_unit(a, index, data)
        indices.add(index)
        for item in data["cases"]:
            group = groups.setdefault((key(item["case"]), window.hardware(data["runtime"])),
                                      dict(case=item["case"], hardware=window.hardware(data["runtime"]), total_ns=0,
                                           steps=0, peak=0))
            group["total_ns"] += sum(item["wall_ns"])
            group["steps"] += len(item["wall_ns"])
            group["peak"] = max(group["peak"], item["memory"]["peak_allocated"])
    rows = [dict(**g["case"], **dict(zip(("hostname", "gpu"), g["hardware"])), steps=g["steps"],
                 tpot_ms=g["total_ns"] / g["steps"] / 1e6, peak_allocated=g["peak"]) for g in groups.values()]
    for row in rows:
        if "batch" in row:
            row["tokens_per_s"] = row["batch"] / row["tpot_ms"] * 1e3
    rows.sort(key=lambda x: (window.hardware(x), x["context"], x.get("batch", 1), x["budget"]))
    per_case = {}
    for row in rows:
        per_case[key(row)] = per_case.get(key(row), 0) + row["steps"]
    observed = sum(per_case.values())
    complete = (indices == set(range(cfg["expected_units"])) and observed == cfg["expected_steps"]
                and all(per_case.get(key(c)) == cfg["expected_steps_per_case"] for c in cfg["cases"]))
    result = dict(protocol_id=cfg["protocol_id"], complete=complete, units=len(indices),
                  expected_units=cfg["expected_units"], observed_steps=observed, expected_steps=cfg["expected_steps"],
                  cases=rows)
    window.write_json(a.output / "analysis.json", result)
    if rows:
        window.write_csv(a.output / "latency.csv", rows)
    return result


def main():
    a = parser().parse_args()
    for values in (a.context, a.budget, a.seed, a.batch_size or []):
        if len(values) != len(set(values)):
            parser().error("duplicate values are not allowed")
    if a.batch_size is not None and a.residency != "gpu":
        parser().error("--batch-size runs GPU-resident only")
    if a.worker:
        worker(a)
        return
    cfg = contract(a)
    if a.check_only:
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
        return
    window.run(a, "benchmarks.decode_latency", cfg, validate_unit, analyze)


if __name__ == "__main__":
    main()
