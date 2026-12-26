#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from functools import partial
import gc
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import types

PROTOCOLS = dict(gpu="attention-gpu-resident-llama31-window256-hostwall-v1",
                 cpu_offload="attention-cpu-offload-llama31-window256-hostwall-v1")
METHODS = ("cgf_mq_native",)
STEPS = 256
LAYERS = list(range(2, 32))
KV = {"pages", "host_pages"}
STATE = {"meta", "state", "host_summary"}
MEMORY = {"state", "allocator_resident", "capture", "peak_allocated", "peak_reserved"}
CATEGORIES = dict(gpu={"kv_pages", "method_state", "workspace"},
                  cpu_offload={"kv_pages", "method_state", "workspace", "host_kv_pages", "host_method_state",
                               "host_workspace"})


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def write_compact(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))
    temporary.replace(path)


def case_key(case):
    return f"L{case['context']}-{case['method']}-b{case['budget']}-r{case['rank']}"


def parser():
    p = argparse.ArgumentParser(description="Single-layer CompKV attention latency, GPU-resident or CPU-offload.")
    add_common(p)
    p.add_argument("--budget", nargs="+", type=int, choices=[256, 512, 1024, 2048], default=[256, 512, 1024, 2048])
    return p


def add_common(p):
    p.add_argument("--output-dir", "--output", dest="output", type=Path, required=True)
    p.add_argument("--residency", choices=["gpu", "cpu_offload"], default="gpu")
    p.add_argument("--model-profile", choices=["llama31_8b_instruct"], default="llama31_8b_instruct")
    p.add_argument("--model", default="models/Llama-3.1-8B-Instruct")
    p.add_argument("--method", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--context", nargs="+", type=int, choices=[32768, 65536, 131072], default=[32768, 65536, 131072],
                   help="window endpoint L")
    p.add_argument("--cgf-group-rank", nargs="+", type=int, choices=[4], default=[4])
    p.add_argument("--seed", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--num-gpus", type=int, help="use the first N visible GPUs (default: all); one unit per GPU")
    p.add_argument("--phase", choices=["measure", "analyze"], default="measure")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--unit", type=int, help=argparse.SUPPRESS)


def cases(a, context):
    return [dict(context=context, method=m, budget=b, rank=r)
            for m in a.method for b in a.budget for r in a.cgf_group_rank]


def units(a):
    return [dict(context=n, seed=s, round=r) for r in range(a.rounds) for n in a.context for s in a.seed]


def shuffled(ordered, unit):
    random.Random(7001 + unit["seed"] * 101 + unit["round"]).shuffle(ordered)
    shift = unit["round"] % len(ordered)
    return ordered[shift:] + ordered[:shift]


def order(a, unit):
    return shuffled(cases(a, unit["context"]), unit)


def common_contract(a):
    return dict(
        model_profile=a.model_profile, model=a.model, contexts=a.context, budgets=a.budget, methods=a.method,
        compkv_rank=a.cgf_group_rank, seeds=a.seed, rounds=a.rounds, steps=STEPS,
        units="one process per (round, length, seed); index = round*len(contexts)*len(seeds) "
              "+ context_index*len(seeds) + seed_index; each process runs alone on one GPU and its NUMA-local cores",
        case_order="random.Random(7001 + seed*101 + round).shuffle(cases of the length), "
                   "then left-rotate by round % len(cases)",
        warmup="after model load, one untimed window of the first case in the process order",
        gc="collect, then disable cyclic GC during each decode window",
        threads=dict(torch=4, interop=1), allocator="PYTORCH_ALLOC_CONF=expandable_segments:True",
        cpu_binding="numactl: 8 physical cores and the memory of the GPU's NUMA node",
        block=16, sink_blocks=1, recent_blocks=2, forced_inside_budget=True,
        qkv_dtype="bfloat16", summaries_dtype="float32", output_dtype="bfloat16",
        exact="FlashInfer paged sparse decode with native GQA4",
        compkv="r=4 variance groups, per-query-head normalization then KV-group sum; warp-tile statistics, fused "
               "exact radix Top-K with forced tail, programmatic dependent launch, Mean over all pages beside "
               "selection with the selected pages subtracted, one FP32 Exact+Mean merge")


def contract(a):
    matrix = [c for n in a.context for c in cases(a, n)]
    windows = len(a.seed) * a.rounds
    per_window = STEPS * len(LAYERS)
    cfg = dict(
        protocol_id=PROTOCOLS[a.residency], residency_mode=a.residency,
        shape=dict(batch_size=1, query_heads=32, kv_heads=8, group=4, head_dim=128, layers=32),
        **common_contract(a), cases=matrix,
        input="GPU standard-normal BF16 inputs_embeds through the pretrained model: torch.manual_seed(seed), "
              "then prompt (1, L-256, 4096) and future (256, 4096)",
        window="prefill L-256 tokens (dense, untimed); decode 256 steps at lengths L-255..L; every step timed",
        measured_layers=LAYERS, first_two_layers="dense attention, untimed",
        metric="arithmetic mean host wall us over all calls of a case",
        expected_calls_per_window=per_window, expected_calls_per_case=windows * per_window,
        expected_calls=len(matrix) * windows * per_window, expected_units=len(units(a)))
    if a.residency == "gpu":
        cfg.update(
            timer="record a ready event and wait on the host -> steady_clock t0 -> launch the layer's CUDA Graph "
                  "for the exact length -> record a done event and wait on the host -> t1",
            graph="one CUDA Graph per (layer, exact length), captured after prefill and uploaded before timing",
            scope="attention module: scoring, per-query-head normalization, Top-K, Exact, Mean compensation, merge",
            excluded=["query staging", "KV append", "summary update", "QKV/output projections", "RoPE", "MLP",
                      "prefill", "compilation", "Graph capture", "initialization"],
            residency="GPU paged KV, summaries, IDs and workspaces")
    else:
        cfg.update(
            timer="record a ready event and wait on the host -> perf_counter_ns t0 -> current-token update, D2H "
                  "and CPU writeback -> offload attention -> record a done event and wait on the host -> t1",
            scope="complete CPU-offload attention step: current-token update, D2H, CPU writeback, summary H2D, "
                  "scoring, normalization, Top-K, IDs D2H, CPU gather, selected-page H2D, Exact, Mean, merge",
            excluded=["query staging", "QKV/output projections", "RoPE", "MLP", "prefill", "compilation",
                      "initialization"],
            residency="pinned CPU paged KV and block summaries; selection statistics H2D on the main stream, mean "
                      "values H2D on the auxiliary stream; the active block stays on the GPU",
            gather="CPU OpenMP copies of the selected pages into slots 0..K-1, then one H2D")
    return cfg


def classes(residency):
    import torch
    from kv_decode.compkv.attention import CompKVAttention, ModelDriver, dense_prefill, load_attention_extension
    from kv_decode.compkv_offload.paged import OffloadAttention, Staging

    class WindowStep(CompKVAttention):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.wall = load_attention_extension().wall_graph
            self.wall_events = (torch.cuda.Event(), torch.cuda.Event())
            for event in self.wall_events:
                event.record()
            self.wall_args = (*(event.cuda_event for event in self.wall_events), self.query.device.index)
            self.wall_ns, self.graphs, self.graph_execs = [], {}, {}

        def step(self, query, key, value, *, timed):
            query = query.reshape(self.heads, self.group, 128)
            if timed:
                self.query.copy_(query)
            else:
                self.query = query.contiguous()
            self.append(key, value)
            if timed:
                self.wall_ns.append(self.wall(self.graph_execs[self.length], *self.wall_args))
            else:
                self.core()
            return self.output

        def close(self):
            super().close()
            for graph in self.graphs.values():
                graph.reset()
            self.graphs.clear()
            self.graph_execs.clear()

    class OffloadStep(OffloadAttention):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ready = torch.cuda.Event()
            self.wall_ns = []

        def step(self, query, key, value, *, timed):
            self.query = query.reshape(self.heads, self.group, 128).contiguous()
            if timed:
                self.ready.record()
                self.ready.synchronize()
                start = time.perf_counter_ns()
            self.append(key, value)
            self.offload_step()
            self.done.synchronize()
            if timed:
                self.wall_ns.append(time.perf_counter_ns() - start)
            return self.output

    class WindowDriver(ModelDriver):
        def __init__(self, case):
            super().__init__()
            self.case = case
            self.staging = Staging() if residency == "cpu_offload" else None

        def attention(self, module, query, key, value):
            layer = int(module.layer_idx)
            if query.shape[2] > 1:
                extra = {} if self.staging is None else dict(staging=self.staging)
                layer_class = WindowStep if self.staging is None else OffloadStep
                self.layers[layer] = layer_class(query[0], key[0], value[0], self.case["budget"], self.case["rank"],
                                                 dense=layer < 2, **extra)
                return dense_prefill(query, key, value)
            out = self.layers[layer].step(query[0, :, 0], key[0, :, 0], value[0, :, 0], timed=layer >= 2)
            return out.reshape(1, 1, 32, 128)

        def close(self):
            for op in self.layers.values():
                op.close()

    return WindowDriver


def capture_window(torch, ops, lengths):
    import triton

    lengths = list(lengths)
    original = [(op.length, op.blocks) for op in ops]
    try:
        for length in {triton.cdiv(n, 16): n for n in lengths}.values():
            for op in ops:
                op.length, op.blocks = length, triton.cdiv(length, 16)
                op.core()
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        streams = (torch.cuda.Stream(), torch.cuda.Stream())
        for length in lengths:
            for op in ops:
                op.length, op.blocks = length, triton.cdiv(length, 16)
                stream = streams[streams[0].cuda_stream == op.aux.cuda_stream]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    graph.capture_begin(pool=pool)
                    op.core()
                    graph.capture_end()
                op.graphs[length] = graph
                op.graph_execs[length] = graph.raw_cuda_graph_exec()
        for length in lengths:
            for op in ops:
                op.wall(op.graph_execs[length], *op.wall_args)
    finally:
        for op, (length, blocks) in zip(ops, original):
            op.length, op.blocks = length, blocks


def warm_window(torch, ops, lengths):
    import triton

    original = [(op.length, op.blocks) for op in ops]
    try:
        for length in {triton.cdiv(n, 16): n for n in lengths}.values():
            for op in ops:
                op.length, op.blocks = length, triton.cdiv(length, 16)
                op.core()
                op.done.record()
                op.done.synchronize()
    finally:
        for op, (length, blocks) in zip(ops, original):
            op.length, op.blocks = length, blocks


def storage_bytes(torch, ops):
    found, seen = {}, {id(op) for op in ops}

    def visit(value, category):
        if isinstance(value, torch.Tensor):
            if value.is_cuda or value.is_pinned():
                storage = value.untyped_storage()
                prefix = "" if value.is_cuda else "host_"
                found.setdefault((value.is_cuda, storage.data_ptr()), (prefix + category, storage.nbytes()))
            return
        if id(value) in seen or isinstance(value, (str, bytes, int, float, type, types.ModuleType)) or value is None:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, (list, tuple)):
            children = value
        elif isinstance(value, partial):
            children = (*value.args, *value.keywords.values())
        elif isinstance(value, types.FunctionType):
            children = [cell.cell_contents for cell in value.__closure__ or ()]
        elif type(value).__module__.startswith(("kv_decode", "types")):
            children = vars(value).values()
        else:
            children = [getattr(value, "partial_buffer")] if hasattr(value, "partial_buffer") else []
        for child in children:
            visit(child, category)

    for category, wanted in (("kv_pages", KV.__contains__), ("method_state", STATE.__contains__),
                             ("workspace", lambda name: name not in KV | STATE)):
        for op in ops:
            for name, value in vars(op).items():
                if wanted(name):
                    visit(value, category)
    totals = {name: 0 for name in sorted({c for c, _ in found.values()} | {"kv_pages", "method_state", "workspace"})}
    for category, nbytes in found.values():
        totals[category] += nbytes
    return totals


def run_window(torch, model, case, seed, residency):
    length = case["context"]
    hidden = model.config.hidden_size
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    torch.manual_seed(seed)
    prompt = torch.randn(1, length - STEPS, hidden, dtype=torch.bfloat16, device="cuda")
    future = torch.randn(STEPS, hidden, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(length, device="cuda")[None]
    driver = classes(residency)(case)
    driver.bind(model)
    try:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated() - prompt.untyped_storage().nbytes()
        model(inputs_embeds=prompt, position_ids=positions[:, :length - STEPS], use_cache=False, return_dict=False)
        del prompt
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated() - base
        ops = [driver.layers[layer] for layer in LAYERS]
        prefilled = time.perf_counter()
        free, allocated, reserved = (torch.cuda.mem_get_info()[0], torch.cuda.memory_allocated(),
                                     torch.cuda.memory_reserved())
        if residency == "gpu":
            capture_window(torch, ops, range(length - STEPS + 1, length + 1))
        else:
            warm_window(torch, list(driver.layers.values()), range(length - STEPS + 1, length + 1))
        torch.cuda.synchronize()
        captured = time.perf_counter()
        capture = dict(allocated=torch.cuda.memory_allocated() - allocated,
                       reserved=torch.cuda.memory_reserved() - reserved, driver=free - torch.cuda.mem_get_info()[0])
        gc.collect()
        gc.disable()
        try:
            for step in range(STEPS):
                model(inputs_embeds=future[step].view(1, 1, hidden),
                      position_ids=positions[:, length - STEPS + step:length - STEPS + step + 1], use_cache=False,
                      return_dict=False)
        finally:
            gc.enable()
        torch.cuda.synchronize()
        decoded = time.perf_counter()
        if any(len(op.wall_ns) != STEPS or op.length != length or min(op.wall_ns) <= 0 for op in ops) \
                or not all(torch.isfinite(op.output).all() for op in driver.layers.values()):
            raise ValueError(f"{case_key(case)}: incomplete window or nonfinite attention output")
        record = dict(case=case, wall_ns=[[op.wall_ns[s] for op in ops] for s in range(STEPS)],
                      memory=dict(state=storage_bytes(torch, ops), allocator_resident=resident, capture=capture,
                                  peak_allocated=torch.cuda.max_memory_allocated(),
                                  peak_reserved=torch.cuda.max_memory_reserved()))
        seconds = dict(prefill=prefilled - started, capture=captured - prefilled, decode=decoded - captured)
    finally:
        driver.close()
        driver.unbind()
        driver.layers.clear()
    del driver, ops, future, positions
    gc.collect()
    torch.cuda.empty_cache()
    record["allocated_after_release"] = torch.cuda.memory_allocated()
    return record, seconds


def runtime(torch):
    import transformers
    import triton

    props = torch.cuda.get_device_properties(0)
    bus = f"{props.pci_domain_id:08x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0".upper()
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", bus],
                                     text=True).strip()
    return dict(hostname=platform.node(), gpu=torch.cuda.get_device_name(0), pci_bus_id=bus, driver=driver,
                visible_gpus=os.environ.get("CUDA_VISIBLE_DEVICES"), numa_node=os.environ.get("COMPKV_NUMA_NODE"),
                cpus=os.environ.get("COMPKV_CPUS"), cpu_affinity=sorted(os.sched_getaffinity(0)),
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                allocator=os.environ.get("PYTORCH_ALLOC_CONF"), torch=torch.__version__, cuda=torch.version.cuda,
                transformers=transformers.__version__, triton=triton.__version__,
                started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def start_worker():
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) < (9, 0):
        raise ValueError("the latency kernels require compute capability 9.0 or newer")
    return torch, runtime(torch)


def load_model(torch, path):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0",
                                                 attn_implementation="sdpa", local_files_only=True)
    shape = model.config
    if (shape.num_hidden_layers, shape.num_attention_heads, shape.num_key_value_heads, shape.hidden_size) \
            != (32, 32, 8, 4096):
        raise ValueError("model architecture differs from Llama-3.1-8B")
    return model.eval()


def worker(a):
    torch, meta = start_worker()
    unit = units(a)[a.unit]
    ordered = order(a, unit)
    print(json.dumps(dict(event="unit_started", index=a.unit, unit=unit, residency=a.residency, **meta)), flush=True)
    model = load_model(torch, a.model).model

    def window(case, label):
        record, seconds = run_window(torch, model, case, unit["seed"], a.residency)
        print(json.dumps(dict(event="window", label=label, unit=a.unit, case=case_key(case), **seconds,
                              mean_us=sum(map(sum, record["wall_ns"])) / (STEPS * len(LAYERS)) / 1000,
                              peak_allocated_gib=record["memory"]["peak_allocated"] / 2**30)), flush=True)
        return record

    with torch.inference_mode():
        window(ordered[0], "warmup")
        records = [window(case, "timed") for case in ordered]
    write_compact(a.output / "timing" / f"unit-{a.unit:03d}.json",
                  dict(complete=True, unit=unit, case_order=ordered, warmup_case=ordered[0], runtime=meta,
                       cases=records))


def check_unit(a, index, data, ordered):
    expected = units(a)
    if not data.get("complete") or not 0 <= index < len(expected) or data.get("unit") != expected[index]:
        raise ValueError(f"unit {index}: identity mismatch")
    if data.get("case_order") != ordered or data.get("warmup_case") != ordered[0] \
            or [item["case"] for item in data["cases"]] != ordered:
        raise ValueError(f"unit {index}: case order differs from the configuration")
    if any(key not in data["runtime"] for key in ("hostname", "gpu", "pci_bus_id")):
        raise ValueError(f"unit {index}: missing hardware record")


def validate_unit(a, index, data):
    check_unit(a, index, data, order(a, units(a)[index]))
    for item in data["cases"]:
        rows = item["wall_ns"]
        if len(rows) != STEPS or any(len(row) != len(LAYERS) or any(type(v) is not int or v <= 0 for v in row)
                                     for row in rows):
            raise ValueError(f"unit {index}: {case_key(item['case'])} lacks 256x30 positive wall times")
        if set(item["memory"]) != MEMORY or not CATEGORIES["gpu"] <= set(item["memory"]["state"]) \
                <= CATEGORIES[a.residency] or type(item["allocated_after_release"]) is not int:
            raise ValueError(f"unit {index}: {case_key(item['case'])} lacks its memory record")


def hardware(row):
    return row["hostname"], row["gpu"]


def run_units(a, module, listed, indices):
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[:a.num_gpus]
    bindings = dict(item.split("/", 1) for item in os.environ.get("COMPKV_BINDINGS", "").split())
    pending = sorted(indices, key=lambda i: (-listed[i]["context"], i))
    running, failed = {}, []
    while pending or running:
        while pending and not failed and len(running) < len(gpus):
            gpu = next(g for g in gpus if g not in running)
            index = pending.pop(0)
            command = [sys.executable, "-m", module, *sys.argv[1:], "--worker", "--unit", str(index)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            if gpu in bindings:
                node, cpus = bindings[gpu].split("/")
                command = ["numactl", f"--physcpubind={cpus}", f"--membind={node}", *command]
                env.update(COMPKV_NUMA_NODE=node, COMPKV_CPUS=cpus)
            running[gpu] = (index, time.monotonic(), subprocess.Popen(command, env=env))
        if not running:
            break
        time.sleep(1)
        for gpu, (index, started, process) in list(running.items()):
            if process.poll() is None:
                continue
            del running[gpu]
            if process.returncode:
                failed.append(index)
            print(json.dumps(dict(event="unit_complete" if not process.returncode else "unit_failed", unit=index,
                                  gpu=gpu, seconds=time.monotonic() - started)), flush=True)
    if failed:
        raise SystemExit(f"units failed: {sorted(failed)}")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(a, cfg):
    per_window = cfg["expected_calls_per_window"]
    groups, indices = {}, set()
    for path in sorted((a.output / "timing").glob("unit-*.json")):
        index = int(path.stem.removeprefix("unit-"))
        data = json.loads(path.read_text())
        validate_unit(a, index, data)
        indices.add(index)
        for item in data["cases"]:
            group = groups.setdefault((case_key(item["case"]), hardware(data["runtime"])),
                                      dict(case=item["case"], hardware=hardware(data["runtime"]), total_ns=0,
                                           memory=[]))
            group["total_ns"] += sum(map(sum, item["wall_ns"]))
            group["memory"].append(dict(item["memory"], allocated_after_release=item["allocated_after_release"]))
    rows, memory = [], []
    categories = sorted(CATEGORIES[a.residency])
    for group in groups.values():
        identity = dict(**group["case"], **dict(zip(("hostname", "gpu"), group["hardware"])))
        windows = len(group["memory"])
        rows.append(dict(identity, windows=windows, calls=windows * per_window,
                         mean_us=group["total_ns"] / (windows * per_window) / 1000))
        states = [m["state"] for m in group["memory"]]
        state = {name: states[0].get(name, 0) for name in categories}
        memory.append(dict(identity, windows=windows, consistent=all(s == states[0] for s in states), **state,
                           total=sum(state.values()),
                           allocator_resident=max(m["allocator_resident"] for m in group["memory"]),
                           capture_reserved=sum(m["capture"]["reserved"] for m in group["memory"]) / windows,
                           peak_allocated=max(m["peak_allocated"] for m in group["memory"])))
    for values in (rows, memory):
        values.sort(key=lambda x: (hardware(x), x["context"], x["budget"]))
    per_case = {}
    for row in rows:
        per_case[case_key(row)] = per_case.get(case_key(row), 0) + row["calls"]
    observed = sum(per_case.values())
    complete = (indices == set(range(cfg["expected_units"])) and observed == cfg["expected_calls"]
                and all(per_case.get(case_key(c)) == cfg["expected_calls_per_case"] for c in cfg["cases"])
                and all(m["consistent"] for m in memory))
    result = dict(protocol_id=cfg["protocol_id"], complete=complete, units=len(indices),
                  expected_units=cfg["expected_units"], observed_calls=observed, expected_calls=cfg["expected_calls"],
                  cases=rows, memory=memory)
    write_json(a.output / "analysis.json", result)
    if rows:
        write_csv(a.output / "latency.csv", rows)
        write_csv(a.output / "memory.csv", memory)
    return result


def run(a, module, cfg, validate, analyze_results):
    if a.rounds <= 0 or a.worker and a.unit is None:
        raise SystemExit("positive --rounds; a worker needs --unit")
    path = a.output / "config.json"
    if a.phase == "analyze":
        if json.loads(path.read_text()) != cfg:
            raise ValueError("configuration differs from the saved config.json")
    elif path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError("configuration differs from the saved config.json; use a new output directory")
        if not a.resume:
            raise ValueError("existing experiment requires --resume")
    else:
        write_json(path, cfg)
    if a.phase == "measure":
        listed, pending = units(a), []
        for index in range(len(listed)):
            target = a.output / "timing" / f"unit-{index:03d}.json"
            if target.exists():
                validate(a, index, json.loads(target.read_text()))
                print(json.dumps(dict(event="resume_skip", unit=index)), flush=True)
            else:
                pending.append(index)
        run_units(a, module, listed, pending)
    result = analyze_results(a, cfg)
    print(json.dumps({k: v for k, v in result.items() if k not in ("cases", "memory")}), flush=True)
    if not result["complete"]:
        raise SystemExit("incomplete experiment")


def main():
    a = parser().parse_args()
    for values in (a.context, a.budget, a.seed):
        if len(values) != len(set(values)):
            parser().error("duplicate values are not allowed")
    if a.worker:
        worker(a)
        return
    cfg = contract(a)
    if a.check_only:
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
        return
    run(a, "benchmarks.latency", cfg, validate_unit, analyze)


if __name__ == "__main__":
    main()
