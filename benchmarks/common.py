import argparse
import importlib
import json
import math
import multiprocessing as mp
import os
import queue
import socket
import time
import traceback
from dataclasses import replace
from pathlib import Path

from kv_decode.config import MODEL_NAMES, SUPPORTED_CGF_GROUP_RANKS

METHOD = "cgf_mq_native"
LAYERS = {"llama31_8b_instruct": 32, "qwen3_8b": 36, "qwen3_32b": 64}


def parser(description, *, latency=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model-profile", choices=MODEL_NAMES, required=True)
    p.add_argument(
        "--model", type=Path, required=True, help="local Hugging Face checkpoint directory"
    )
    p.add_argument("--method", choices=[METHOD], default=METHOD)
    p.add_argument("--cgf-group-rank", type=int, choices=SUPPORTED_CGF_GROUP_RANKS, default=4)
    p.add_argument("--budget", nargs="+", type=int)
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--gpu-ids", help="IDs within the inherited CUDA_VISIBLE_DEVICES allocation")
    if latency:
        p.set_defaults(worker_gpu_group_size=1, headroom_gb=0.0, sample_index=None)
    else:
        p.add_argument("--worker-gpu-group-size", type=int, default=1)
        p.add_argument("--headroom-gb", type=float, default=18)
    p.add_argument("--batch-size", type=int, choices=[1], default=1)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--stage",
        choices=["run", "prepare", "analyze"]
        if latency
        else ["run", "prepare", "check", "precompile", "analyze"],
        default="run",
    )
    if not latency:
        p.add_argument(
            "--sample-index",
            nargs="+",
            type=int,
            help="explicit small subset; retains canonical ordinals",
        )
    return p


def resources(args, p):
    if (
        args.num_gpus < 1
        or args.worker_gpu_group_size < 1
        or args.num_gpus % args.worker_gpu_group_size
    ):
        p.error("num-gpus must be divisible by worker-gpu-group-size")
    if not math.isfinite(args.headroom_gb) or args.headroom_gb < 0:
        p.error("headroom-gb must be finite and nonnegative")
    allocation = os.environ.get("CUDA_VISIBLE_DEVICES")
    indices = args.gpu_ids.split(",") if args.gpu_ids else [str(i) for i in range(args.num_gpus)]
    if (
        len(indices) != args.num_gpus
        or len(set(indices)) != len(indices)
        or any(not x.isdecimal() for x in indices)
    ):
        p.error("gpu-ids must contain num-gpus distinct nonnegative IDs")
    if allocation is not None:
        allocated = allocation.split(",")
        if max(map(int, indices)) >= len(allocated):
            p.error("requested GPUs exceed CUDA_VISIBLE_DEVICES allocation")
        args.gpu_ids = [allocated[int(i)] for i in indices]
    else:
        args.gpu_ids = indices
    args.model = args.model.resolve()
    args.output_dir = args.output_dir.resolve()
    if not (args.model / "config.json").is_file():
        p.error("model must contain config.json; download the checkpoint first")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("TRITON_CACHE_DIR", str(Path.home() / ".cache/compkv/triton"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def append_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def identity(sample, case):
    return (sample["sample_id"], case["budget_tokens"], case["cgf_group_rank"], case["round_index"])


def validate(row, sample, case, protocol):
    for field, value in {
        **sample["identity"],
        **case,
        "method": METHOD,
        "protocol_id": protocol["protocol_id"],
        "model_profile": protocol["model_profile"],
        "prompt_tokens": sample["prompt_tokens"],
        "references": sample["references"],
    }.items():
        if row.get(field) != value:
            raise ValueError(f"prediction differs from config/manifest: {field}")
    tokens = row.get("generated_token_ids")
    cap = sample["max_new_tokens"]
    eos = protocol["eos_token_ids"]
    if (
        not isinstance(tokens, list)
        or not tokens
        or len(tokens) != row.get("generated_tokens")
        or len(tokens) > cap
    ):
        raise ValueError("incomplete token sequence")
    if any(type(t) is not int or not 0 <= t < protocol["vocab_size"] for t in tokens):
        raise ValueError("invalid token ID")
    if set(tokens[:-1]) & set(eos) or set(tokens) & set(protocol["forbidden_token_ids"]):
        raise ValueError("invalid EOS or thinking token")
    if row.get("stop_reason") == "eos":
        if tokens[-1] not in eos:
            raise ValueError("missing terminal EOS")
    elif row.get("stop_reason") != "length" or len(tokens) != cap or tokens[-1] in eos:
        raise ValueError("invalid generation stop")
    if not isinstance(row.get("prediction"), str):
        raise ValueError("missing prediction text")
    calls = LAYERS[protocol["model_profile"]] * max(0, len(tokens) - 1)
    stats = row["stats"]
    if stats.get("nonfinite") != 0 or any(
        isinstance(x, float) and not math.isfinite(x) for x in stats.values()
    ):
        raise ValueError("nonfinite prediction")
    for name in ("attention_calls", "cgf_mq_native_triton_calls", "compkv_flashinfer_calls"):
        if stats.get(name) != calls:
            raise ValueError("CompKV decode call count differs")
    if (
        stats.get("compkv_implementation") != "compkv-shared-cuda-v1"
        or stats.get("compkv_residency") != "gpu"
    ):
        raise ValueError("incorrect computation backend")


def load_records(args, protocol, samples):
    expected = {identity(s["identity"], c): (s, c) for s in samples for c in s["cases"]}
    done = {}
    for path in sorted((args.output_dir / "predictions").glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    raise ValueError(f"incomplete prediction line: {path}")
                row = json.loads(line)
                key = identity(row, row)
                if key not in expected or key in done:
                    raise ValueError("unknown or duplicate prediction")
                validate(row, *expected[key], protocol)
                done[key] = row
    return done


def checkpoint_protocol(args, benchmark):
    config = json.loads((args.model / "config.json").read_text())
    generation = json.loads((args.model / "generation_config.json").read_text())
    eos = generation.get("eos_token_id", config.get("eos_token_id"))
    return dict(
        protocol_id=f"COMPKV-{benchmark}-{args.model_profile}-v1",
        model_profile=args.model_profile,
        model_name=MODEL_NAMES[args.model_profile],
        model_dtype="bfloat16",
        checkpoint_config={
            k: v for k, v in config.items() if not k.startswith("_") and k != "transformers_version"
        },
        vocab_size=config["vocab_size"],
        architecture={
            k: config.get(k, config["hidden_size"] // config["num_attention_heads"])
            for k in (
                "model_type",
                "num_hidden_layers",
                "num_attention_heads",
                "num_key_value_heads",
                "hidden_size",
                "head_dim",
            )
        },
        eos_token_ids=sorted(set([eos] if isinstance(eos, int) else eos)),
        forbidden_token_ids=[151667, 151668] if args.model_profile.startswith("qwen3_") else [],
        method=METHOD,
        implementation="compkv-shared-cuda-v1",
        cgf_group_rank=args.cgf_group_rank,
        block_size=16,
        sink_blocks=1,
        recent_blocks=2,
        forced_inside_budget=True,
        batch_size=1,
        precision="BF16 QKV/output; FP32 summaries; TF32x3/FP32 score and Mean; FlashInfer exact",
        prefill_chunk_tokens=8192,
        first_token="dense prefill logits",
    )


def precompile(args, samples):
    import torch

    from kv_decode.compkv.metadata import SummaryBase
    from kv_decode.compkv.resident import ResidentAttention

    variants = {}
    for sample in samples:
        length = sample["prompt_tokens"]
        reserve = sample["max_new_tokens"]
        blocks = (length + reserve + 15) // 16
        cap = 1 << (blocks - 1).bit_length()
        for n in ((length + 16) // 16, (length + reserve + 14) // 16):
            power = 1 << (n - 1).bit_length()
            for case in sample["cases"]:
                variants.setdefault(
                    (cap, power, case["budget_tokens"]), min(n * 16 - 1, cap * 16 - 18)
                )
    group = 8 if args.model_profile == "qwen3_32b" else 4
    q = torch.randn(8, group, 128, device="cuda", dtype=torch.bfloat16)
    for (cap, power, budget), length in sorted(variants.items()):
        key = torch.randn(8, length + 18, 128, device="cuda", dtype=torch.bfloat16)
        val = torch.randn_like(key)
        base = SummaryBase(key[:, :length], val[:, :length])
        core = ResidentAttention(
            base, q, budget=budget, rank=args.cgf_group_rank, reserve=cap * 16 - length
        )
        for end in range(length + 1, length + 18):
            core.step(q, key[:, :end], val[:, :end])
        core.close()
        del core, base, key, val
        print(f"precompiled capacity={cap} selection={power} budget={budget}", flush=True)


def worker(adapter_name, args, protocol, gpus, jobs, events, samples, compile_only=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    if protocol.get("qwen_yarn"):
        os.environ["COMPKV_QWEN_YARN"] = "1"
    else:
        os.environ.pop("COMPKV_QWEN_YARN", None)
    try:
        import torch

        from kv_decode.config import load_config
        from kv_decode.runner import DecodeRunner, SamplingConfig

        adapter = importlib.import_module(adapter_name)
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        precompile(args, samples)
        if compile_only:
            events.put(("compiled", gpus))
            return
        torch.manual_seed(42)
        cfg = replace(
            load_config(model_profile=args.model_profile),
            cgf_group_rank=args.cgf_group_rank,
            budget_tokens=tuple(sorted({c["budget_tokens"] for s in samples for c in s["cases"]})),
        )
        runner = DecodeRunner.from_pretrained(
            cfg, model_name_or_path=str(args.model), headroom_gb=args.headroom_gb
        )
        if sorted(runner.eos_ids) != protocol["eos_token_ids"]:
            raise ValueError("loaded EOS differs")
        append_json(
            args.output_dir / "logs/resources.jsonl",
            dict(
                hostname=socket.gethostname(),
                gpus=gpus,
                gpu_models=[torch.cuda.get_device_name(i) for i in range(len(gpus))],
                model_device_map={k: str(v) for k, v in runner.model.hf_device_map.items()},
                model_path=str(args.model),
            ),
        )
        events.put(("ready", gpus))
        while True:
            job = jobs.get()
            if job is None:
                break
            sample, pending = job
            ids = adapter.render(
                runner.tokenizer, sample["source"], args.model_profile, sample["max_new_tokens"]
            )
            if len(ids) != sample["prompt_tokens"]:
                raise ValueError("prompt differs from manifest")
            print(
                f"prefill sample={sample['identity']['sample_id']} tokens={len(ids)} gpu={gpus}",
                flush=True,
            )
            with runner.prefill_ids(
                torch.tensor([ids], dtype=torch.long), method_seed=sample["method_seed"]
            ) as session:
                for case in pending:
                    sampling = SamplingConfig(**protocol["sampling"], seed=case["prediction_seed"])
                    result = session.generate(
                        METHOD,
                        budget_tokens=case["budget_tokens"],
                        cgf_group_rank=args.cgf_group_rank,
                        max_new_tokens=sample["max_new_tokens"],
                        sampling=sampling,
                        skip_special_tokens=protocol["skip_special_tokens"],
                        forbidden_token_ids=protocol["forbidden_token_ids"],
                    )
                    row = {
                        **sample["identity"],
                        **case,
                        "protocol_id": protocol["protocol_id"],
                        "method": METHOD,
                        "model_profile": args.model_profile,
                        "prompt_tokens": len(ids),
                        "references": sample["references"],
                        "prediction": result.text,
                        "generated_token_ids": result.token_ids,
                        "generated_tokens": result.generated_tokens,
                        "stop_reason": result.stop_reason,
                        "stats": result.stats,
                    }
                    events.put(("record", row))
            events.put(("ready", gpus))
    except BaseException:
        events.put(("error", traceback.format_exc()))
        raise


def run(adapter, args, protocol, samples, done):
    lookup = {identity(s["identity"], c): (s, c) for s in samples for c in s["cases"]}
    pending = [
        (s, [c for c in s["cases"] if identity(s["identity"], c) not in done]) for s in samples
    ]
    pending = [x for x in pending if x[1]]
    if not pending and args.stage != "precompile":
        return done
    pending.sort(key=lambda x: -x[0]["prompt_tokens"])
    ctx = mp.get_context("spawn")
    events = ctx.Queue()
    processes = []
    queues = {}
    size = args.worker_gpu_group_size
    groups = [args.gpu_ids[i : i + size] for i in range(0, args.num_gpus, size)]
    if args.stage == "precompile":
        groups = groups[:1]
    groups = groups[: max(1, min(len(groups), len(pending)))]
    try:
        for gpus in groups:
            jobs = ctx.Queue()
            queues[tuple(gpus)] = jobs
            proc = ctx.Process(
                target=worker,
                args=(
                    adapter.__spec__.name,
                    args,
                    protocol,
                    gpus,
                    jobs,
                    events,
                    samples,
                    args.stage == "precompile",
                ),
            )
            proc.start()
            processes.append(proc)
        remaining = len(groups)
        next_job = 0
        while remaining:
            try:
                kind, payload = events.get(timeout=5)
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in processes):
                    raise RuntimeError("GPU worker exited unexpectedly")
                continue
            if kind == "error":
                raise RuntimeError(payload)
            if kind == "compiled":
                remaining -= 1
            elif kind == "ready":
                q = queues[tuple(payload)]
                if next_job < len(pending):
                    q.put(pending[next_job])
                    next_job += 1
                else:
                    q.put(None)
                    remaining -= 1
            elif kind == "record":
                key = identity(payload, payload)
                sample, case = lookup[key]
                if key in done:
                    raise ValueError("duplicate worker prediction")
                validate(payload, sample, case, protocol)
                append_json(args.output_dir / "predictions/records.jsonl", payload)
                done[key] = payload
                print(f"predictions={len(done)}/{protocol['expected_predictions']}", flush=True)
        for p in processes:
            p.join()
            if p.exitcode:
                raise RuntimeError("GPU worker failed")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join()
    return done


def execute(adapter, args):
    protocol, samples = adapter.prepare(args)
    manifest = [
        {
            **s["identity"],
            "references": s["references"],
            "prompt_tokens": s["prompt_tokens"],
            "max_new_tokens": s["max_new_tokens"],
            "cases": s["cases"],
        }
        for s in samples
    ]
    protocol["expected_predictions"] = sum(len(s["cases"]) for s in samples)
    if (
        len({identity(s["identity"], c) for s in samples for c in s["cases"]})
        != protocol["expected_predictions"]
    ):
        raise ValueError("duplicate canonical sample/case identity")
    existing = (args.output_dir / "config.json").exists()
    if existing and not (args.resume or args.stage in ("check", "analyze", "precompile")):
        raise ValueError("existing output requires --resume")
    for name, value in [("config.json", protocol), ("manifest.json", manifest)]:
        path = args.output_dir / name
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f"scientific {name} differs")
        else:
            write_json(path, value)
    append_json(
        args.output_dir / "logs/invocations.jsonl",
        dict(
            time=time.strftime("%FT%T%z"),
            hostname=socket.gethostname(),
            gpu_ids=args.gpu_ids,
            num_gpus=args.num_gpus,
            worker_gpu_group_size=args.worker_gpu_group_size,
            headroom_gb=args.headroom_gb,
            stage=args.stage,
        ),
    )
    done = load_records(args, protocol, samples)
    print(
        f"prepared samples={len(samples)} predictions={len(done)}/{protocol['expected_predictions']}",
        flush=True,
    )
    if args.stage in ("prepare", "check"):
        return
    if args.stage in ("run", "precompile"):
        done = run(adapter, args, protocol, samples, done)
    if args.stage == "precompile":
        return
    if len(done) != protocol["expected_predictions"]:
        raise ValueError("incomplete matrix; resume generation before scoring")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids[0]
    report = adapter.analyze(args, protocol, samples, done)
    report.update(
        complete=True, predictions=len(done), samples=len(samples), model_profile=args.model_profile
    )
    write_json(args.output_dir / "analysis.json", report)
    write_json(
        args.output_dir / "completion_check.json",
        dict(
            complete=True,
            predictions=len(done),
            duplicates=0,
            missing=0,
            official_scoring=True,
            record_validation="passed",
        ),
    )
    print(json.dumps(report), flush=True)
