import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

from . import common

REVISION = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def official(repo):
    tasks = yaml.safe_load((repo / "scripts/synthetic.yaml").read_text())
    metrics = module(repo / "scripts/eval/synthetic/constants.py", "ruler_metrics")
    caps = module(repo / "scripts/data/synthetic/constants.py", "ruler_generation")
    return (
        tasks,
        metrics,
        {task: caps.TASKS[cfg["task"]]["tokens_to_generate"] for task, cfg in tasks.items()},
    )


def render(tokenizer, source, profile, cap):
    if profile.startswith("qwen3_"):
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": source["input"]},
                {"role": "assistant", "content": source["answer_prefix"]},
            ],
            tokenize=False,
            continue_final_message=True,
            enable_thinking=False,
        )
        prompt, _ = _left_trim_prompt_to_token_limit(
            SimpleNamespace(tokenizer=tokenizer), prompt, 32768 - cap
        )
    else:
        prompt = source["input"] + source["answer_prefix"]
    return tokenizer(prompt, add_special_tokens=False)["input_ids"]


def sample_identity(task, ordinal, source_index):
    # RULER's source index may be an answer offset and is not unique.
    return dict(
        sample_id=f"{task}:{ordinal}", task=task, sample_ordinal=ordinal, sample_index=source_index
    )


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tasks, metrics, caps = official(args.ruler_repo)
    protocol = common.checkpoint_protocol(args, "RULER32K")
    protocol.update(
        data=dict(
            benchmark="RULER",
            revision=REVISION,
            seed=42,
            split="validation",
            context=32768,
            tasks=args.task,
            task_config={task: tasks[task] for task in args.task},
            num_samples=args.num_samples,
            sample_indices=args.sample_index,
        ),
        budgets=args.budget,
        task_max_new_tokens={t: caps[t] for t in args.task},
        sampling=dict(do_sample=False, temperature=1.0, top_k=0, top_p=1.0, min_p=None),
        skip_special_tokens=False,
        qwen_yarn=False,
        prompt_policy="qwen3_chat_template_no_think_assistant_prefill_v2"
        if args.model_profile.startswith("qwen3_")
        else "ruler_base_raw_v1",
        scorer="NVIDIA/RULER scripts/eval/synthetic/constants.py; task mean then equal task macro",
    )
    samples = []
    for task in args.task:
        if not callable(metrics.TASKS[tasks[task]["task"]]["metric_fn"]):
            raise RuntimeError("official scorer unavailable")
        rows = [
            json.loads(x)
            for x in (args.data_root / task / "validation.jsonl").read_text().splitlines()
            if x.strip()
        ]
        if len(rows) < args.num_samples:
            raise ValueError(f"not enough samples: {task}")
        for ordinal, row in enumerate(rows[: args.num_samples]):
            if args.sample_index is not None and ordinal not in args.sample_index:
                continue
            tokens = render(tokenizer, row, args.model_profile, caps[task])
            if len(tokens) + caps[task] > 32768:
                raise ValueError("RULER prompt exceeds context")
            cases = [
                dict(
                    budget_tokens=b,
                    cgf_group_rank=args.cgf_group_rank,
                    round_index=0,
                    round_seed=42,
                    prediction_seed=42,
                    case_ordinal=i,
                )
                for i, b in enumerate(args.budget)
            ]
            identity = sample_identity(task, ordinal, row["index"])
            samples.append(
                dict(
                    identity=identity,
                    source=row,
                    references=row["outputs"],
                    prompt_tokens=len(tokens),
                    max_new_tokens=caps[task],
                    method_seed=42,
                    cases=cases,
                )
            )
    if not samples:
        raise ValueError("empty sample selection")
    return protocol, samples


def analyze(args, protocol, samples, done):
    tasks, metrics, _ = official(args.ruler_repo)
    cases = []
    for budget in args.budget:
        scores = {}
        for task in args.task:
            subset = [s for s in samples if s["identity"]["task"] == task]
            rows = [
                done[common.identity(s["identity"], c)]
                for s in subset
                for c in s["cases"]
                if c["budget_tokens"] == budget
            ]
            preds = [
                "".join(c if c.isprintable() else " " for c in r["prediction"].strip())
                for r in rows
            ]
            value = float(
                metrics.TASKS[tasks[task]["task"]]["metric_fn"](
                    preds, [r["references"] for r in rows]
                )
            )
            scores[task] = value
        cases.append(
            dict(
                method=common.METHOD,
                budget_tokens=budget,
                cgf_group_rank=args.cgf_group_rank,
                task_scores=scores,
                task_macro=sum(scores.values()) / len(scores),
            )
        )
    return dict(primary_metric="official RULER score", score_scale="0-100", cases=cases)


def main():
    p = common.parser('CompKV RULER-32K quality evaluation using the official scorer.')
    p.add_argument(
        "--data-root", type=Path, required=True, help="directory containing task/validation.jsonl"
    )
    p.add_argument("--ruler-repo", type=Path, default=Path("external/ruler"))
    p.add_argument("--task", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--num-samples", type=int, default=500)
    args = p.parse_args()
    common.resources(args, p)
    args.budget = sorted(args.budget or [256, 512])
    if any(b not in (128, 256, 512, 1024) for b in args.budget) or len(set(args.budget)) != len(
        args.budget
    ):
        p.error("unique budgets: 128 256 512 1024")
    if not 1 <= args.num_samples <= 500:
        p.error("num-samples must be in 1..500")
    if len(set(args.task)) != len(args.task):
        p.error("duplicate task")
    args.task = [t for t in TASKS if t in args.task]
    common.execute(sys.modules[__name__], args)


def _left_trim_prompt_to_token_limit(runner, prompt: str, max_tokens: int) -> tuple[str, bool]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    encoded = runner.tokenizer(
        prompt,
        add_special_tokens=False,
        return_attention_mask=False,
    )
    token_ids = encoded["input_ids"]
    if len(token_ids) <= max_tokens:
        return prompt, False
    trimmed_ids = token_ids[-max_tokens:]
    trimmed = runner.tokenizer.decode(trimmed_ids, skip_special_tokens=False)
    while (
        len(
            runner.tokenizer(
                trimmed,
                add_special_tokens=False,
                return_attention_mask=False,
            )["input_ids"]
        )
        > max_tokens
    ):
        trimmed_ids = trimmed_ids[1:]
        trimmed = runner.tokenizer.decode(trimmed_ids, skip_special_tokens=False)
    if not trimmed:
        raise ValueError("prompt trimming produced an empty prompt")
    return trimmed, True


if __name__ == "__main__":
    main()
