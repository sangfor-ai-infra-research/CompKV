import importlib
import json
import math
import statistics
import sys
from pathlib import Path

from . import common

REVISION = "4996884deae51f5e5d23c88da9d857fc54e5fa15"
SCORER_REVISION = "a1d3fd6eab275981a75f03ebda2169b72b7b876e"
BUDGETS = {
    "8k": (256, 512),
    "16k": (256, 512),
    "32k": (512, 1024),
    "64k": (1024, 2048),
    "128k": (2048, 4096),
}
SEEDS = (42, 43, 44)
MAX_PROMPT = 130048


def render(tokenizer, row, profile, cap=1024):
    qwen = profile.startswith("qwen3_")
    prompt = row["context"] + "\n\n\n\n" + row["question_nonthinking"]
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        **({"enable_thinking": False} if qwen else {}),
    )
    ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_PROMPT:
        ids = ids[: MAX_PROMPT // 2] + ids[-(MAX_PROMPT - MAX_PROMPT // 2) :]
    return ids


def prepare(args):
    from collections import Counter

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows = json.loads(args.data_path.read_text())
    counts = Counter(r["token_length"] for r in rows)
    if (
        len(rows) != 750
        or len({r["id"] for r in rows}) != 750
        or any(r["language"] != "English" for r in rows)
        or counts != Counter({b: 125 for b in (*BUDGETS, "256k")})
    ):
        raise ValueError("expected canonical English source: six buckets with 125 samples each")
    qwen = args.model_profile.startswith("qwen3_")
    protocol = common.checkpoint_protocol(args, "LONGBENCHPRO")
    protocol.update(
        data=dict(
            dataset="caskcsg/LongBench-Pro",
            revision=REVISION,
            language="English",
            buckets=args.buckets,
            sample_indices=args.sample_index,
            order="five-bucket filtering before stage/subset filtering",
        ),
        budget_by_bucket={k: list(v) for k, v in BUDGETS.items()},
        round_seeds=list(SEEDS),
        prediction_seed="round_seed * 1000000 + sample_ordinal * 100 + case_ordinal",
        sampling=dict(
            do_sample=True,
            temperature=0.7 if qwen else 0.6,
            top_p=0.8 if qwen else 0.9,
            top_k=20 if qwen else 0,
            min_p=0.0 if qwen else None,
        ),
        qwen_yarn=qwen,
        rope={"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}
        if qwen
        else "checkpoint native",
        skip_special_tokens=True,
        max_new_tokens=1024,
        max_prompt_tokens=MAX_PROMPT,
        prompt="context + four newlines + question_nonthinking; native user chat; middle truncation",
        scorer=dict(
            repository="https://github.com/caskcsg/longcontext",
            revision=SCORER_REVISION,
            embedding_model="Qwen/Qwen3-Embedding-8B",
        ),
        aggregation="round mean, equal budget-tier mean, natural sample mean",
    )
    selected = [(i, row) for i, row in enumerate(rows) if row["token_length"] in BUDGETS]
    samples = []
    for ordinal, (index, row) in enumerate(selected):
        if row["token_length"] not in args.buckets or (
            args.sample_index is not None and index not in args.sample_index
        ):
            continue
        cases = [
            dict(
                budget_tokens=budget,
                cgf_group_rank=args.cgf_group_rank,
                round_index=ri,
                round_seed=seed,
                prediction_seed=seed * 1000000 + ordinal * 100 + tier,
                case_ordinal=tier,
            )
            for ri, seed in enumerate(SEEDS)
            for tier, budget in enumerate(BUDGETS[row["token_length"]])
        ]
        item = dict(
            sample_id=row["id"],
            sample_index=index,
            sample_ordinal=ordinal,
            **{
                k: row[k]
                for k in (
                    "token_length",
                    "primary_task",
                    "secondary_task",
                    "difficulty",
                    "contextual_requirement",
                    "language",
                )
            },
        )
        samples.append(
            dict(
                identity=item,
                source=row,
                references=row["answer"],
                cases=cases,
                prompt_tokens=len(render(tokenizer, row, args.model_profile)),
                max_new_tokens=1024,
                method_seed=42000000 + ordinal,
            )
        )
    if not samples:
        raise ValueError("empty sample selection")
    if not (args.scorer_root / "modules/evaluation.py").is_file():
        raise FileNotFoundError("run scripts/prepare_data.py longbench-pro first")
    return protocol, samples


def analyze(args, protocol, samples, done):
    # Load upstream scorer at its pinned revision, after generation GPUs are released.
    sys.path.insert(0, str(args.scorer_root.resolve()))
    evaluator = importlib.import_module("modules.evaluation").Evaluator(
        len(done), str(args.embedding_model_path)
    )
    raw = {}
    scored = []
    for sample in samples:
        item = sample["identity"]
        for case in sample["cases"]:
            key = common.identity(item, case)
            ok, value = evaluator.calculate_metric(
                item["secondary_task"], sample["references"], done[key]["prediction"], False
            )
            if (not ok and done[key]["prediction"] != "") or not math.isfinite(value):
                raise RuntimeError(f"official scoring failed for {key}")
            value = float(value)
            raw[key] = value
            scored.append({**item, **case, "official_score": value})
    common.write_json(args.output_dir / "analysis/per_prediction_scores.json", scored)
    return summarize(samples, raw, args.buckets)


def summarize(samples, raw, buckets):
    per_sample = {
        s["identity"]["sample_id"]: statistics.fmean(
            raw[common.identity(s["identity"], c)] for c in s["cases"]
        )
        for s in samples
    }

    def grouped(field):
        return {
            name: 100
            * statistics.fmean(
                per_sample[s["identity"]["sample_id"]]
                for s in samples
                if s["identity"][field] == name
            )
            for name in sorted({s["identity"][field] for s in samples})
        }

    report = dict(
        primary_metric="score",
        score_scale="0-100",
        score={"Overall": 100 * statistics.fmean(per_sample.values()), **grouped("difficulty")},
        score_by_length_bucket=grouped("token_length"),
        score_by_primary_task=grouped("primary_task"),
        score_by_contextual_requirement=grouped("contextual_requirement"),
        score_by_round={
            str(seed): 100 * statistics.fmean(v for k, v in raw.items() if k[3] == ri)
            for ri, seed in enumerate(SEEDS)
        },
        score_by_length_bucket_budget_tier={},
    )
    for bucket in buckets:
        group = [s for s in samples if s["identity"]["token_length"] == bucket]
        if group:
            report["score_by_length_bucket_budget_tier"][bucket] = {
                str(tier): 100
                * statistics.fmean(
                    raw[common.identity(s["identity"], c)]
                    for s in group
                    for c in s["cases"]
                    if c["case_ordinal"] == tier
                )
                for tier in (0, 1)
            }
    return report


def main():
    p = common.parser('CompKV LongBench-Pro quality evaluation, with fixed official metrics.')
    p.add_argument("--data-path", type=Path, required=True)
    p.add_argument("--scorer-root", type=Path, default=Path("external/longbench_pro"))
    p.add_argument("--embedding-model-path", type=Path, required=True)
    p.add_argument("--buckets", nargs="+", choices=BUDGETS, default=list(BUDGETS))
    args = p.parse_args()
    common.resources(args, p)
    if args.cgf_group_rank != 4:
        p.error("LongBench-Pro paper protocol fixes rank=4")
    if args.budget is not None and sorted(args.budget) != [256, 512, 1024, 2048, 4096]:
        p.error("use the fixed bucket budgets: 256 512 1024 2048 4096")
    if len(set(args.buckets)) != len(args.buckets):
        p.error("duplicate buckets")
    args.buckets = [b for b in BUDGETS if b in args.buckets]
    common.execute(sys.modules[__name__], args)


if __name__ == "__main__":
    main()
