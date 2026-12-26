#!/usr/bin/env python3

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from benchmarks import common
from benchmarks.longbench_pro import BUDGETS, summarize


def main():
    p = argparse.ArgumentParser(
        description='Combine completed disjoint LongBench-Pro stages without rescoring summaries.'
    )
    p.add_argument("--source-dir", nargs="+", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    samples = []
    raw = {}
    all_ids = set()
    canonical = None
    for source in args.source_dir:
        protocol = json.loads((source / "config.json").read_text())
        if not json.loads((source / "completion_check.json").read_text()).get("complete"):
            raise ValueError("source stage is incomplete")
        comparison = copy.deepcopy(protocol)
        comparison["data"].pop("buckets")
        comparison.pop("expected_predictions")
        if canonical is None:
            canonical = comparison
        elif comparison != canonical:
            raise ValueError("source scientific configurations differ")
        manifest = json.loads((source / "manifest.json").read_text())
        stage = []
        for row in manifest:
            if row["sample_id"] in all_ids:
                raise ValueError("overlapping sample stages")
            all_ids.add(row["sample_id"])
            item = {
                k: v
                for k, v in row.items()
                if k not in ("references", "prompt_tokens", "max_new_tokens", "cases")
            }
            sample = dict(
                identity=item,
                references=row["references"],
                prompt_tokens=row["prompt_tokens"],
                max_new_tokens=row["max_new_tokens"],
                cases=row["cases"],
            )
            stage.append(sample)
            samples.append(sample)
        records = common.load_records(SimpleNamespace(output_dir=source), protocol, stage)
        scores = json.loads((source / "analysis/per_prediction_scores.json").read_text())
        if len(scores) != len(records):
            raise ValueError("incomplete official per-prediction scores")
        for row in scores:
            key = common.identity(row, row)
            if key not in records or key in raw:
                raise ValueError("invalid official score identity")
            for name, value in row.items():
                if name != "official_score" and records[key].get(name) != value:
                    raise ValueError("score/prediction mismatch")
            raw[key] = row["official_score"]
    if (
        len(samples) != 625
        or {s["identity"]["sample_ordinal"] for s in samples} != set(range(625))
        or len(raw) != 3750
    ):
        raise ValueError("combined paper scope must be 625 samples and 3750 predictions")
    samples.sort(key=lambda s: s["identity"]["sample_ordinal"])
    report = summarize(samples, raw, list(BUDGETS))
    report.update(
        complete=True,
        samples=625,
        predictions=3750,
        model_profile=canonical["model_profile"],
        prediction_sources=[str(p.resolve()) for p in args.source_dir],
    )
    if (args.output_dir / "analysis.json").exists():
        raise FileExistsError("combined output already exists")
    config = copy.deepcopy(canonical)
    config["data"]["buckets"] = list(BUDGETS)
    config["expected_predictions"] = 3750
    common.write_json(args.output_dir / "config.json", config)
    common.write_json(
        args.output_dir / "manifest.json",
        [
            {
                **sample["identity"],
                "references": sample["references"],
                "prompt_tokens": sample["prompt_tokens"],
                "max_new_tokens": sample["max_new_tokens"],
                "cases": sample["cases"],
            }
            for sample in samples
        ],
    )
    common.write_json(
        args.output_dir / "logs/combine.json",
        {"prediction_sources": report["prediction_sources"], "official_scores_reused": 3750},
    )
    common.write_json(args.output_dir / "analysis.json", report)
    common.write_json(
        args.output_dir / "completion_check.json",
        dict(complete=True, samples=625, predictions=3750, disjoint_stages=True),
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
