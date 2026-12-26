#!/usr/bin/env python3

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

RULER_REVISION = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
LB_REVISION = "4996884deae51f5e5d23c88da9d857fc54e5fa15"
SCORER_REVISION = "a1d3fd6eab275981a75f03ebda2169b72b7b876e"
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


def download(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            while block := source.read(1024 * 1024):
                target.write(block)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def ruler(args):
    repo = args.external.resolve() / "ruler"
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "https://github.com/NVIDIA/RULER", str(repo)],
            check=True,
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
        )
        subprocess.run(["git", "-C", str(repo), "checkout", RULER_REVISION], check=True)
    active = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if active != RULER_REVISION:
        raise ValueError("RULER checkout is not the fixed source revision")
    assets = repo / "scripts/data/synthetic/json"
    wordfile = assets / "english_words.json"
    if wordfile.read_text().startswith("version https://git-lfs"):
        wordfile.unlink()
    download(
        f"https://media.githubusercontent.com/media/NVIDIA/RULER/{RULER_REVISION}/scripts/data/synthetic/json/english_words.json",
        wordfile,
    )
    if not (assets / "PaulGrahamEssays.json").exists():
        subprocess.run([sys.executable, "download_paulgraham_essay.py"], cwd=assets, check=True)
    if not (assets / "squad.json").exists() or not (assets / "hotpotqa.json").exists():
        subprocess.run(["bash", "download_qa_dataset.sh"], cwd=assets, check=True)
    import nltk

    nltk_dir = args.external.resolve() / "nltk_data"
    os.environ["NLTK_DATA"] = str(nltk_dir)
    nltk.data.path.insert(0, str(nltk_dir))
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find("tokenizers/" + resource)
        except LookupError:
            nltk.download(resource, download_dir=str(nltk_dir), raise_on_error=True)
    template = "meta-llama3" if args.model_profile == "llama31_8b_instruct" else "base"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for task in args.task:
        if (output / task / "validation.jsonl").exists():
            raise FileExistsError("generated task already exists; use a new output directory")
        subprocess.run(
            [
                sys.executable,
                str(repo / "scripts/data/prepare.py"),
                "--save_dir",
                str(output),
                "--benchmark",
                "synthetic",
                "--task",
                task,
                "--subset",
                "validation",
                "--tokenizer_path",
                str(args.model.resolve()),
                "--tokenizer_type",
                "hf",
                "--max_seq_length",
                "32768",
                "--model_template_type",
                template,
                "--num_samples",
                str(args.num_samples),
                "--random_seed",
                "42",
            ],
            cwd=repo / "scripts",
            check=True,
        )
        with (output / task / "validation.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        if len(rows) != args.num_samples or any(not row["outputs"] for row in rows):
            raise ValueError(f"incomplete generated task: {task}")
    (output / "manifest.json").write_text(
        json.dumps(
            dict(
                dataset="RULER",
                revision=RULER_REVISION,
                profile=args.model_profile,
                model_template_type=template,
                random_seed=42,
                split="validation",
                max_seq_length=32768,
                rows_per_task=args.num_samples,
                tasks=args.task,
            ),
            indent=2,
        )
        + "\n"
    )


def longbench(args):
    from huggingface_hub import hf_hub_download

    source = hf_hub_download(
        repo_id="caskcsg/LongBench-Pro",
        repo_type="dataset",
        filename="longbench_pro.json",
        revision=LB_REVISION,
    )
    rows = json.loads(Path(source).read_text())
    english = [row for row in rows if row["language"] == "English"]
    if len(english) != 750:
        raise ValueError("expected 750 English samples at the fixed data revision")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(english, ensure_ascii=False) + "\n")
    scorer = args.external.resolve() / "longbench_pro"
    for filename in ("modules/evaluation.py", "modules/utils.py"):
        download(
            f"https://raw.githubusercontent.com/caskcsg/longcontext/{SCORER_REVISION}/LongBench-Pro/{filename}",
            scorer / filename,
        )
    (scorer / "SOURCE.txt").write_text(
        f"https://github.com/caskcsg/longcontext/tree/{SCORER_REVISION}/LongBench-Pro\n"
    )


def main():
    p = argparse.ArgumentParser(
        description='Fetch fixed public benchmark sources and prepare the evaluated datasets.'
    )
    p.add_argument("benchmark", choices=["ruler", "longbench-pro"])
    p.add_argument("--external", type=Path, default=Path("external"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model-profile", choices=["llama31_8b_instruct", "qwen3_8b"])
    p.add_argument("--model", type=Path)
    p.add_argument("--task", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--num-samples", type=int, default=500)
    args = p.parse_args()
    if args.benchmark == "ruler":
        if args.model is None or args.model_profile is None:
            p.error("RULER requires --model and --model-profile; Qwen32 uses Qwen8-generated data")
        if not 1 <= args.num_samples <= 500:
            p.error("num-samples must be in 1..500")
        ruler(args)
    else:
        longbench(args)


if __name__ == "__main__":
    main()
