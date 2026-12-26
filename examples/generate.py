"""Run greedy CompKV decoding on a single user message."""

import argparse
import os
import sys
from pathlib import Path

from kv_decode.config import MODEL_NAMES, load_config
from kv_decode.runner import DecodeRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Hugging Face checkpoint directory")
    parser.add_argument("--model-profile", choices=MODEL_NAMES, default="llama31_8b_instruct")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path, help="UTF-8 text containing the entire message")
    parser.add_argument("--budget", type=int, choices=(128, 256, 512, 1024, 2048, 4096), default=512)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else args.prompt
    if not prompt.strip() or args.max_new_tokens < 1:
        parser.error("provide a nonempty prompt and a positive --max-new-tokens")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = load_config(model_profile=args.model_profile)
    runner = DecodeRunner.from_pretrained(config, model_name_or_path=args.model)
    options = {"enable_thinking": False} if args.model_profile.startswith("qwen3") else {}
    chat = runner.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        **options,
    )
    with runner.prefill_text(chat, add_special_tokens=False) as session:
        result = session.generate(
            "cgf_mq_native",
            budget_tokens=args.budget,
            cgf_group_rank=config.cgf_group_rank,
            max_new_tokens=args.max_new_tokens,
            skip_special_tokens=True,
        )
        stats = result.stats
        summary = "prefill only"
        if stats["selection_calls"]:
            selected = stats["selected_blocks_max"]
            available = stats["available_blocks_max"]
            mode = "sparse" if selected < available else "all selected"
            summary = f"{mode}, {selected}/{available} blocks at last step"
        print(f"Prompt tokens: {session.prompt_tokens}, {summary}", file=sys.stderr)
        print(result.text)


if __name__ == "__main__":
    main()
