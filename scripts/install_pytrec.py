#!/usr/bin/env python3

import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request


def archive(url, destination):
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as source:
        source.extractall(destination, filter="data")


def prepare(root):
    with urllib.request.urlopen(
        "https://pypi.org/pypi/pytrec-eval/0.5/json", timeout=60
    ) as response:
        metadata = json.load(response)
    package = root / "pytrec_eval-0.5"
    if not package.exists():
        url = next(x["url"] for x in metadata["urls"] if x["packagetype"] == "sdist")
        archive(url, root)
    if not (package / "trec_eval/trec_eval.h").exists():
        archive("https://codeload.github.com/usnistgov/trec_eval/tar.gz/refs/tags/v9.0.8", root)
        shutil.move(str(root / "trec_eval-9.0.8"), str(package / "trec_eval"))
    return package


def main():
    p = argparse.ArgumentParser(
        description='Build pytrec-eval 0.5 with its original trec_eval 9.0.8 source dependency.'
    )
    p.add_argument(
        "--source-dir",
        type=Path,
        help="reuse/download sources for transfer to an offline build host",
    )
    p.add_argument("--download-only", action="store_true")
    args = p.parse_args()
    if args.download_only and args.source_dir is None:
        p.error("download-only requires source-dir")

    def build(root):
        root.mkdir(parents=True, exist_ok=True)
        package = root / "pytrec_eval-0.5"
        if not (package / "trec_eval/trec_eval.h").exists():
            package = prepare(root)
        if not args.download_only:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", str(package.resolve())], check=True
            )

    if args.source_dir is not None:
        build(args.source_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="compkv-pytrec-") as work:
            build(Path(work))


if __name__ == "__main__":
    main()
