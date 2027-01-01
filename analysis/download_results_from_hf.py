#!/usr/bin/env python3
"""Pull selected files of the private results dataset repo back to results/."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--repo-name", default="opd-eval-rollouts")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{args.repo_name}"
    total = 0
    for name in args.files:
        path = hf_hub_download(repo_id, name, repo_type="dataset", local_dir=str(args.results_root))
        size = Path(path).stat().st_size
        total += size
        print(f"{size / 1e6:9.1f} MB  {name}", flush=True)
    print(f"DOWNLOADED {len(args.files)} files, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
