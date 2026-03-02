#!/usr/bin/env python3
"""Download the public CJE Arena sample files needed for this replication."""

from __future__ import annotations

import argparse
import pathlib
import urllib.request

BASE = "https://raw.githubusercontent.com/cimo-labs/cje/main/examples/arena_sample"
FILES = {
    "fresh_draws/base_responses.jsonl": "base_responses.jsonl",
    "probe_slice/clone_probe.jsonl": "clone_probe.jsonl",
    "probe_slice/parallel_universe_prompt_probe.jsonl": "parallel_universe_prompt_probe.jsonl",
    "probe_slice/unhelpful_probe.jsonl": "unhelpful_probe.jsonl",
    "README.md": "cje_arena_sample_README.md",
}


def download(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response:
        dest.write_bytes(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for remote, local in FILES.items():
        url = f"{BASE}/{remote}"
        dest = args.out_dir / local
        print(f"Downloading {url} -> {dest}")
        download(url, dest)

    print("Done.")


if __name__ == "__main__":
    main()
