#!/usr/bin/env python3
"""Download the Naiad I2M2 Challenge dataset from Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = "saget-antoine/naiad-i2m2-challenge"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repo ID.")
    parser.add_argument("--output-dir", default="data", help="Local target directory.")
    parser.add_argument(
        "--skip-raw-pc",
        action="store_true",
        help="Only download splits and external context (~100 MB), skipping the 1.6 GB raw PC corpus.",
    )
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ignore_patterns = ["raw/pc/pc/*"] if args.skip_raw_pc else None

    print(f"Downloading {args.repo_id} -> {out.resolve()} ...")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(out),
        ignore_patterns=ignore_patterns,
    )
    print("Download complete.")


if __name__ == "__main__":
    main()
