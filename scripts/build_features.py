#!/usr/bin/env python3
"""Build and cache the Nov 25 strong baseline feature matrices directly from raw data."""

from __future__ import annotations

import argparse

from naiad_challenge.features import build_all_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="Path to downloaded HF dataset.")
    parser.add_argument("--cache-dir", default="artifacts/features", help="Where to save feature matrices.")
    parser.add_argument("--threads", type=int, default=4, help="Arrow / Numba / DuckDB thread count.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if cached files exist.")
    args = parser.parse_args()

    x_train, x_test = build_all_features(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        threads=args.threads,
        force=args.force,
    )
    print(f"Saved train features: {x_train.shape}, test features: {x_test.shape}")


if __name__ == "__main__":
    main()
