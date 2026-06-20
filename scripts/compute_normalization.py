#!/usr/bin/env python3
"""Compute rating normalization statistics from train and apply to all splits."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEXED_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "indexed"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "normalization"
DEFAULT_NORMALIZED_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "normalized"


def compute_biases(train_path: Path) -> tuple[float, pl.DataFrame, pl.DataFrame]:
    train = pl.scan_parquet(train_path)

    global_mean = train.select(pl.col("rating").mean()).collect().item()
    if global_mean is None:
        raise ValueError(f"No ratings found in {train_path}")

    user_biases = (
        train.group_by("user_idx")
        .agg((pl.col("rating").mean() - global_mean).alias("user_bias"))
        .sort("user_idx")
        .collect()
        .with_columns(pl.col("user_bias").cast(pl.Float32))
    )

    item_biases = (
        train.group_by("item_idx")
        .agg((pl.col("rating").mean() - global_mean).alias("item_bias"))
        .sort("item_idx")
        .collect()
        .with_columns(pl.col("item_bias").cast(pl.Float32))
    )

    return global_mean, user_biases, item_biases


def apply_normalization(
    input_path: Path,
    output_path: Path,
    global_mean: float,
    user_biases: pl.DataFrame,
    item_biases: pl.DataFrame,
) -> None:
    normalized = (
        pl.scan_parquet(input_path)
        .join(user_biases.lazy(), on="user_idx", how="left")
        .join(item_biases.lazy(), on="item_idx", how="left")
        .with_columns(
            pl.col("user_bias").fill_null(0.0),
            pl.col("item_bias").fill_null(0.0),
        )
        .with_columns(
            (
                pl.col("rating")
                - global_mean
                - pl.col("user_bias")
                - pl.col("item_bias")
            )
            .cast(pl.Float32)
            .alias("adjusted_rating")
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.sink_parquet(output_path, compression="zstd")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indexed-dir",
        type=Path,
        default=DEFAULT_INDEXED_DIR,
        help="Directory containing indexed train/validation/test.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for global mean and bias Parquet files",
    )
    parser.add_argument(
        "--normalized-dir",
        type=Path,
        default=DEFAULT_NORMALIZED_DIR,
        help="Directory for normalized split Parquet files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    started = datetime.now()

    split_paths = {
        "train": args.indexed_dir / "train.parquet",
        "validation": args.indexed_dir / "validation.parquet",
        "test": args.indexed_dir / "test.parquet",
    }

    train_path = split_paths["train"]
    if not train_path.exists():
        print(f"Indexed train split not found: {train_path}", file=sys.stderr)
        print("Run scripts/build_index_mappings.py first.", file=sys.stderr)
        return 1

    for name, path in split_paths.items():
        if not path.exists():
            print(f"Missing indexed split: {path}", file=sys.stderr)
            return 1

    print(f"Computing biases from {train_path}")
    global_mean, user_biases, item_biases = compute_biases(train_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    user_bias_path = args.output_dir / "user_biases.parquet"
    item_bias_path = args.output_dir / "item_biases.parquet"
    user_biases.write_parquet(user_bias_path, compression="zstd")
    item_biases.write_parquet(item_bias_path, compression="zstd")

    print(f"  Global mean (mu): {global_mean:.6f}")
    print(f"  User biases: {user_biases.height:,} -> {user_bias_path.name}")
    print(f"  Item biases: {item_biases.height:,} -> {item_bias_path.name}")

    print(f"\nWriting normalized splits to {args.normalized_dir}")
    for split_name, input_path in split_paths.items():
        output_path = args.normalized_dir / f"{split_name}.parquet"
        apply_normalization(
            input_path,
            output_path,
            global_mean,
            user_biases,
            item_biases,
        )
        print(f"  {split_name} -> {output_path.name}")

    metadata = {
        "source_train_split": str(train_path),
        "global_mean": global_mean,
        "n_user_biases": user_biases.height,
        "n_item_biases": item_biases.height,
        "user_biases_path": str(user_bias_path),
        "item_biases_path": str(item_bias_path),
        "normalized_splits_dir": str(args.normalized_dir),
        "formula": "adjusted_rating = rating - global_mean - user_bias - item_bias",
        "oov_bias_default": 0.0,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    metadata_path = args.output_dir / "normalization_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    train_check = (
        pl.scan_parquet(args.normalized_dir / "train.parquet")
        .select(
            pl.col("rating").mean().alias("mean_rating"),
            pl.col("adjusted_rating").mean().alias("mean_adjusted"),
        )
        .collect()
    )
    print(
        f"\nSanity check (train): mean rating = {train_check['mean_rating'][0]:.6f}, "
        f"mean adjusted = {train_check['mean_adjusted'][0]:.6f}"
    )
    print(f"Metadata: {metadata_path}")
    print(f"Done in {datetime.now() - started}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
