#!/usr/bin/env python3
"""Build user/item index mappings from train and apply to all splits."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
DEFAULT_MAPPINGS_DIR = PROJECT_ROOT / "data" / "processed" / "mappings"
DEFAULT_INDEXED_DIR = DEFAULT_SPLITS_DIR / "indexed"


def build_user_mapping(train_path: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(train_path)
        .select("user_id")
        .unique()
        .sort("user_id")
        .with_row_index("user_idx")
        .with_columns(pl.col("user_idx").cast(pl.Int32))
        .collect()
    )


def build_item_mapping(train_path: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(train_path)
        .select("movie_id")
        .unique()
        .sort("movie_id")
        .with_row_index("item_idx")
        .with_columns(pl.col("item_idx").cast(pl.Int32))
        .collect()
    )


def apply_mappings(
    input_path: Path,
    user_mapping: pl.DataFrame,
    item_mapping: pl.DataFrame,
    output_path: Path,
) -> dict[str, int]:
    indexed = (
        pl.scan_parquet(input_path)
        .join(user_mapping.lazy(), on="user_id", how="left")
        .join(item_mapping.lazy(), on="movie_id", how="left")
        .select(
            "user_idx",
            "item_idx",
            "rating",
            "date",
            "user_id",
            "movie_id",
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    indexed.sink_parquet(output_path, compression="zstd")

    stats = (
        indexed.select(
            pl.len().alias("total"),
            pl.col("user_idx").is_not_null().sum().alias("known_user"),
            pl.col("item_idx").is_not_null().sum().alias("known_item"),
            (
                pl.col("user_idx").is_not_null() & pl.col("item_idx").is_not_null()
            )
            .sum()
            .alias("known_both"),
        )
        .collect()
        .row(0, named=True)
    )
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Directory containing train/val/test.parquet",
    )
    parser.add_argument(
        "--mappings-dir",
        type=Path,
        default=DEFAULT_MAPPINGS_DIR,
        help="Directory for user/item mapping Parquet files",
    )
    parser.add_argument(
        "--indexed-dir",
        type=Path,
        default=DEFAULT_INDEXED_DIR,
        help="Directory for indexed split Parquet files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    started = datetime.now()

    split_paths = {
        "train": args.splits_dir / "train.parquet",
        "validation": args.splits_dir / "val.parquet",
        "test": args.splits_dir / "test.parquet",
    }

    train_path = split_paths["train"]
    if not train_path.exists():
        print(f"Train split not found: {train_path}", file=sys.stderr)
        print("Run scripts/split_ratings.py first.", file=sys.stderr)
        return 1

    for name, path in split_paths.items():
        if not path.exists():
            print(f"Missing split file: {path}", file=sys.stderr)
            return 1

    print(f"Building mappings from {train_path}")
    user_mapping = build_user_mapping(train_path)
    item_mapping = build_item_mapping(train_path)

    args.mappings_dir.mkdir(parents=True, exist_ok=True)
    user_mapping_path = args.mappings_dir / "user_id_to_idx.parquet"
    item_mapping_path = args.mappings_dir / "item_id_to_idx.parquet"
    user_mapping.write_parquet(user_mapping_path, compression="zstd")
    item_mapping.write_parquet(item_mapping_path, compression="zstd")

    n_users = user_mapping.height
    n_items = item_mapping.height
    print(f"  Users: {n_users:,} -> {user_mapping_path.name}")
    print(f"  Items: {n_items:,} -> {item_mapping_path.name}")

    split_stats: dict[str, dict[str, int]] = {}
    print(f"\nWriting indexed splits to {args.indexed_dir}")
    for split_name, input_path in split_paths.items():
        output_path = args.indexed_dir / f"{split_name}.parquet"
        stats = apply_mappings(
            input_path,
            user_mapping,
            item_mapping,
            output_path,
        )
        split_stats[split_name] = stats
        known_both = stats["known_both"]
        total = stats["total"]
        print(
            f"  {split_name}: {known_both:,}/{total:,} rows with known user+item "
            f"({known_both / total:.2%}) -> {output_path.name}"
        )

    metadata = {
        "source_train_split": str(train_path),
        "n_users": n_users,
        "n_items": n_items,
        "user_mapping": str(user_mapping_path),
        "item_mapping": str(item_mapping_path),
        "indexed_splits_dir": str(args.indexed_dir),
        "split_stats": split_stats,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    metadata_path = args.mappings_dir / "index_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"\nMetadata: {metadata_path}")
    print(f"Done in {datetime.now() - started}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
