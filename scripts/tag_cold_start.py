#!/usr/bin/env python3
"""Tag cold-start users and build evaluation subsets."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEXED_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "indexed"
DEFAULT_NORMALIZED_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "normalized"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "cold_start"
DEFAULT_ANNOTATED_DIR = PROJECT_ROOT / "data" / "processed" / "splits" / "annotated"

BUCKET_LABELS = ("cold", "warm", "active", "power")
BUCKET_RANGES = {
    "cold": "1-5",
    "warm": "6-20",
    "active": "21-50",
    "power": "50+",
}


def activity_bucket_expr(count_col: str = "rating_count") -> pl.Expr:
    return (
        pl.when(pl.col(count_col) <= 5)
        .then(pl.lit("cold"))
        .when(pl.col(count_col) <= 20)
        .then(pl.lit("warm"))
        .when(pl.col(count_col) <= 50)
        .then(pl.lit("active"))
        .otherwise(pl.lit("power"))
    )


def build_user_activity(train_path: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(train_path)
        .group_by("user_idx")
        .agg(pl.len().alias("train_rating_count"))
        .with_columns(activity_bucket_expr("train_rating_count").alias("user_activity_bucket"))
        .sort("user_idx")
        .collect()
        .with_columns(pl.col("train_rating_count").cast(pl.Int32))
    )


def annotate_split(
    input_path: Path,
    output_path: Path,
    user_activity: pl.DataFrame,
) -> dict[str, int | float]:
    annotated = (
        pl.scan_parquet(input_path)
        .join(user_activity.lazy(), on="user_idx", how="left")
        .with_columns(
            pl.col("user_idx").is_not_null().alias("is_train_user"),
            pl.col("item_idx").is_not_null().alias("is_train_item"),
        )
        .with_columns(
            (pl.col("is_train_user") & pl.col("is_train_item")).alias("is_evaluable")
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.sink_parquet(output_path, compression="zstd")

    stats = (
        annotated.select(
            pl.len().alias("total"),
            pl.col("is_train_user").sum().alias("train_user_rows"),
            pl.col("is_train_item").sum().alias("train_item_rows"),
            pl.col("is_evaluable").sum().alias("evaluable_rows"),
            pl.col("user_idx").is_null().sum().alias("new_user_rows"),
        )
        .collect()
        .row(0, named=True)
    )

    bucket_stats = (
        annotated.filter(pl.col("is_train_user"))
        .group_by("user_activity_bucket")
        .agg(pl.len().alias("rows"))
        .collect()
    )
    stats["train_user_buckets"] = {
        row["user_activity_bucket"]: row["rows"]
        for row in bucket_stats.iter_rows(named=True)
        if row["user_activity_bucket"] is not None
    }

    return stats


def write_eval_subset(
    annotated_path: Path,
    output_path: Path,
    filter_expr: pl.Expr,
) -> dict[str, int]:
    subset = pl.scan_parquet(annotated_path).filter(filter_expr)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset.sink_parquet(output_path, compression="zstd")

    summary = (
        subset.select(
            pl.len().alias("rows"),
            pl.col("user_id").n_unique().alias("unique_users"),
        )
        .collect()
        .row(0, named=True)
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indexed-dir",
        type=Path,
        default=DEFAULT_INDEXED_DIR,
        help="Directory containing indexed train split",
    )
    parser.add_argument(
        "--normalized-dir",
        type=Path,
        default=DEFAULT_NORMALIZED_DIR,
        help="Directory containing normalized splits",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for user activity and eval subsets",
    )
    parser.add_argument(
        "--annotated-dir",
        type=Path,
        default=DEFAULT_ANNOTATED_DIR,
        help="Directory for annotated split Parquet files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    started = datetime.now()

    train_indexed = args.indexed_dir / "train.parquet"
    if not train_indexed.exists():
        print(f"Indexed train split not found: {train_indexed}", file=sys.stderr)
        print("Run scripts/build_index_mappings.py first.", file=sys.stderr)
        return 1

    split_paths = {
        "train": args.normalized_dir / "train.parquet",
        "validation": args.normalized_dir / "validation.parquet",
        "test": args.normalized_dir / "test.parquet",
    }
    for name, path in split_paths.items():
        if not path.exists():
            print(f"Missing normalized split: {path}", file=sys.stderr)
            print("Run scripts/compute_normalization.py first.", file=sys.stderr)
            return 1

    print(f"Building user activity from {train_indexed}")
    user_activity = build_user_activity(train_indexed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    activity_path = args.output_dir / "user_activity.parquet"
    user_activity.write_parquet(activity_path, compression="zstd")

    activity_summary = (
        user_activity.group_by("user_activity_bucket")
        .agg(
            pl.len().alias("users"),
            pl.col("train_rating_count").sum().alias("train_ratings"),
        )
        .sort("user_activity_bucket")
    )

    print(f"  Saved {user_activity.height:,} users -> {activity_path.name}")
    for row in activity_summary.iter_rows(named=True):
        bucket = row["user_activity_bucket"]
        label = BUCKET_RANGES.get(bucket, bucket)
        print(
            f"    {bucket} ({label}): {row['users']:,} users, "
            f"{row['train_ratings']:,} train ratings"
        )

    print(f"\nWriting annotated splits to {args.annotated_dir}")
    split_stats: dict[str, dict] = {}
    for split_name, input_path in split_paths.items():
        output_path = args.annotated_dir / f"{split_name}.parquet"
        stats = annotate_split(input_path, output_path, user_activity)
        split_stats[split_name] = stats
        evaluable = stats["evaluable_rows"]
        total = stats["total"]
        print(
            f"  {split_name}: {evaluable:,}/{total:,} evaluable rows "
            f"({evaluable / total:.2%}) -> {output_path.name}"
        )

    print(f"\nWriting cold-start eval subsets to {args.output_dir}")
    test_annotated = args.annotated_dir / "test.parquet"

    cold_users_path = args.output_dir / "test_cold_users.parquet"
    cold_users_stats = write_eval_subset(
        test_annotated,
        cold_users_path,
        ~pl.col("is_train_user"),
    )
    print(
        f"  test_cold_users: {cold_users_stats['rows']:,} rows, "
        f"{cold_users_stats['unique_users']:,} new users"
    )

    sparse_users_path = args.output_dir / "test_sparse_users.parquet"
    sparse_users_stats = write_eval_subset(
        test_annotated,
        sparse_users_path,
        pl.col("is_train_user") & (pl.col("user_activity_bucket") == "cold"),
    )
    print(
        f"  test_sparse_users: {sparse_users_stats['rows']:,} rows, "
        f"{sparse_users_stats['unique_users']:,} sparse train users"
    )

    metadata = {
        "bucket_definitions": {
            bucket: BUCKET_RANGES[bucket] for bucket in BUCKET_LABELS
        },
        "user_activity_path": str(activity_path),
        "annotated_splits_dir": str(args.annotated_dir),
        "train_activity_summary": {
            row["user_activity_bucket"]: {
                "users": row["users"],
                "train_ratings": row["train_ratings"],
            }
            for row in activity_summary.iter_rows(named=True)
        },
        "split_stats": split_stats,
        "eval_subsets": {
            "test_cold_users": {
                "path": str(cold_users_path),
                **cold_users_stats,
                "description": "Test rows from users never seen in training",
            },
            "test_sparse_users": {
                "path": str(sparse_users_path),
                **sparse_users_stats,
                "description": "Test rows from train users with 1-5 training ratings",
            },
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    metadata_path = args.output_dir / "cold_start_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"\nMetadata: {metadata_path}")
    print(f"Done in {datetime.now() - started}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
