#!/usr/bin/env python3
"""Split parsed ratings into temporal train / validation / test sets."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ratings.parquet"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"

DEFAULT_TRAIN_FRACTION = 0.80
DEFAULT_TEST_FRACTION = 0.10


def load_daily_counts(input_path: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(input_path)
        .group_by("date")
        .agg(pl.len().alias("count"))
        .sort("date")
        .collect()
    )


def find_test_start(
    daily: pl.DataFrame,
    total: int,
    test_fraction: float,
) -> tuple[date, int]:
    """Pick the earliest date whose tail reaches the target test fraction."""
    target_test = int(round(total * test_fraction))

    cum_from_end = 0
    best_start = daily["date"][-1]
    best_test_count = 0
    best_diff = abs(cum_from_end - target_test)

    for row in reversed(list(daily.iter_rows(named=True))):
        diff = abs(cum_from_end - target_test)
        if diff < best_diff:
            best_diff = diff
            best_start = row["date"]
            best_test_count = cum_from_end
        cum_from_end += row["count"]

    return best_start, best_test_count


def find_train_val_split(
    daily: pl.DataFrame,
    total: int,
    train_fraction: float,
) -> tuple[date, int]:
    """Pick the train/validation boundary to hit the target train fraction."""
    target_train = int(round(total * train_fraction))

    cum_before = 0
    best_split = daily["date"][0]
    best_train_count = 0
    best_diff = abs(cum_before - target_train)

    for row in daily.iter_rows(named=True):
        diff = abs(cum_before - target_train)
        if diff < best_diff:
            best_diff = diff
            best_split = row["date"]
            best_train_count = cum_before
        cum_before += row["count"]

    return best_split, best_train_count


def find_split_dates(
    input_path: Path,
    train_fraction: float,
    test_fraction: float,
) -> tuple[date, date, int]:
    total = pl.scan_parquet(input_path).select(pl.len()).collect().item()
    daily = load_daily_counts(input_path)

    test_start, _ = find_test_start(daily, total, test_fraction)
    train_val_split, _ = find_train_val_split(daily, total, train_fraction)

    if train_val_split >= test_start:
        raise ValueError(
            f"Computed train/validation split ({train_val_split}) is not before "
            f"test start ({test_start}). Try lowering train_fraction or "
            f"test_fraction."
        )

    return train_val_split, test_start, total


def split_boundaries(train_val_split: date, test_start: date) -> dict[str, str]:
    return {
        "train": f"date < {train_val_split.isoformat()}",
        "validation": (
            f"{train_val_split.isoformat()} <= date < {test_start.isoformat()}"
        ),
        "test": f"date >= {test_start.isoformat()}",
    }


def assign_split_expr(train_val_split: date, test_start: date) -> pl.Expr:
    return (
        pl.when(pl.col("date") < train_val_split)
        .then(pl.lit("train"))
        .when(pl.col("date") < test_start)
        .then(pl.lit("validation"))
        .otherwise(pl.lit("test"))
    )


def compute_split_stats(
    lf: pl.LazyFrame,
    train_val_split: date,
    test_start: date,
) -> pl.DataFrame:
    return (
        lf.with_columns(assign_split_expr(train_val_split, test_start).alias("split"))
        .group_by("split")
        .agg(pl.len().alias("count"))
        .sort("split")
        .collect()
    )


def write_splits(
    input_path: Path,
    output_dir: Path,
    train_val_split: date,
    test_start: date,
) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    lf = pl.scan_parquet(input_path)

    split_paths = {
        "train": output_dir / "train.parquet",
        "validation": output_dir / "val.parquet",
        "test": output_dir / "test.parquet",
    }

    (
        lf.filter(pl.col("date") < train_val_split)
        .sink_parquet(split_paths["train"], compression="zstd")
    )
    (
        lf.filter(
            (pl.col("date") >= train_val_split) & (pl.col("date") < test_start)
        )
        .sink_parquet(split_paths["validation"], compression="zstd")
    )
    (
        lf.filter(pl.col("date") >= test_start)
        .sink_parquet(split_paths["test"], compression="zstd")
    )

    stats = compute_split_stats(lf, train_val_split, test_start)
    return {row["split"]: row["count"] for row in stats.iter_rows(named=True)}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to ratings.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for split Parquet files",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=DEFAULT_TRAIN_FRACTION,
        help="Target fraction of all ratings assigned to train (default: 0.80)",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=DEFAULT_TEST_FRACTION,
        help="Target fraction of all ratings assigned to test (default: 0.10)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    started = datetime.now()

    if not args.input.exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        print("Run scripts/parse_ratings.py first.", file=sys.stderr)
        return 1

    train_val_split, test_start, total = find_split_dates(
        args.input,
        args.train_fraction,
        args.test_fraction,
    )

    print(f"Splitting {args.input}")
    print(f"Target fractions: train {args.train_fraction:.0%}, test {args.test_fraction:.0%}")
    print(f"Computed train/validation boundary: {train_val_split.isoformat()}")
    print(f"Computed validation/test boundary:   {test_start.isoformat()}")
    print("Boundaries:")
    for split_name, rule in split_boundaries(train_val_split, test_start).items():
        print(f"  {split_name}: {rule}")

    counts = write_splits(args.input, args.output_dir, train_val_split, test_start)

    metadata = {
        "source": str(args.input),
        "train_fraction_target": args.train_fraction,
        "test_fraction_target": args.test_fraction,
        "train_val_split": train_val_split.isoformat(),
        "test_start": test_start.isoformat(),
        "boundaries": split_boundaries(train_val_split, test_start),
        "counts": counts,
        "total": total,
        "fractions": {k: round(v / total, 4) for k, v in counts.items()},
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    metadata_path = args.output_dir / "split_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print()
    print(f"{'Split':<12} {'Count':>12} {'Fraction':>10}")
    print("-" * 36)
    for split_name in ("train", "validation", "test"):
        count = counts[split_name]
        fraction = count / total
        print(f"{split_name:<12} {count:>12,} {fraction:>10.2%}")

    print(f"\nWrote splits to {args.output_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Done in {datetime.now() - started}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
