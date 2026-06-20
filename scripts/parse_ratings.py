#!/usr/bin/env python3
"""Parse Netflix Prize combined_data files into columnar Parquet."""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

RATINGS_SCHEMA = pa.schema(
    [
        ("user_id", pa.int32()),
        ("movie_id", pa.int16()),
        ("rating", pa.float32()),
        ("date", pa.date32()),
    ]
)

COMBINED_DATA_GLOB = "combined_data_*.txt"


def parse_date(value: str) -> date:
    return date.fromisoformat(value)


def iter_ratings(paths: list[Path], max_rows: int | None = None):
    rows_read = 0
    movie_id: int | None = None

    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue

                if line.endswith(":"):
                    movie_id = int(line[:-1])
                    continue

                if movie_id is None:
                    raise ValueError(f"Rating row before movie header in {path}")

                user_id_str, rating_str, date_str = line.split(",", 2)
                yield int(user_id_str), movie_id, float(rating_str), parse_date(date_str)

                rows_read += 1
                if max_rows is not None and rows_read >= max_rows:
                    return


def write_ratings_parquet(
    paths: list[Path],
    output_path: Path,
    batch_size: int,
    max_rows: int | None = None,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    user_ids: list[int] = []
    movie_ids: list[int] = []
    ratings: list[float] = []
    dates: list[date] = []
    total_rows = 0

    writer: pq.ParquetWriter | None = None

    def flush_batch() -> None:
        nonlocal writer, total_rows
        if not user_ids:
            return

        table = pa.table(
            {
                "user_id": pa.array(user_ids, type=pa.int32()),
                "movie_id": pa.array(movie_ids, type=pa.int16()),
                "rating": pa.array(ratings, type=pa.float32()),
                "date": pa.array(dates, type=pa.date32()),
            },
            schema=RATINGS_SCHEMA,
        )

        if writer is None:
            writer = pq.ParquetWriter(output_path, RATINGS_SCHEMA, compression="zstd")
        writer.write_table(table)

        total_rows += len(user_ids)
        user_ids.clear()
        movie_ids.clear()
        ratings.clear()
        dates.clear()

    for user_id, movie_id, rating, rating_date in iter_ratings(paths, max_rows=max_rows):
        user_ids.append(user_id)
        movie_ids.append(movie_id)
        ratings.append(rating)
        dates.append(rating_date)

        if len(user_ids) >= batch_size:
            flush_batch()

    flush_batch()

    if writer is not None:
        writer.close()
    elif output_path.exists():
        output_path.unlink()

    return total_rows


def parse_movie_titles(input_path: Path, output_path: Path) -> int:
    movie_ids: list[int] = []
    years: list[int] = []
    titles: list[str] = []

    with input_path.open("r", encoding="latin-1") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            movie_id_str, year_str, title = line.split(",", 2)
            movie_ids.append(int(movie_id_str))
            years.append(None if year_str == "NULL" else int(year_str))
            titles.append(title)

    df = pl.DataFrame(
        {
            "movie_id": pl.Series(movie_ids, dtype=pl.Int16),
            "year": pl.Series(years, dtype=pl.Int16),
            "title": pl.Series(titles, dtype=pl.Utf8),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path, compression="zstd")
    return df.height


def discover_combined_data_files(input_dir: Path) -> list[Path]:
    paths = sorted(input_dir.glob(COMBINED_DATA_GLOB))
    if not paths:
        raise FileNotFoundError(
            f"No files matching {COMBINED_DATA_GLOB} found in {input_dir}"
        )
    return paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing combined_data_*.txt and movie_titles.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for processed Parquet files",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1_000_000,
        help="Number of ratings to buffer before writing a Parquet batch",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row limit for quick test runs",
    )
    parser.add_argument(
        "--skip-movies",
        action="store_true",
        help="Only parse ratings, not movie_titles.csv",
    )
    parser.add_argument(
        "--skip-ratings",
        action="store_true",
        help="Only parse movie_titles.csv, not combined_data files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    started = datetime.now()

    if not args.skip_ratings:
        combined_paths = discover_combined_data_files(args.input_dir)
        ratings_output = args.output_dir / "ratings.parquet"

        print(f"Parsing {len(combined_paths)} rating files from {args.input_dir}")
        for path in combined_paths:
            print(f"  - {path.name}")

        rating_rows = write_ratings_parquet(
            combined_paths,
            ratings_output,
            batch_size=args.batch_size,
            max_rows=args.max_rows,
        )
        print(f"Wrote {rating_rows:,} ratings to {ratings_output}")

    if not args.skip_movies:
        movie_input = args.input_dir / "movie_titles.csv"
        movie_output = args.output_dir / "movie_titles.parquet"
        movie_rows = parse_movie_titles(movie_input, movie_output)
        print(f"Wrote {movie_rows:,} movies to {movie_output}")

    elapsed = datetime.now() - started
    print(f"Done in {elapsed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
