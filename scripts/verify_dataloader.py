#!/usr/bin/env python3
"""Smoke-test the PyTorch rating DataLoader."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.dataloader import create_dataloader  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--evaluable-only",
        action="store_true",
        help="Keep only rows with known train user and item",
    )
    args = parser.parse_args()

    evaluable_only = args.evaluable_only if args.evaluable_only else None

    print(f"Loading {args.split} split (batch_size={args.batch_size})")
    started = time.time()
    loader = create_dataloader(
        args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        evaluable_only=evaluable_only,
    )
    print(f"Dataset size: {len(loader.dataset):,} rows")
    print(f"Init time: {time.time() - started:.1f}s")

    for step, batch in enumerate(loader):
        print(
            f"Batch {step + 1}: "
            f"user_idx {tuple(batch['user_idx'].shape)}, "
            f"item_idx {tuple(batch['item_idx'].shape)}, "
            f"rating mean {batch['rating'].mean():.3f}, "
            f"date_days range [{batch['date_days'].min()}, {batch['date_days'].max()}]"
        )
        if step + 1 >= args.batches:
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
