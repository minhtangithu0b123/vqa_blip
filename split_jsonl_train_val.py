from __future__ import annotations

import argparse
import random
from pathlib import Path


def read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [line for line in f if line.strip()]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--val-output", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.val_frac < 1.0:
        raise SystemExit("--val-frac must be between 0 and 1")

    rows = read_lines(args.input)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    val_size = max(1, int(round(len(rows) * args.val_frac)))
    val_rows = rows[:val_size]
    train_rows = rows[val_size:]

    write_lines(args.train_output, train_rows)
    write_lines(args.val_output, val_rows)

    print(f"input: {args.input} ({len(rows)} rows)")
    print(f"train: {args.train_output} ({len(train_rows)} rows)")
    print(f"val: {args.val_output} ({len(val_rows)} rows)")


if __name__ == "__main__":
    main()
