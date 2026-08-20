from __future__ import annotations

import argparse
import json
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


def group_lines(lines: list[str], group_key: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for index, line in enumerate(lines):
        obj = json.loads(line)
        key = str(obj.get(group_key) or f"__missing_{index}")
        groups.setdefault(key, []).append(line)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--val-output", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-key",
        type=str,
        default="image",
        help="Keep all rows with the same group key in the same split. Default prevents same-image leakage.",
    )
    parser.add_argument(
        "--no-group",
        action="store_true",
        help="Old behavior: split individual rows. Not recommended for VQA with multiple QA per image.",
    )
    args = parser.parse_args()

    if not 0.0 < args.val_frac < 1.0:
        raise SystemExit("--val-frac must be between 0 and 1")

    rows = read_lines(args.input)
    rng = random.Random(args.seed)
    if args.no_group:
        rng.shuffle(rows)
        val_size = max(1, int(round(len(rows) * args.val_frac)))
        val_rows = rows[:val_size]
        train_rows = rows[val_size:]
        num_groups = len(rows)
        val_groups = val_size
    else:
        groups = group_lines(rows, args.group_key)
        group_items = list(groups.items())
        rng.shuffle(group_items)
        target_val_rows = max(1, int(round(len(rows) * args.val_frac)))
        val_rows = []
        train_rows = []
        val_group_keys = set()
        for key, group in group_items:
            if len(val_rows) < target_val_rows:
                val_rows.extend(group)
                val_group_keys.add(key)
            else:
                train_rows.extend(group)
        num_groups = len(groups)
        val_groups = len(val_group_keys)

    write_lines(args.train_output, train_rows)
    write_lines(args.val_output, val_rows)

    print(f"input: {args.input} ({len(rows)} rows)")
    print(f"train: {args.train_output} ({len(train_rows)} rows)")
    print(f"val: {args.val_output} ({len(val_rows)} rows)")
    print(f"groups: {num_groups}")
    print(f"val groups: {val_groups}")
    if not args.no_group:
        print(f"group key: {args.group_key}")


if __name__ == "__main__":
    main()
