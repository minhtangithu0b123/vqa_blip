"""
Convert PMC-VQA multiple-choice CSV into JSONL.

Output format:
{
  "image": ".../image.jpg",
  "question": "Question: ...\nChoices:\nA. ...\nB. ...\nC. ...\nD. ...\nAnswer:",
  "answer": "A"
}
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterable


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


def pick_existing_path(candidates: Iterable[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def build_image_index(image_root: Path) -> dict[str, Path]:
    image_index = {}

    for p in image_root.rglob("*"):
        if p.is_file():
            image_index[p.name] = p

    return image_index


def resolve_image_path(
    image_root: Path | None,
    figure_pat: str,
    image_index: dict[str, Path] | None = None,
) -> Path:
    raw = Path(figure_pat.strip())

    if image_root is None:
        return raw

    if raw.is_absolute() and raw.exists():
        return raw

    direct = image_root / raw
    if direct.exists():
        return direct

    if image_index is not None:
        # filename đã có extension
        if raw.name in image_index:
            return image_index[raw.name]

        # filename chưa có extension
        if raw.suffix == "":
            for ext in IMAGE_EXTS:
                candidate = f"{raw.name}{ext}"
                if candidate in image_index:
                    return image_index[candidate]

    return direct


def build_prompt(question: str, choices: list[str]) -> str:
    lines = [f"Question: {question.strip()}", "Choices:"]
    labels = ["A", "B", "C", "D"]

    for label, choice in zip(labels, choices):
        lines.append(f"{label}. {choice.strip()}")

    lines.append("Answer:")
    return "\n".join(lines)


def clean_choice(text: str | None) -> str:
    text = (text or "").strip()
    text = re.sub(r"^[A-Da-d]\s*[:.)-]\s*", "", text)
    return text.strip()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Input PMC-VQA CSV",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output JSONL path",
    )

    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Folder containing images",
    )

    parser.add_argument("--figure-col", type=str, default="Figure_path")
    parser.add_argument("--question-col", type=str, default="Question")
    parser.add_argument("--choice-a-col", type=str, default="Choice A")
    parser.add_argument("--choice-b-col", type=str, default="Choice B")
    parser.add_argument("--choice-c-col", type=str, default="Choice C")
    parser.add_argument("--choice-d-col", type=str, default="Choice D")
    parser.add_argument("--answer-col", type=str, default="Answer")
    parser.add_argument("--split-col", type=str, default="split")

    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Optional split filter",
    )

    parser.add_argument(
        "--delimiter",
        type=str,
        default=None,
        help="CSV delimiter",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of rows",
    )

    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    if not args.image_root.exists():
        raise FileNotFoundError(
            f"Image root not found: {args.image_root}"
        )

    print("Building image index...")
    image_index = build_image_index(args.image_root)
    print(f"Indexed {len(image_index)} images")

    def open_reader():
        f = args.csv.open(
            "r",
            encoding="utf-8",
            newline="",
        )

        if args.delimiter is not None:
            return f, csv.DictReader(
                f,
                delimiter=args.delimiter,
            )

        sample = f.read(4096)
        f.seek(0)

        try:
            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=[",", ";", "\t", "|"],
            )
        except csv.Error:
            dialect = csv.get_dialect("excel")

        return f, csv.DictReader(
            f,
            dialect=dialect,
        )

    rows_out = 0
    rows_skipped = 0

    with args.output.open(
        "w",
        encoding="utf-8",
    ) as f_out:

        f_in, reader = open_reader()

        with f_in:
            for row in reader:

                row_split = (
                    (row.get(args.split_col) or "")
                    .strip()
                    .lower()
                )

                if (
                    args.split is not None
                    and row_split != args.split.lower()
                ):
                    continue

                figure_pat = (
                    row.get(args.figure_col) or ""
                ).strip()

                question = (
                    row.get(args.question_col) or ""
                ).strip()

                answer = (
                    row.get(args.answer_col) or ""
                ).strip()

                choice_a = clean_choice(
                    row.get(args.choice_a_col)
                )
                choice_b = clean_choice(
                    row.get(args.choice_b_col)
                )
                choice_c = clean_choice(
                    row.get(args.choice_c_col)
                )
                choice_d = clean_choice(
                    row.get(args.choice_d_col)
                )

                if (
                    not figure_pat
                    or not question
                    or not answer
                ):
                    rows_skipped += 1
                    continue

                if not all(
                    [
                        choice_a,
                        choice_b,
                        choice_c,
                        choice_d,
                    ]
                ):
                    rows_skipped += 1
                    continue

                image_path = resolve_image_path(
                    args.image_root,
                    figure_pat,
                    image_index,
                )

                if not image_path.exists():
                    rows_skipped += 1
                    continue

                prompt = build_prompt(
                    question,
                    [
                        choice_a,
                        choice_b,
                        choice_c,
                        choice_d,
                    ],
                )

                payload = {
                    "image": str(image_path).replace(
                        "\\",
                        "/",
                    ),
                    "question": prompt,
                    "answer": answer,
                }

                f_out.write(
                    json.dumps(
                        payload,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                rows_out += 1

                if (
                    args.limit is not None
                    and rows_out >= args.limit
                ):
                    break

    print(f"Wrote {rows_out} rows to {args.output}")
    print(f"Skipped {rows_skipped} rows")


if __name__ == "__main__":
    main()