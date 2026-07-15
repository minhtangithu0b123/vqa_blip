"""
Convert PMC-VQA CSV into a JSONL format that supports blank-question evaluation.

This script keeps the original question, but also writes a `blank_question`
field that can be used by `instructblip_pmc_vqa_two_stage.py --eval-format blank`.

The output rows look like:

  {
    "image": ".../PMC1234_fig1.jpg",
    "question": "What is shown in the image?",
    "blank_question": "Fill in the blank: What is shown in the image?\nAnswer:",
    "answer": "Mammography",
    "choices": ["A: Mammography", "B: CT Scan", "C: MRI", "D: X-ray"]
  }

The script is flexible about column names so it can match your CSV screenshot.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


def pick_existing_path(candidates: Iterable[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def build_image_index(image_root: Path) -> dict[str, Path]:
    image_index: dict[str, Path] = {}
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            image_index.setdefault(path.name, path)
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

    figures_direct = image_root / "figures" / raw.name
    if figures_direct.exists():
        return figures_direct

    if image_index is not None and raw.name in image_index:
        return image_index[raw.name]

    if raw.suffix == "":
        stem = raw.name
        candidates = [image_root / f"{stem}{ext}" for ext in IMAGE_EXTS]
        found = pick_existing_path(candidates)
        if found is not None:
            return found

        matches = list(image_root.rglob(f"{stem}.*"))
        if matches:
            return matches[0]

    matches = list(image_root.rglob(raw.name))
    if matches:
        return matches[0]

    return direct


def clean_cell(value: str | None) -> str:
    return "" if value is None else str(value).strip()


def build_blank_question(question: str, blank_template: str) -> str:
    question = question.strip()
    if "{question}" in blank_template:
        return blank_template.format(question=question)
    return f"{blank_template.strip()} {question}".strip()


def strip_choice_prefix(choice: str) -> str:
    choice = choice.strip()
    if ":" in choice:
        prefix, rest = choice.split(":", 1)
        if prefix.strip().upper() in {"A", "B", "C", "D"}:
            return rest.strip()
    if "." in choice:
        prefix, rest = choice.split(".", 1)
        if prefix.strip().upper() in {"A", "B", "C", "D"}:
            return rest.strip()
    return choice


def answer_text_from_label(answer: str, choices: dict[str, str]) -> str:
    label = answer.strip().upper()
    if label in choices:
        return strip_choice_prefix(choices[label])
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True, help="Input PMC-VQA CSV")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Folder that contains PMC-VQA images",
    )
    parser.add_argument("--figure-col", type=str, default="Figure_path")
    parser.add_argument("--question-col", type=str, default="Question")
    parser.add_argument("--answer-col", type=str, default="Answer")
    parser.add_argument("--choice-a-col", type=str, default="Choice A")
    parser.add_argument("--choice-b-col", type=str, default="Choice B")
    parser.add_argument("--choice-c-col", type=str, default="Choice C")
    parser.add_argument("--choice-d-col", type=str, default="Choice D")
    parser.add_argument("--split-col", type=str, default="split")
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Optional split filter, e.g. train/test",
    )
    parser.add_argument(
        "--blank-template",
        type=str,
        default="Fill in the blank: {question}\nAnswer:",
        help="Template used to build the blank prompt",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of rows to convert",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.csv}")
    if not args.image_root.exists():
        raise FileNotFoundError(f"Image root not found: {args.image_root}")

    print(f"Indexing images under {args.image_root} ...")
    image_index = build_image_index(args.image_root)
    print(f"Indexed {len(image_index)} image file(s)")

    rows_out = 0
    with args.csv.open("r", encoding="utf-8", newline="") as f_in, args.output.open(
        "w", encoding="utf-8"
    ) as f_out:
        reader = csv.DictReader(f_in)
        for row in reader:
            if args.split is not None:
                row_split = clean_cell(row.get(args.split_col)).lower()
                if row_split != args.split.lower():
                    continue

            figure_pat = clean_cell(row.get(args.figure_col))
            question = clean_cell(row.get(args.question_col))
            answer = clean_cell(row.get(args.answer_col))
            choice_a = clean_cell(row.get(args.choice_a_col))
            choice_b = clean_cell(row.get(args.choice_b_col))
            choice_c = clean_cell(row.get(args.choice_c_col))
            choice_d = clean_cell(row.get(args.choice_d_col))

            if not figure_pat or not question or not answer:
                continue

            choices_by_label = {
                "A": choice_a,
                "B": choice_b,
                "C": choice_c,
                "D": choice_d,
            }
            answer_text = answer_text_from_label(answer, choices_by_label)
            image_path = resolve_image_path(args.image_root, figure_pat, image_index)
            blank_question = build_blank_question(question, args.blank_template)

            payload = {
                "image": str(image_path).replace("\\", "/"),
                "question": question,
                "blank_question": blank_question,
                "answer": answer_text,
                "answer_label": answer if answer.strip().upper() in choices_by_label else None,
            }

            choices = [c for c in [choice_a, choice_b, choice_c, choice_d] if c]
            if choices:
                payload["choices"] = choices

            f_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
            rows_out += 1

            if args.limit is not None and rows_out >= args.limit:
                break

    print(f"Wrote {rows_out} rows to {args.output}")


if __name__ == "__main__":
    main()
