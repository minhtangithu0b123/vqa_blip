"""
Convert PMC-VQA CSV into a mixed JSONL training format.

For each CSV row, this script writes up to two JSONL samples:
1. choice sample: model learns to answer A/B/C/D
2. blank sample: model learns to answer free-text answer

This is useful when one checkpoint should support both:
- `--eval-format choice`
- `--eval-format blank`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


def clean_cell(value: str | None) -> str:
    return "" if value is None else str(value).strip()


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
    image_root: Path,
    figure_path: str,
    image_index: dict[str, Path] | None = None,
) -> Path:
    raw = Path(figure_path.strip())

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
        candidates = [image_root / f"{raw.name}{ext}" for ext in IMAGE_EXTS]
        found = pick_existing_path(candidates)
        if found is not None:
            return found

        matches = list(image_root.rglob(f"{raw.name}.*"))
        if matches:
            return matches[0]

    matches = list(image_root.rglob(raw.name))
    if matches:
        return matches[0]

    return direct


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


def answer_text_from_label(answer: str, choices_by_label: dict[str, str]) -> str:
    label = answer.strip().upper()
    if label in choices_by_label and choices_by_label[label]:
        return strip_choice_prefix(choices_by_label[label])
    return answer.strip()


def build_choice_prompt(question: str, choices: list[str]) -> str:
    lines = [f"Question: {question.strip()}", "Choices:"]
    labels = ["A", "B", "C", "D"]
    for label, choice in zip(labels, choices):
        lines.append(f"{label}. {strip_choice_prefix(choice)}")
    lines.append("Answer with only the option letter.")
    lines.append("Answer:")
    return "\n".join(lines)


def build_blank_prompt(question: str, blank_template: str) -> str:
    question = question.strip()
    if "{question}" in blank_template:
        return blank_template.format(question=question)
    return f"{blank_template.strip()} {question}".strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True, help="Input PMC-VQA CSV")
    parser.add_argument("--output", type=Path, required=True, help="Output mixed JSONL")
    parser.add_argument("--image-root", type=Path, required=True, help="Folder containing images")
    parser.add_argument("--figure-col", type=str, default="Figure_path")
    parser.add_argument("--question-col", type=str, default="Question")
    parser.add_argument("--answer-col", type=str, default="Answer")
    parser.add_argument("--choice-a-col", type=str, default="Choice A")
    parser.add_argument("--choice-b-col", type=str, default="Choice B")
    parser.add_argument("--choice-c-col", type=str, default="Choice C")
    parser.add_argument("--choice-d-col", type=str, default="Choice D")
    parser.add_argument("--split-col", type=str, default="split")
    parser.add_argument("--split", type=str, default=None, help="Optional split filter")
    parser.add_argument(
        "--blank-template",
        type=str,
        default="Answer the medical visual question directly: {question}\nAnswer:",
        help="Prompt template for blank/open-ended samples",
    )
    parser.add_argument(
        "--include",
        choices=["both", "choice", "blank"],
        default="both",
        help="Which sample types to write",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max CSV rows")
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.csv}")
    if not args.image_root.exists():
        raise FileNotFoundError(f"Image root not found: {args.image_root}")

    print(f"Indexing images under {args.image_root} ...")
    image_index = build_image_index(args.image_root)
    print(f"Indexed {len(image_index)} image file(s)")

    csv_rows = 0
    choice_rows = 0
    blank_rows = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("r", encoding="utf-8", newline="") as f_in, args.output.open(
        "w", encoding="utf-8"
    ) as f_out:
        reader = csv.DictReader(f_in)
        for row in reader:
            if args.split is not None:
                row_split = clean_cell(row.get(args.split_col)).lower()
                if row_split != args.split.lower():
                    continue

            figure_path = clean_cell(row.get(args.figure_col))
            question = clean_cell(row.get(args.question_col))
            answer = clean_cell(row.get(args.answer_col))
            choice_a = clean_cell(row.get(args.choice_a_col))
            choice_b = clean_cell(row.get(args.choice_b_col))
            choice_c = clean_cell(row.get(args.choice_c_col))
            choice_d = clean_cell(row.get(args.choice_d_col))

            if not figure_path or not question or not answer:
                continue

            csv_rows += 1
            image_path = resolve_image_path(args.image_root, figure_path, image_index)
            image = str(image_path).replace("\\", "/")
            choices = [choice_a, choice_b, choice_c, choice_d]
            choices_by_label = {"A": choice_a, "B": choice_b, "C": choice_c, "D": choice_d}
            answer_label = answer.strip().upper() if answer.strip().upper() in choices_by_label else None
            answer_text = answer_text_from_label(answer, choices_by_label)

            if args.include in {"both", "choice"} and all(choices) and answer_label is not None:
                payload = {
                    "image": image,
                    "question": build_choice_prompt(question, choices),
                    "answer": answer_label,
                    "answer_label": answer_label,
                    "answer_text": answer_text,
                    "choices": choices,
                    "task_type": "choice",
                }
                f_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
                choice_rows += 1

            if args.include in {"both", "blank"}:
                blank_question = build_blank_prompt(question, args.blank_template)
                payload = {
                    "image": image,
                    "question": blank_question,
                    "blank_question": blank_question,
                    "answer": answer_text,
                    "answer_label": answer_label,
                    "choices": choices if any(choices) else None,
                    "task_type": "blank",
                }
                f_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
                blank_rows += 1

            if args.limit is not None and csv_rows >= args.limit:
                break

    print(f"Read {csv_rows} CSV row(s)")
    print(f"Wrote {choice_rows} choice row(s)")
    print(f"Wrote {blank_rows} blank row(s)")
    print(f"Wrote {choice_rows + blank_rows} total row(s) to {args.output}")


if __name__ == "__main__":
    main()
