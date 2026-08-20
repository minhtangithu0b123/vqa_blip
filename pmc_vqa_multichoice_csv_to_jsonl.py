"""
Convert PMC-VQA multiple-choice CSV into JSONL for the two-stage baseline.

Expected CSV columns by default:
- Figure_pat
- Question
- Choice A
- Choice B
- Choice C
- Choice D
- Answer
- split

The script writes JSONL rows in this shape:

  "image": ".../Figure_pat.jpg",
  "question": "Question: ... Choices: A. ... B. ... C. ... D. ... Answer:",
  "answer": "A"
}

If your actual column names differ, override them with flags.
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
        if raw.exists():
            return raw
        return raw

    if raw.is_absolute() and raw.exists():
        return raw

    # Try the raw value under the root first.
    direct = image_root / raw
    if direct.exists():
        return direct

    figures_direct = image_root / "figures" / raw.name
    if figures_direct.exists():
        return figures_direct

    if image_index is not None and raw.name in image_index:
        return image_index[raw.name]

    # If there is no suffix, try common image extensions.
    if raw.suffix == "":
        stem = raw.name
        candidates = [image_root / f"{stem}{ext}" for ext in IMAGE_EXTS]
        found = pick_existing_path(candidates)
        if found is not None:
            return found

        # Try glob match by stem if files are nested or extension unknown.
        matches = list(image_root.rglob(f"{stem}.*"))
        if matches:
            return matches[0]

    # If the CSV stores a filename with extension, try rglob by name.
    matches = list(image_root.rglob(raw.name))
    if matches:
        return matches[0]

    return direct


def build_prompt(question: str, choices: list[str]) -> str:
    lines = [f"Question: {question.strip()}", "Choices:"]
    labels = ["A", "B", "C", "D"]
    for label, choice in zip(labels, choices):
        lines.append(f"{label}. {strip_choice_prefix(choice)}")
    lines.append("Answer:")
    return "\n".join(lines)


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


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


def infer_answer_label(answer: str, choices: list[str]) -> str | None:
    """
    Try to map a free-text answer to A/B/C/D.

    Matching priority:
    1. Exact normalized match
    2. Substring match: answer contains choice text or choice text contains answer
    """
    label_answer = answer.strip().upper()
    if label_answer in {"A", "B", "C", "D"}:
        return label_answer

    ans = normalize_text(answer)
    labels = ["A", "B", "C", "D"]

    for label, choice in zip(labels, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if not choice_text:
            continue
        if ans == choice_text:
            return label

    for label, choice in zip(labels, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if not choice_text:
            continue
        if choice_text in ans or ans in choice_text:
            return label

    return None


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
        help="Optional split filter, e.g. train/test",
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
            if args.split is not None and row.get(args.split_col, "").strip().lower() != args.split.lower():
                continue

            figure_pat = row.get(args.figure_col, "").strip()
            question = row.get(args.question_col, "").strip()
            choice_a = row.get(args.choice_a_col, "").strip()
            choice_b = row.get(args.choice_b_col, "").strip()
            choice_c = row.get(args.choice_c_col, "").strip()
            choice_d = row.get(args.choice_d_col, "").strip()
            answer = row.get(args.answer_col, "").strip()

            if not figure_pat or not question or not answer:
                continue
            if not all([choice_a, choice_b, choice_c, choice_d]):
                continue

            image_path = resolve_image_path(args.image_root, figure_pat, image_index)
            choices = [choice_a, choice_b, choice_c, choice_d]
            prompt = build_prompt(question, choices)
            answer_label = infer_answer_label(answer, choices)

            payload = {
                "image": str(image_path).replace("\\", "/"),
                "question": prompt,
                "answer": answer,
                "choices": choices,
            }
            if answer_label is not None:
                payload["answer_label"] = answer_label
            f_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
            rows_out += 1

            if args.limit is not None and rows_out >= args.limit:
                break

    print(f"Wrote {rows_out} rows to {args.output}")


if __name__ == "__main__":
    main()
