"""
Check possible leakage between PMC-VQA train/test files.

The script reports overlap at four levels:
1. image filename overlap
2. exact question-answer overlap
3. exact full multiple-choice item overlap, if choices are available
4. PMC article/case ID overlap, e.g. PMC8253867

It supports CSV and JSONL files. For CSV, the default columns match the user's
PMC-VQA files: Figure_path, Question, Answer.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable


PMC_RE = re.compile(r"(PMC\d+)", re.IGNORECASE)


def normalize_text(text: str) -> str:
    return " ".join(str(text).lower().strip().split())


def extract_pmc_id(value: str) -> str | None:
    match = PMC_RE.search(value or "")
    if match is None:
        return None
    return match.group(1).upper()


def image_name(value: str) -> str:
    return Path(str(value).strip()).name


def image_hash(value: str, chunk_size: int = 1024 * 1024) -> str | None:
    path = Path(str(value).strip())
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compact_choice(value: str) -> str:
    text = normalize_text(value)
    if ":" in text:
        prefix, rest = text.split(":", 1)
        if prefix.strip().upper() in {"A", "B", "C", "D"}:
            return rest.strip()
    if "." in text:
        prefix, rest = text.split(".", 1)
        if prefix.strip().upper() in {"A", "B", "C", "D"}:
            return rest.strip()
    return text


def read_csv_rows(
    path: Path,
    figure_col: str,
    question_col: str,
    answer_col: str,
    choice_a_col: str,
    choice_b_col: str,
    choice_c_col: str,
    choice_d_col: str,
    split_col: str,
    split: str | None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if split is not None:
                row_split = str(row.get(split_col, "")).strip().lower()
                if row_split != split.lower():
                    continue
            rows.append(
                {
                    "image": str(row.get(figure_col, "")).strip(),
                    "question": str(row.get(question_col, "")).strip(),
                    "answer": str(row.get(answer_col, "")).strip(),
                    "choice_a": str(row.get(choice_a_col, "")).strip(),
                    "choice_b": str(row.get(choice_b_col, "")).strip(),
                    "choice_c": str(row.get(choice_c_col, "")).strip(),
                    "choice_d": str(row.get(choice_d_col, "")).strip(),
                }
            )
    return rows


def jsonl_choices(obj: dict) -> list[str]:
    raw_choices = obj.get("choices") or obj.get("options")
    if isinstance(raw_choices, list):
        return [str(x).strip() for x in raw_choices]

    return [
        str(obj.get("choice_a") or obj.get("Choice A") or obj.get("A") or "").strip(),
        str(obj.get("choice_b") or obj.get("Choice B") or obj.get("B") or "").strip(),
        str(obj.get("choice_c") or obj.get("Choice C") or obj.get("C") or "").strip(),
        str(obj.get("choice_d") or obj.get("Choice D") or obj.get("D") or "").strip(),
    ]


def read_jsonl_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            choices = jsonl_choices(obj)
            rows.append(
                {
                    "image": str(obj.get("image", "")).strip(),
                    "question": str(
                        obj.get("question")
                        or obj.get("blank_question")
                        or obj.get("query")
                        or obj.get("prompt")
                        or ""
                    ).strip(),
                    "answer": str(
                        obj.get("answer")
                        or obj.get("answer_label")
                        or obj.get("text")
                        or obj.get("caption")
                        or ""
                    ).strip(),
                    "choice_a": choices[0] if len(choices) > 0 else "",
                    "choice_b": choices[1] if len(choices) > 1 else "",
                    "choice_c": choices[2] if len(choices) > 2 else "",
                    "choice_d": choices[3] if len(choices) > 3 else "",
                }
            )
    return rows


def read_rows(
    path: Path,
    figure_col: str,
    question_col: str,
    answer_col: str,
    choice_a_col: str,
    choice_b_col: str,
    choice_c_col: str,
    choice_d_col: str,
    split_col: str,
    split: str | None,
) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl_rows(path)
    if suffix == ".csv":
        return read_csv_rows(
            path,
            figure_col,
            question_col,
            answer_col,
            choice_a_col,
            choice_b_col,
            choice_c_col,
            choice_d_col,
            split_col,
            split,
        )
    raise ValueError(f"Unsupported file extension for {path}. Use .csv or .jsonl")


def preview(items: Iterable[str], limit: int) -> list[str]:
    return sorted(items)[:limit]


def full_choice_key(row: dict[str, str]) -> tuple[str, str, str, str, str, str] | None:
    choices = [
        row.get("choice_a", ""),
        row.get("choice_b", ""),
        row.get("choice_c", ""),
        row.get("choice_d", ""),
    ]
    if not row.get("question") or not row.get("answer") or not all(choices):
        return None
    return (
        normalize_text(row["question"]),
        compact_choice(choices[0]),
        compact_choice(choices[1]),
        compact_choice(choices[2]),
        compact_choice(choices[3]),
        normalize_text(row["answer"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True, help="Train CSV/JSONL")
    parser.add_argument("--test", type=Path, required=True, help="Test CSV/JSONL")
    parser.add_argument("--train-split", type=str, default=None, help="Optional split filter for train CSV")
    parser.add_argument("--test-split", type=str, default=None, help="Optional split filter for test CSV")
    parser.add_argument("--figure-col", type=str, default="Figure_path")
    parser.add_argument("--question-col", type=str, default="Question")
    parser.add_argument("--answer-col", type=str, default="Answer")
    parser.add_argument("--choice-a-col", type=str, default="Choice A")
    parser.add_argument("--choice-b-col", type=str, default="Choice B")
    parser.add_argument("--choice-c-col", type=str, default="Choice C")
    parser.add_argument("--choice-d-col", type=str, default="Choice D")
    parser.add_argument("--split-col", type=str, default="split")
    parser.add_argument("--hash-images", action="store_true", help="Also compare SHA256 image content hashes.")
    parser.add_argument("--preview", type=int, default=10, help="Number of examples to print")
    args = parser.parse_args()

    train_rows = read_rows(
        args.train,
        args.figure_col,
        args.question_col,
        args.answer_col,
        args.choice_a_col,
        args.choice_b_col,
        args.choice_c_col,
        args.choice_d_col,
        args.split_col,
        args.train_split,
    )
    test_rows = read_rows(
        args.test,
        args.figure_col,
        args.question_col,
        args.answer_col,
        args.choice_a_col,
        args.choice_b_col,
        args.choice_c_col,
        args.choice_d_col,
        args.split_col,
        args.test_split,
    )

    train_images = {image_name(r["image"]) for r in train_rows if r["image"]}
    test_images = {image_name(r["image"]) for r in test_rows if r["image"]}
    train_hashes = set()
    test_hashes = set()
    missing_train_hashes = 0
    missing_test_hashes = 0
    if args.hash_images:
        print("Hashing train images ...")
        for row in train_rows:
            h = image_hash(row.get("image", ""))
            if h:
                train_hashes.add(h)
            else:
                missing_train_hashes += 1
        print("Hashing test images ...")
        for row in test_rows:
            h = image_hash(row.get("image", ""))
            if h:
                test_hashes.add(h)
            else:
                missing_test_hashes += 1

    train_qa = {
        (normalize_text(r["question"]), normalize_text(r["answer"]))
        for r in train_rows
        if r["question"] and r["answer"]
    }
    test_qa = {
        (normalize_text(r["question"]), normalize_text(r["answer"]))
        for r in test_rows
        if r["question"] and r["answer"]
    }
    train_full_choice = {key for r in train_rows if (key := full_choice_key(r)) is not None}
    test_full_choice = {key for r in test_rows if (key := full_choice_key(r)) is not None}

    train_pmc = {extract_pmc_id(r["image"]) for r in train_rows if extract_pmc_id(r["image"])}
    test_pmc = {extract_pmc_id(r["image"]) for r in test_rows if extract_pmc_id(r["image"])}

    image_overlap = train_images & test_images
    hash_overlap = train_hashes & test_hashes if args.hash_images else set()
    qa_overlap = train_qa & test_qa
    full_choice_overlap = train_full_choice & test_full_choice
    pmc_overlap = train_pmc & test_pmc

    print("=== PMC-VQA leakage check ===")
    print(f"Train rows: {len(train_rows):,}")
    print(f"Test rows : {len(test_rows):,}")
    print()
    print(f"Image filename overlap: {len(image_overlap):,}")
    for item in preview(image_overlap, args.preview):
        print(f"  image: {item}")
    print()
    if args.hash_images:
        print(f"Image SHA256 overlap: {len(hash_overlap):,}")
        print(f"Missing train image hashes: {missing_train_hashes:,}")
        print(f"Missing test image hashes : {missing_test_hashes:,}")
        for item in preview(hash_overlap, args.preview):
            print(f"  sha256: {item}")
        print()
    print(f"Exact question-answer overlap: {len(qa_overlap):,}")
    for question, answer in sorted(qa_overlap)[: args.preview]:
        print(f"  qa: Q={question[:100]} | A={answer[:80]}")
    print()
    print(f"Full choice-item overlap: {len(full_choice_overlap):,}")
    for item in sorted(full_choice_overlap)[: args.preview]:
        question, choice_a, choice_b, choice_c, choice_d, answer = item
        print(
            "  choice-item: "
            f"Q={question[:80]} | A={choice_a[:40]} | B={choice_b[:40]} | "
            f"C={choice_c[:40]} | D={choice_d[:40]} | Ans={answer[:20]}"
        )
    print()
    print(f"PMC article/case ID overlap: {len(pmc_overlap):,}")
    for item in preview(pmc_overlap, args.preview):
        print(f"  pmc: {item}")
    print()

    if image_overlap or hash_overlap or full_choice_overlap:
        print("Risk level: HIGH - exact image or full choice-item overlap exists.")
    elif pmc_overlap:
        print("Risk level: MEDIUM - no exact image/QA overlap, but same PMC articles appear in both splits.")
    elif qa_overlap:
        print("Risk level: LOW-MEDIUM - generic question-answer overlap exists, but no image/full-choice/PMC overlap.")
    else:
        print("Risk level: LOW - no exact image/QA/PMC-ID overlap found.")


if __name__ == "__main__":
    main()
