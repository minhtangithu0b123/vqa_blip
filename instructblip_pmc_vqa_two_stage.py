"""
Two-stage InstructBLIP baseline for PMC-VQA.

Stage 1:
  - fine-tune InstructBLIP on image/question -> answer
  - no LoRA

Stage 2:
  - load stage-1 checkpoint
  - inject lightweight LoRA modules
  - train only LoRA params

This file is designed to be easy to modify for NCKH experiments.
It uses only torch + transformers, so you do not need peft installed.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import random
import re
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence
from transformers import get_cosine_schedule_with_warmup
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoProcessor, InstructBlipForConditionalGeneration


@dataclass
class Sample:
    image: str
    question: str
    answer: str
    answer_label: str | None = None
    blank_question: str | None = None
    choices: list[str] | None = None


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def normalize_text_relaxed(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"^(answer|prediction)\s*:\s*", "", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, target: str) -> bool:
    return normalize_text(prediction) == normalize_text(target)


def relaxed_exact_match(prediction: str, target: str) -> bool:
    return normalize_text_relaxed(prediction) == normalize_text_relaxed(target)


def token_f1(prediction: str, target: str) -> float:
    pred_tokens = normalize_text_relaxed(prediction).split()
    target_tokens = normalize_text_relaxed(target).split()
    if not pred_tokens and not target_tokens:
        return 1.0
    if not pred_tokens or not target_tokens:
        return 0.0

    target_counts: dict[str, int] = {}
    for token in target_tokens:
        target_counts[token] = target_counts.get(token, 0) + 1

    overlap = 0
    for token in pred_tokens:
        count = target_counts.get(token, 0)
        if count > 0:
            overlap += 1
            target_counts[token] = count - 1

    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(target_tokens)
    return 2 * precision * recall / (precision + recall)


def clean_generated_answer(prediction: str) -> str:
    text = prediction.strip()
    text = re.sub(r"^(answer|prediction)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    for separator in ["\n", "\r", ";"]:
        if separator in text:
            text = text.split(separator, 1)[0].strip()
    return text.strip(" \t\"'")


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


def infer_answer_label(answer: str, choices: list[str] | None) -> str | None:
    label = answer.strip().upper()
    if label in {"A", "B", "C", "D"}:
        return label
    if not choices:
        return None

    ans = normalize_text(answer)
    labels = ["A", "B", "C", "D"]
    for current_label, choice in zip(labels, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if choice_text and ans == choice_text:
            return current_label
    for current_label, choice in zip(labels, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if choice_text and (choice_text in ans or ans in choice_text):
            return current_label
    return None


def parse_predicted_choice_label(prediction: str, choices: list[str] | None = None) -> str | None:
    text = prediction.strip().upper()
    for label in ["A", "B", "C", "D"]:
        if text == label:
            return label
        if text.startswith(f"{label}:") or text.startswith(f"{label}."):
            return label
        if text.startswith(f"OPTION {label}") or text.startswith(f"ANSWER {label}"):
            return label

    label_match = re.search(r"\b([ABCD])\b", text)
    if label_match is not None:
        return label_match.group(1)

    if choices:
        pred_norm = normalize_text(prediction)
        labels = ["A", "B", "C", "D"]
        for label, choice in zip(labels, choices):
            choice_text = normalize_text(strip_choice_prefix(choice))
            if choice_text and pred_norm == choice_text:
                return label
        for label, choice in zip(labels, choices):
            choice_text = normalize_text(strip_choice_prefix(choice))
            if choice_text and choice_text in pred_norm:
                return label
    return None


def get_choice_text_by_label(choices: list[str] | None, label: str | None) -> str | None:
    if not choices or not label:
        return None
    labels = ["A", "B", "C", "D"]
    label = label.strip().upper()
    for current_label, choice in zip(labels, choices):
        if current_label == label:
            return strip_choice_prefix(choice)
    return None


def resolve_blank_prediction(prediction: str, sample: Sample) -> tuple[str, str | None, str | None]:
    pred_label = parse_predicted_choice_label(prediction, sample.choices)
    predicted_text = get_choice_text_by_label(sample.choices, pred_label)
    if predicted_text:
        return predicted_text, pred_label, predicted_text
    return prediction, pred_label, predicted_text


def read_jsonl(path: Path) -> List[Sample]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    rows: List[Sample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            image = obj["image"]
            question = obj.get("question") or obj.get("query") or obj.get("prompt")
            answer = obj.get("answer") or obj.get("text") or obj.get("caption")
            blank_question = (
                    obj.get("blank_question")
                    or obj.get("question_blank")
                    or obj.get("blank")
            )
            choices = None
            raw_choices = obj.get("choices") or obj.get("options")
            if isinstance(raw_choices, list):
                choices = [str(x) for x in raw_choices if str(x).strip()]
            else:
                choice_keys = [
                    "choice_a",
                    "choice_b",
                    "choice_c",
                    "choice_d",
                    "Choice A",
                    "Choice B",
                    "Choice C",
                    "Choice D",
                    "A",
                    "B",
                    "C",
                    "D",
                ]
                extracted = []
                for key in choice_keys:
                    value = obj.get(key)
                    if value is not None and str(value).strip():
                        extracted.append(str(value))
                if extracted:
                    choices = extracted
            if question is None or answer is None:
                raise ValueError(
                    "Each row must contain image/question/answer "
                    "(or compatible aliases like text/caption for answer)."
                )
            rows.append(
                Sample(
                    image=str(image),
                    question=str(question),
                    answer=str(answer),
                    answer_label=str(obj.get("answer_label")) if obj.get("answer_label") is not None else None,
                    blank_question=str(blank_question) if blank_question is not None else None,
                    choices=choices,
                )
            )
    if not rows:
        raise ValueError(f"No samples found in {path}")
    return rows


def batch_iter(samples: Sequence[Sample], batch_size: int, seed: int, shuffle: bool = True):
    items = list(samples)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)
    for i in range(0, len(items), batch_size):
        yield items[i: i + batch_size]


def get_module(root: nn.Module, path: str) -> nn.Module:
    module: nn.Module = root
    if not path:
        return module
    for part in path.split("."):
        if part.isdigit():
            module = module[int(part)]  # type: ignore[index]
        else:
            module = getattr(module, part)
    return module


def set_module(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent_path = ".".join(parts[:-1])
    leaf = parts[-1]
    parent = get_module(root, parent_path) if parent_path else root
    if leaf.isdigit():
        parent[int(leaf)] = new_module  # type: ignore[index]
    else:
        setattr(parent, leaf, new_module)


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base_layer
        self.rank = rank
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.dropout = nn.Dropout(dropout)

        # Lấy device từ base_layer để đảm bảo LoRA layer nằm cùng chỗ
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False)

        # Đưa các tham số này về đúng device
        self.lora_A.to(device=device, dtype=dtype)
        self.lora_B.to(device=device, dtype=dtype)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        for p in self.base.parameters():
            p.requires_grad = False

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        out = self.base(x)
        if self.rank <= 0:
            return out
        lora_dtype = self.lora_A.weight.dtype
        lora_input = self.dropout(x).to(dtype=lora_dtype)
        lora_out = self.lora_B(self.lora_A(lora_input)) * self.scaling
        return out + lora_out.to(dtype=out.dtype)


def collect_linear_paths(model: nn.Module, prefixes: Sequence[str]) -> List[str]:
    paths: List[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            paths.append(name)
    return paths


def inject_lora(
        model: nn.Module,
        target_prefixes: Sequence[str],
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
) -> List[str]:
    paths = collect_linear_paths(model, target_prefixes)
    for path in paths:
        module = get_module(model, path)
        if isinstance(module, LoRALinear):
            continue
        if not isinstance(module, nn.Linear):
            continue
        set_module(model, path, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
    return paths


def freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def unfreeze_prefixes(model: nn.Module, prefixes: Sequence[str]) -> None:
    for name, param in model.named_parameters():
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            param.requires_grad = True


def trainable_parameter_count(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def promote_trainable_parameters_to_float32(model: nn.Module) -> int:
    promoted = 0
    for param in model.parameters():
        if param.requires_grad and param.is_floating_point() and param.dtype != torch.float32:
            param.data = param.data.float()
            if param.grad is not None:
                param.grad.data = param.grad.data.float()
            promoted += param.numel()
    return promoted


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_amp_context_and_scaler(device: torch.device, dtype: torch.dtype):
    use_amp = device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}
    return use_amp


def save_training_checkpoint(
        path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        best_acc: float,
        only_lora: bool = False,
        extra: dict | None = None,
) -> None:
    state = model.state_dict()
    if only_lora:
        state = {k: v for k, v in state.items() if "lora_A" in k or "lora_B" in k}
    payload = {
        "model_state_dict": state,
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_acc": best_acc,
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_training_checkpoint(
        path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        strict: bool = True,
) -> tuple[int, float]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"], strict=strict)
        if optimizer is not None and "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        return int(payload.get("epoch", 0)), float(payload.get("best_val_acc", -1.0))

    model.load_state_dict(payload, strict=strict)
    return 0, -1.0


def looks_like_model_checkpoint(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    required_any = [
        "config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    has_required_file = any((path / name).exists() for name in required_any)
    has_weights = any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").exists()
    return has_required_file or has_weights


def prepare_local_checkpoint(local_path: Path) -> None:
    if not local_path.exists() or not local_path.is_dir():
        return

    if not (local_path / "preprocessor_config.json").exists():
        processor_config = local_path / "processor_config.json"
        if processor_config.exists():
            shutil.copyfile(processor_config, local_path / "preprocessor_config.json")
            print("[model] created preprocessor_config.json from processor_config.json")

    shards = sorted(local_path.glob("*.safetensors"))
    if not shards:
        print(f"[model] warning: no .safetensors file found in {local_path}")
        return

    index_path = local_path / "model.safetensors.index.json"
    single_standard_weight = len(shards) == 1 and shards[0].name == "model.safetensors"
    if index_path.exists() or single_standard_weight:
        return

    try:
        from safetensors import safe_open
    except ImportError:
        print("[model] warning: install safetensors to auto-create model.safetensors.index.json")
        return

    weight_map = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                weight_map[key] = shard.name

    if not weight_map:
        print(f"[model] warning: no tensors found in safetensors files under {local_path}")
        return

    total_size = sum(shard.stat().st_size for shard in shards)
    with index_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            f,
            indent=2,
        )
    print(f"[model] created {index_path.name} for {len(shards)} safetensors file(s)")


def load_model(model_id: str, device: torch.device, dtype: torch.dtype):
    local_path = Path(model_id).expanduser()
    if local_path.exists() and local_path.is_dir():
        prepare_local_checkpoint(local_path)
        expected = [
            "config.json",
            "preprocessor_config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
        missing = [name for name in expected if not (local_path / name).exists()]
        if missing:
            print(f"[model] local checkpoint: {local_path}")
            print(f"[model] missing config/tokenizer files: {', '.join(missing)}")
        shards = sorted(local_path.glob("*.safetensors"))
        if not shards:
            print(f"[model] warning: no .safetensors file found in {local_path}")
    try:
        processor = AutoProcessor.from_pretrained(str(local_path) if local_path.exists() else model_id)
        model = InstructBlipForConditionalGeneration.from_pretrained(
            str(local_path) if local_path.exists() else model_id,
            torch_dtype=dtype,
        )
    except OSError as exc:
        raise SystemExit(
            f"Khong load duoc model '{model_id}'. "
            "Neu repo HF khong ton tai, hay dung checkpoint hop le nhu "
            "'Salesforce/instructblip-flan-t5-xl' hoac truyen duong dan den checkpoint local."
        ) from exc
    model.to(device)
    return processor, model


def resolve_model_id(model_arg: str | None) -> str:
    if model_arg:
        return model_arg

    env_model = os.environ.get("INSTRUCTBLIP_MODEL_ID", "").strip()
    if env_model:
        return env_model

    here = Path(__file__).parent
    candidates = sorted(
        [p for p in here.glob("instructblip-flan-t5-xl*") if looks_like_model_checkpoint(p)],
        key=lambda p: len(p.name),
    )
    if candidates:
        return str(candidates[0])

    local_default = here / "instructblip-flan-t5-xl"
    if looks_like_model_checkpoint(local_default):
        return str(local_default)

    return "Salesforce/instructblip-flan-t5-xl"


def make_batch(
        processor,
        tokenizer,
        batch: Sequence[Sample],
        device: torch.device,
        max_answer_len: int,
):
    from PIL import Image

    images = [Image.open(s.image).convert("RGB") for s in batch]
    questions = [s.blank_question or s.question for s in batch]
    answers = [s.answer for s in batch]

    inputs = processor(images=images, text=questions, padding=True, return_tensors="pt")
    answer_tokens = tokenizer(
        answers,
        padding=True,
        truncation=True,
        max_length=max_answer_len,
        return_tensors="pt",
    )
    labels = answer_tokens["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100

    inputs = {k: v.to(device) for k, v in inputs.items()}
    labels = labels.to(device)
    return inputs, labels


@torch.no_grad()
def build_eval_prompt(sample: Sample, eval_format: str) -> str:
    if eval_format == "blank":
        return sample.blank_question or sample.question

    if eval_format == "choice":
        if sample.choices:
            lines = [f"Question: {sample.question.strip()}", "Choices:"]
            labels = ["A", "B", "C", "D"]
            for label, choice in zip(labels, sample.choices):
                lines.append(f"{label}. {strip_choice_prefix(choice)}")
            lines.append("Answer:")
            return "\n".join(lines)
        return sample.question

    return sample.question


@torch.no_grad()
def evaluate(
        model,
        processor,
        tokenizer,
        data: Sequence[Sample],
        device: torch.device,
        max_new_tokens: int,
        eval_format: str = "open",
):
    model.eval()
    rows = []

    from rouge_score import rouge_scorer
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from tqdm import tqdm

    rouge_scorer_inst = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smoothie = SmoothingFunction().method4

    for sample in tqdm(data, desc="Đang chạy Eval/Test"):
        from PIL import Image
        image = Image.open(sample.image).convert("RGB")
        prompt = build_eval_prompt(sample, eval_format)
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        if eval_format == "choice":
            target_label = sample.answer_label or infer_answer_label(sample.answer, sample.choices)
            pred_label = parse_predicted_choice_label(prediction, sample.choices)
            predicted_text = get_choice_text_by_label(sample.choices, pred_label)
            is_correct = (
                    target_label is not None
                    and pred_label is not None
                    and normalize_text(pred_label) == normalize_text(target_label)
            )
            row = {
                "target": sample.answer,
                "target_label": target_label,
                "raw_prediction": prediction,
                "predicted_label": pred_label,
                "predicted_text": predicted_text,
                "prediction": f"{pred_label} {predicted_text}" if pred_label and predicted_text else prediction,
                "correct": is_correct,
            }
            rows.append(row)
            continue

        scored_prediction = prediction
        pred_label = None
        predicted_text = None
        if eval_format == "blank":
            scored_prediction, pred_label, predicted_text = resolve_blank_prediction(prediction, sample)

        is_correct = exact_match(scored_prediction, sample.answer)
        ref_tokens = [normalize_text(sample.answer).split()]
        pred_tokens = normalize_text(scored_prediction).split()
        bleu1 = sentence_bleu(
            ref_tokens,
            pred_tokens,
            weights=(1.0, 0.0, 0.0, 0.0),
            smoothing_function=smoothie,
        )
        rouge_l = rouge_scorer_inst.score(sample.answer, scored_prediction)['rougeL'].fmeasure

        rows.append({
            "target": sample.answer,
            "raw_prediction": prediction,
            "predicted_label": pred_label,
            "predicted_text": predicted_text,
            "prediction": scored_prediction,
            "correct": is_correct,
            "bleu1": bleu1,
            "rouge_l": rouge_l
        })

    total = max(1, len(rows))
    acc = sum(int(r["correct"]) for r in rows) / total
    metrics = {"accuracy": acc}
    if eval_format != "choice":
        metrics["exact_match"] = acc
        metrics["bleu1"] = sum(r["bleu1"] for r in rows) / total
    if eval_format == "open":
        metrics["rouge_l"] = sum(r["rouge_l"] for r in rows) / total

    return metrics, rows


def run_stage1(args, processor, model, train_data, val_data, device, dtype):
    freeze_all(model)
    stage1_prefixes = [p.strip() for p in args.stage1_train_prefixes.split(",") if p.strip()]
    unfreeze_prefixes(model, stage1_prefixes)
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    promoted = promote_trainable_parameters_to_float32(model)
    if promoted:
        print(f"[stage1] promoted trainable params to float32: {promoted:,}")
    trainable, total = trainable_parameter_count(model)
    print(f"[stage1] trainable params: {trainable:,} / {total:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.stage1_lr,
        weight_decay=args.weight_decay,
    )

    tokenizer = processor.tokenizer
    best_acc = -1.0
    use_amp = build_amp_context_and_scaler(device, dtype)
    start_epoch = 1
    if args.resume_from is not None:
        start_epoch, best_acc = load_training_checkpoint(args.resume_from, model, optimizer, strict=True)
        start_epoch += 1
        print(f"[stage1] resumed from {args.resume_from} at epoch={start_epoch - 1}, best_val_acc={best_acc}")

    if start_epoch > args.stage1_epochs:
        print(f"[stage1] nothing to train because start_epoch={start_epoch} > stage1_epochs={args.stage1_epochs}")
        return
    use_scaler = use_amp and (dtype == torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    for epoch in range(1, args.stage1_epochs + 1):
        if epoch < start_epoch:
            continue
        epoch_start = time.perf_counter()
        model.train()
        losses = []
        num_batches = max(1, (len(train_data) + args.batch_size - 1) // args.batch_size)
        num_updates = max(1, math.ceil(num_batches / max(1, args.grad_accum_steps)))
        print(
            f"[stage1] starting epoch={epoch}/{args.stage1_epochs} "
            f"batches={num_batches} updates={num_updates}",
            flush=True,
        )
        optimizer.zero_grad(set_to_none=True)
        train_iter = batch_iter(train_data, args.batch_size, seed=args.seed + epoch)
        progress_bar = None
        if args.log_every <= 0:
            from tqdm.auto import tqdm

            progress_bar = tqdm(
                train_iter,
                total=num_batches,
                desc=f"[stage1] epoch {epoch}/{args.stage1_epochs}",
                dynamic_ncols=True,
            )
            train_iter = progress_bar
        for step, batch in enumerate(train_iter, start=1):
            inputs, labels = make_batch(processor, tokenizer, batch, device, args.max_answer_length)
            with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                outputs = model(
                    pixel_values=inputs["pixel_values"],
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    qformer_input_ids=inputs["qformer_input_ids"],
                    qformer_attention_mask=inputs.get("qformer_attention_mask"),
                    labels=labels,
                )
                loss = outputs.loss
            if not torch.isfinite(loss):
                print(
                    f"[stage1] warning: non-finite loss at epoch={epoch} step={step}, skipping batch",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                continue
            loss_to_backprop = loss / max(1, args.grad_accum_steps)
            scaler.scale(loss_to_backprop).backward()
            losses.append(float(loss.item()))

            should_step = (step % max(1, args.grad_accum_steps) == 0) or (step == num_batches)
            if should_step:
                if args.grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=args.grad_clip_norm,
                    )
                    if not torch.isfinite(grad_norm):
                        print(
                            f"[stage1] warning: non-finite grad norm at epoch={epoch} step={step}, skipping optimizer step",
                            flush=True,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if progress_bar is not None:
                update_idx = min(num_updates, math.ceil(step / max(1, args.grad_accum_steps)))
                progress_bar.set_postfix(loss=f"{loss.item():.4f}", update=f"{update_idx}/{num_updates}")
            elif step == 1 or step % args.log_every == 0 or step == num_batches:
                elapsed = time.perf_counter() - epoch_start
                eta = (elapsed / step) * (num_batches - step) if step > 0 else 0.0
                update_idx = min(num_updates, math.ceil(step / max(1, args.grad_accum_steps)))
                print(
                    f"[stage1] epoch={epoch}/{args.stage1_epochs} "
                    f"step={step}/{num_batches} update={update_idx}/{num_updates} "
                    f"loss={loss.item():.4f} elapsed={format_seconds(elapsed)} eta={format_seconds(eta)}",
                    flush=True,
                )

        val_acc = None
        if val_data:
            val_metrics, _ = evaluate(model, processor, tokenizer, val_data, device, args.max_new_tokens)
            val_acc = val_metrics["exact_match"]
            best_acc = max(best_acc, val_acc)
        avg_loss = sum(losses) / max(1, len(losses))
        epoch_time = time.perf_counter() - epoch_start
        print(
            f"[stage1] epoch={epoch}/{args.stage1_epochs} "
            f"loss={avg_loss:.4f} val_acc={val_acc} time={format_seconds(epoch_time)}",
            flush=True,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_training_checkpoint(
            args.output_dir / f"stage1_epoch{epoch:03d}.pt",
            model,
            optimizer,
            epoch,
            best_acc,
            only_lora=False,
            extra={"stage": "stage1"},
        )
        save_training_checkpoint(
            args.output_dir / "stage1_latest.pt",
            model,
            optimizer,
            epoch,
            best_acc,
            only_lora=False,
            extra={"stage": "stage1"},
        )

    save_state_dict(model, args.output_dir / "stage1_base.pt", only_lora=False)
    processor.save_pretrained(args.output_dir / "processor")
    with (args.output_dir / "stage1_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": args.model_id,
                "stage1_train_prefixes": stage1_prefixes,
                "best_val_acc": best_acc,
                "grad_accum_steps": args.grad_accum_steps,
                "gradient_checkpointing": args.gradient_checkpointing,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[stage1] saved to {args.output_dir}")


def load_stage1_checkpoint(model: nn.Module, checkpoint_path: str):
    print(f"[*] Đang nạp trọng số Stage 1 từ: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

    target_state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        new_k = k
        if new_k.startswith("module."):
            new_k = new_k[7:]
        if new_k.startswith("model.") and new_k not in target_state_dict:
            new_k = new_k[6:]
        if new_k not in target_state_dict and ("model." + new_k) in target_state_dict:
            new_k = "model." + new_k
        new_state_dict[new_k] = v

    msg = model.load_state_dict(new_state_dict, strict=False)
    print(f"[*] Nạp Stage 1 xong. Bỏ qua các key mới: {msg.missing_keys[:3]}...")
    return model


def run_stage2(args, processor, model, train_data, val_data, device, dtype):
    if args.stage1_checkpoint is None:
        raise SystemExit("--stage1-checkpoint is required for stage 2")

    load_stage1_checkpoint(model, str(args.stage1_checkpoint))

    lora_prefixes = [p.strip() for p in args.lora_target_prefixes.split(",") if p.strip()]
    injected_paths = inject_lora(
        model,
        target_prefixes=lora_prefixes,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    model.to(device)

    freeze_all(model)
    for name, param in model.named_parameters():
        if "lora_A.weight" in name or "lora_B.weight" in name:
            param.requires_grad = True
    trainable_params = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"[stage2] trainable LoRA tensors: {len(trainable_params)}")
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    promoted = promote_trainable_parameters_to_float32(model)
    if promoted:
        print(f"[stage2] promoted trainable params to float32: {promoted:,}")
    trainable, total = trainable_parameter_count(model)
    print(f"[stage2] injected {len(injected_paths)} linear layers with LoRA")
    print(f"[stage2] trainable params: {trainable:,} / {total:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lora_lr,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(
        max(1, math.ceil(len(train_data) / args.batch_size)) / max(1, args.grad_accum_steps)
    )
    num_training_steps = max(1, steps_per_epoch * args.lora_epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=num_training_steps)

    tokenizer = processor.tokenizer
    best_acc = -1.0
    use_amp = build_amp_context_and_scaler(device, dtype)
    start_epoch = 1
    if args.resume_from is not None:
        start_epoch, best_acc = load_training_checkpoint(args.resume_from, model, optimizer, strict=True)
        start_epoch += 1
        print(f"[stage2] resumed from {args.resume_from} at epoch={start_epoch - 1}, best_val_acc={best_acc}")

    if start_epoch > args.lora_epochs:
        print(f"[stage2] nothing to train because start_epoch={start_epoch} > lora_epochs={args.lora_epochs}")
        return
    use_scaler = use_amp and (dtype == torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    for epoch in range(1, args.lora_epochs + 1):
        if epoch < start_epoch:
            continue
        epoch_start = time.perf_counter()
        model.train()
        losses = []
        num_batches = max(1, (len(train_data) + args.batch_size - 1) // args.batch_size)
        num_updates = max(1, math.ceil(num_batches / max(1, args.grad_accum_steps)))
        print(
            f"[stage2] starting epoch={epoch}/{args.lora_epochs} "
            f"batches={num_batches} updates={num_updates}",
            flush=True,
        )
        optimizer.zero_grad(set_to_none=True)
        train_iter = batch_iter(train_data, args.batch_size, seed=args.seed + 1000 + epoch)
        progress_bar = None
        if args.log_every <= 0:
            from tqdm.auto import tqdm

            progress_bar = tqdm(
                train_iter,
                total=num_batches,
                desc=f"[stage2] epoch {epoch}/{args.lora_epochs}",
                dynamic_ncols=True,
            )
            train_iter = progress_bar
        for step, batch in enumerate(train_iter, start=1):
            inputs, labels = make_batch(processor, tokenizer, batch, device, args.max_answer_length)
            with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                outputs = model(
                    pixel_values=inputs["pixel_values"],
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    qformer_input_ids=inputs["qformer_input_ids"],
                    qformer_attention_mask=inputs.get("qformer_attention_mask"),
                    labels=labels,
                )
                loss = outputs.loss
            if not torch.isfinite(loss):
                print(
                    f"[stage2] warning: non-finite loss at epoch={epoch} step={step}, skipping batch",
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                continue
            loss_to_backprop = loss / max(1, args.grad_accum_steps)
            if use_scaler:
                scaler.scale(loss_to_backprop).backward()
            else:
                loss_to_backprop.backward()
            losses.append(float(loss.item()))
            should_step = (step % max(1, args.grad_accum_steps) == 0) or (step == num_batches)
            if should_step:
                if args.grad_clip_norm > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=args.grad_clip_norm,
                    )
                    if not torch.isfinite(grad_norm):
                        print(f"[stage2] warning: non-finite grad norm at epoch={epoch} step={step}, skipping",
                              flush=True)
                        optimizer.zero_grad(set_to_none=True)
                        continue
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if progress_bar is not None:
                update_idx = min(num_updates, math.ceil(step / max(1, args.grad_accum_steps)))
                progress_bar.set_postfix(loss=f"{loss.item():.4f}", update=f"{update_idx}/{num_updates}")
            elif step == 1 or step % args.log_every == 0 or step == num_batches:
                elapsed = time.perf_counter() - epoch_start
                eta = (elapsed / step) * (num_batches - step) if step > 0 else 0.0
                update_idx = min(num_updates, math.ceil(step / max(1, args.grad_accum_steps)))
                print(
                    f"[stage2] epoch={epoch}/{args.lora_epochs} "
                    f"step={step}/{num_batches} update={update_idx}/{num_updates} "
                    f"loss={loss.item():.4f} elapsed={format_seconds(elapsed)} eta={format_seconds(eta)}",
                    flush=True,
                )

        val_acc = None
        if val_data:
            val_metrics, _ = evaluate(model, processor, tokenizer, val_data, device, args.max_new_tokens)
            val_acc = val_metrics["exact_match"]
            best_acc = max(best_acc, val_acc)
        avg_loss = sum(losses) / max(1, len(losses))
        epoch_time = time.perf_counter() - epoch_start
        print(
            f"[stage2] epoch={epoch}/{args.lora_epochs} "
            f"loss={avg_loss:.4f} val_acc={val_acc} time={format_seconds(epoch_time)}",
            flush=True,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_training_checkpoint(
            args.output_dir / f"stage2_epoch{epoch:03d}.pt",
            model,
            optimizer,
            epoch,
            best_acc,
            only_lora=False,
            extra={"stage": "stage2"},
        )
        save_training_checkpoint(
            args.output_dir / "stage2_latest.pt",
            model,
            optimizer,
            epoch,
            best_acc,
            only_lora=False,
            extra={"stage": "stage2"},
        )

    save_state_dict(model, args.output_dir / "stage2_lora_adapter.pt", only_lora=True)
    with (args.output_dir / "stage2_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": args.model_id,
                "stage1_checkpoint": str(args.stage1_checkpoint),
                "lora_target_prefixes": lora_prefixes,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "best_val_acc": best_acc,
                "grad_accum_steps": args.grad_accum_steps,
                "gradient_checkpointing": args.gradient_checkpointing,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[stage2] saved adapter to {args.output_dir}")


def run_eval(args, processor, model, test_data, device):
    # Nạp não bộ từ Checkpoint (Nếu có)
    if args.stage1_checkpoint:
        print(f"[eval] Đang nạp não bộ từ: {args.stage1_checkpoint}")
        checkpoint = torch.load(args.stage1_checkpoint, map_location="cpu")

        # --- FIX TẬN GỐC Ở ĐÂY ---
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        # --- THUẬT TOÁN AUTO-FIX TÊN TRỌNG SỐ ---
        target_state_dict = model.state_dict()
        new_state_dict = {}

        for key, value in state_dict.items():
            new_key = key
            # Xử lý lỗi 1: File lưu bị dính chữ 'module.' (do train bằng nhiều GPU)
            if new_key.startswith('module.'):
                new_key = new_key[7:]
            # Xử lý lỗi 2: File lưu bị dính chữ 'model.'
            if new_key.startswith('model.') and new_key not in target_state_dict:
                new_key = new_key[6:]
            # Xử lý lỗi 3: File lưu thiếu chữ 'model.'
            if new_key not in target_state_dict and ('model.' + new_key) in target_state_dict:
                new_key = 'model.' + new_key

            new_state_dict[new_key] = value

        # Nạp lại với bộ tên đã được tự động sửa
        load_result = model.load_state_dict(new_state_dict, strict=False)

        # In kết quả kiểm tra
        success_count = len(new_state_dict) - len(load_result.unexpected_keys)
        print(f"✅ [DEBUG] Số trọng số nạp THÀNH CÔNG: {success_count} / {len(new_state_dict)}")
        print(f"⚠️ [DEBUG] Số trọng số KHÔNG KHỚP (thừa): {len(load_result.unexpected_keys)}")

        if success_count == 0:
            print("❌ [CẢNH BÁO ĐỎ]: AUTO-FIX THẤT BẠI. VẪN NẠP TRƯỢT 100%!")
            print("👉 Tên trong File .pt (Ví dụ):", list(new_state_dict.keys())[:2])
            print("👉 Tên Mô hình cần (Ví dụ):", list(target_state_dict.keys())[:2])
            print("=> HÃY COPY 2 DÒNG VÍ DỤ TRÊN GỬI CHO ANH ĐỂ ANH SỬA TẬN GỐC!")
        else:
            print("🎉 CHÚC MỪNG! Đã nạp thành công kiến thức. Chuẩn bị xem điểm số tăng vọt!")

    else:
        print("[eval] KHÔNG nạp checkpoint. Đang chạy Baseline 1 (Zero-shot InstructBLIP gốc)!")

    if args.stage2_adapter is not None:
        lora_prefixes = [p.strip() for p in args.lora_target_prefixes.split(",") if p.strip()]
        inject_lora(
            model,
            target_prefixes=lora_prefixes,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        if not args.stage2_adapter.exists():
            raise FileNotFoundError(f"Stage2 adapter not found: {args.stage2_adapter}")

        print(f"[*] Đang nạp LoRA Adapter từ: {args.stage2_adapter}")
        checkpoint = torch.load(args.stage2_adapter, map_location="cpu")
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint,
                                                                  dict) and "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=False)

    tokenizer = processor.tokenizer
    metrics, rows = evaluate(
        model,
        processor,
        tokenizer,
        test_data,
        device,
        args.max_new_tokens,
        eval_format=args.eval_format,
    )
    if args.eval_format == "choice":
        print(f"[eval] Accuracy: {metrics['accuracy']:.4f}")
    elif args.eval_format == "blank":
        print(
            f"[eval] Exact Match: {metrics['exact_match']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"BLEU-1: {metrics['bleu1']:.4f}"
        )
    else:
        print(
            f"[eval] Exact Match: {metrics['exact_match']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"BLEU-1: {metrics['bleu1']:.4f} | "
            f"ROUGE-L: {metrics['rouge_l']:.4f}"
        )
    if args.output_predictions:
        args.output_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.output_predictions.open("w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"[eval] wrote predictions to {args.output_predictions}")


def save_state_dict(model: nn.Module, path: Path, only_lora: bool = False):
    state = model.state_dict()
    if only_lora:
        state = {k: v for k, v in state.items() if "lora_A" in k or "lora_B" in k}
    torch.save(state, path)
    print(f"[*] Đã lưu checkpoint tại: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["stage1", "stage2", "eval"],
        required=True,
        help="Which step to run",
    )
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--test-jsonl", type=Path, default=None)
    parser.add_argument("--stage1-checkpoint", type=Path, default=None)
    parser.add_argument("--stage2-adapter", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/baseline2"))
    parser.add_argument("--output-predictions", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-answer-length", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument(
        "--eval-format",
        choices=["open", "blank", "choice"],
        default="open",
        help="How to build prompts and metrics for eval",
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume from a saved training checkpoint")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="Print training progress every N steps; set 0 to show only a tqdm progress bar",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
        help="Clip gradients to this norm; set 0 to disable",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce VRAM usage",
    )

    parser.add_argument("--stage1-epochs", type=int, default=5)
    parser.add_argument("--stage1-lr", type=float, default=1e-5)
    parser.add_argument(
        "--stage1-train-prefixes",
        type=str,
        default="qformer,language_projection",
        help="Comma-separated module prefixes to unfreeze in stage 1",
    )
    parser.add_argument("--lora-epochs", type=int, default=5)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-prefixes",
        type=str,
        default="qformer,language_model",
        help="Comma-separated module prefixes to LoRA-wrap in stage 2",
    )
    args = parser.parse_args()

    if args.train_jsonl is None and args.mode in {"stage1", "stage2"}:
        raise SystemExit("--train-jsonl is required for stage1/stage2")
    if args.val_jsonl is None and args.mode in {"stage1", "stage2"}:
        raise SystemExit("--val-jsonl is required for stage1/stage2")
    if args.test_jsonl is None and args.mode == "eval":
        raise SystemExit("--test-jsonl is required for eval")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "float16" if device.type == "cuda" else "float32"
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_name]

    model_id = resolve_model_id(args.model_id)
    print(f"[model] using: {model_id}")
    print(f"[model] device={device} dtype={dtype_name}")
    processor, model = load_model(model_id, device=device, dtype=dtype)
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    train_data = read_jsonl(args.train_jsonl) if args.train_jsonl else []
    val_data = read_jsonl(args.val_jsonl) if args.val_jsonl else []
    test_data = read_jsonl(args.test_jsonl) if args.test_jsonl else []

    if args.mode == "stage1":
        run_stage1(args, processor, model, train_data, val_data, device, dtype)
    elif args.mode == "stage2":
        run_stage2(args, processor, model, train_data, val_data, device, dtype)
    elif args.mode == "eval":
        run_eval(args, processor, model, test_data, device)


if __name__ == "__main__":
    main()
