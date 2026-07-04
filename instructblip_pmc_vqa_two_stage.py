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
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoProcessor, InstructBlipForConditionalGeneration


@dataclass
class Sample:
    image: str
    question: str
    answer: str


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def exact_match(prediction: str, target: str) -> bool:
    return normalize_text(prediction) == normalize_text(target)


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
            if question is None or answer is None:
                raise ValueError(
                    "Each row must contain image/question/answer "
                    "(or compatible aliases like text/caption for answer)."
                )
            rows.append(Sample(image=str(image), question=str(question), answer=str(answer)))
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
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear expects nn.Linear")
        self.base = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base_layer.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        out = self.base(x)
        if self.rank <= 0:
            return out
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return out + lora_out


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
    questions = [s.question for s in batch]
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
@torch.no_grad()
def evaluate(model, processor, tokenizer, data: Sequence[Sample], device: torch.device, max_new_tokens: int):
    model.eval()
    rows = []

    from rouge_score import rouge_scorer
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from tqdm import tqdm

    rouge_scorer_inst = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smoothie = SmoothingFunction().method4

    # tqdm giúp hiển thị thanh phần trăm chạy Test
    for sample in tqdm(data, desc="Đang chạy Eval/Test"):
        from PIL import Image
        image = Image.open(sample.image).convert("RGB")
        prompt = sample.question
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        prediction = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # 1. Tính Exact Match
        is_correct = exact_match(prediction, sample.answer)

        # 2. Tính BLEU Score
        ref_tokens = [normalize_text(sample.answer).split()]
        pred_tokens = normalize_text(prediction).split()
        bleu = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothie)

        # 3. Tính ROUGE-L Score
        rouge_l = rouge_scorer_inst.score(sample.answer, prediction)['rougeL'].fmeasure

        rows.append(
            {
                "image": sample.image,
                "question": sample.question,
                "target": sample.answer,
                "prediction": prediction,
                "correct": is_correct,
                "bleu": bleu,
                "rouge_l": rouge_l
            }
        )

    acc = sum(int(r["correct"]) for r in rows) / max(1, len(rows))
    avg_bleu = sum(r["bleu"] for r in rows) / max(1, len(rows))
    avg_rouge = sum(r["rouge_l"] for r in rows) / max(1, len(rows))

    metrics = {
        "exact_match": acc,
        "bleu": avg_bleu,
        "rouge_l": avg_rouge
    }

    return metrics, rows


def run_stage1(args, processor, model, train_data, val_data, device, dtype):
    freeze_all(model)
    stage1_prefixes = [p.strip() for p in args.stage1_train_prefixes.split(",") if p.strip()]
    unfreeze_prefixes(model, stage1_prefixes)
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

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
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(batch_iter(train_data, args.batch_size, seed=args.seed + epoch), start=1):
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
            if step == num_batches:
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
            val_acc, _ = evaluate(model, processor, tokenizer, val_data, device, args.max_new_tokens)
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


def run_stage2(args, processor, model, train_data, val_data, device, dtype):
    if args.stage1_checkpoint is None:
        raise SystemExit("--stage1-checkpoint is required for stage 2")

    load_state_dict(model, args.stage1_checkpoint, strict=True)

    lora_prefixes = [p.strip() for p in args.lora_target_prefixes.split(",") if p.strip()]
    injected_paths = inject_lora(
        model,
        target_prefixes=lora_prefixes,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )

    freeze_all(model)
    for name, param in model.named_parameters():
        if "lora_A.weight" in name or "lora_B.weight" in name:
            param.requires_grad = True
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    trainable, total = trainable_parameter_count(model)
    print(f"[stage2] injected {len(injected_paths)} linear layers with LoRA")
    print(f"[stage2] trainable params: {trainable:,} / {total:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lora_lr,
        weight_decay=args.weight_decay,
    )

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

    for epoch in range(1, args.lora_epochs + 1):
        if epoch < start_epoch:
            continue
        epoch_start = time.perf_counter()
        model.train()
        losses = []
        num_batches = max(1, (len(train_data) + args.batch_size - 1) // args.batch_size)
        num_updates = max(1, math.ceil(num_batches / max(1, args.grad_accum_steps)))
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(batch_iter(train_data, args.batch_size, seed=args.seed + 1000 + epoch), start=1):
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
            loss_to_backprop.backward()
            losses.append(float(loss.item()))
            should_step = (step % max(1, args.grad_accum_steps) == 0) or (step == num_batches)
            if should_step:
                if args.grad_clip_norm > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        max_norm=args.grad_clip_norm,
                    )
                    if not torch.isfinite(grad_norm):
                        print(
                            f"[stage2] warning: non-finite grad norm at epoch={epoch} step={step}, skipping optimizer step",
                            flush=True,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        continue
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if step == num_batches:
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
            val_acc, _ = evaluate(model, processor, tokenizer, val_data, device, args.max_new_tokens)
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

    tokenizer = processor.tokenizer
    metrics, rows = evaluate(model, processor, tokenizer, test_data, device, args.max_new_tokens)

    if args.stage2_adapter is not None:
        lora_prefixes = [p.strip() for p in args.lora_target_prefixes.split(",") if p.strip()]
        inject_lora(
            model,
            target_prefixes=lora_prefixes,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        load_state_dict(model, args.stage2_adapter, strict=False)

    tokenizer = processor.tokenizer
    metrics, rows = evaluate(model, processor, tokenizer, test_data, device, args.max_new_tokens)
    print(
        f"[eval] Exact Match: {metrics['exact_match']:.4f} | BLEU: {metrics['bleu']:.4f} | ROUGE-L: {metrics['rouge_l']:.4f}")
    if args.output_predictions:
        args.output_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.output_predictions.open("w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
        print(f"[eval] wrote predictions to {args.output_predictions}")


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
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume from a saved training checkpoint")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--log-every", type=int, default=10, help="Print training progress every N steps")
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
