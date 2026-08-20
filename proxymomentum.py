"""
InstructBLIP continuous momentum-proxy experiment for PMC-VQA.

This is an adaptation, not an exact reproduction, of the paper setup:
- The paper target is image -> description/report.
- PMC-VQA is question-answer data, so VQA training should normally keep the
  question in the prompt and remove only hand-written instruction templates.

Key design choices in this version:
- Baseline is evaluated before any proxy is created.
- Proxy is a standalone continuous nn.Parameter, not added to the tokenizer.
- There is no proxy in the Q-Former tokenizer.
- Online proxy receives gradients.
- Momentum proxy is an EMA copy and is the value used in forward through a
  straight-through estimator.
- Supports ablations: proxy-only, qformer-only, proxy-qformer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, Sequence


CHOICE_LABELS = ["A", "B", "C", "D", "E"]


def _require_torch():
    try:
        import torch  # noqa: F401

        return torch
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "PyTorch is not installed. Install torch + transformers before running."
        ) from exc


def _require_transformers():
    try:
        from transformers import AutoProcessor, InstructBlipForConditionalGeneration

        return AutoProcessor, InstructBlipForConditionalGeneration
    except Exception as exc:  # pragma: no cover
        raise SystemExit("transformers is not installed. Install transformers first.") from exc


@dataclass
class Sample:
    image: str
    text: str = ""
    question: str | None = None
    blank_question: str | None = None
    answer: str | None = None
    answer_label: str | None = None
    choices: list[str] | None = None


@dataclass
class TrainConfig:
    experiment_kind: str
    train_variant: str
    train_with_instruction: bool
    task: str
    train_task: str
    eval_task: str
    train_format: str
    eval_format: str
    train_target_format: str
    choice_target_format: str
    proxy_len: int
    ema: float
    train_prefixes: str
    train_lm: bool
    dtype: str
    grad_clip_norm: float
    weight_decay: float
    response_shuffle: bool


def normalize_text(text: str) -> str:
    return " ".join(str(text).lower().strip().split())


def strip_choice_prefix(choice: str) -> str:
    choice = choice.strip()
    for sep in (":", "."):
        if sep in choice:
            prefix, rest = choice.split(sep, 1)
            if prefix.strip().upper() in set(CHOICE_LABELS):
                return rest.strip()
    return choice


def infer_answer_label(sample: Sample) -> str | None:
    if sample.answer_label:
        return sample.answer_label.strip().upper()
    if not sample.answer or not sample.choices:
        return None

    answer = normalize_text(sample.answer)
    labels = CHOICE_LABELS
    for label, choice in zip(labels, sample.choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if answer == choice_text:
            return label
    for label, choice in zip(labels, sample.choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if choice_text and (choice_text in answer or answer in choice_text):
            return label
    return None


def infer_answer_label_from_text(answer: str | None, choices: list[str] | None) -> str | None:
    if not answer or not choices:
        return None

    label_answer = answer.strip().upper()
    if label_answer in set(CHOICE_LABELS):
        return label_answer

    answer_text = normalize_text(answer)
    labels = CHOICE_LABELS
    for label, choice in zip(labels, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if answer_text == choice_text:
            return label
    for label, choice in zip(labels, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if choice_text and (choice_text in answer_text or answer_text in choice_text):
            return label
    return None


def load_jsonl(path: Path) -> list[Sample]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find data file: {path}")

    samples: list[Sample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            samples.append(
                Sample(
                    image=str(obj["image"]),
                    text=str(obj.get("text", obj.get("caption", obj.get("description", "")))),
                    question=obj.get("question") or obj.get("query") or obj.get("prompt"),
                    blank_question=obj.get("blank_question"),
                    answer=obj.get("answer"),
                    answer_label=obj.get("answer_label"),
                    choices=obj.get("choices"),
                )
            )
    if not samples:
        raise ValueError(f"No samples found in {path}")
    return samples


def split_samples(samples: Sequence[Sample], seed: int, holdout_frac: float):
    rng = random.Random(seed)
    items = list(samples)
    rng.shuffle(items)
    holdout_n = max(1, int(round(len(items) * holdout_frac)))
    holdout_n = min(holdout_n, len(items) - 1) if len(items) > 1 else 0
    train = items[:-holdout_n] if holdout_n else items
    test = items[-holdout_n:] if holdout_n else items[:]
    return train, test


def batch_iter(samples: Sequence[Sample], batch_size: int, seed: int):
    rng = random.Random(seed)
    items = list(samples)
    rng.shuffle(items)
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def freeze_all_params(model):
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_by_name(model, allow_patterns: Iterable[str]):
    patterns = [p for p in allow_patterns if p]
    for name, param in model.named_parameters():
        if any(pat in name for pat in patterns):
            param.requires_grad = True


def trainable_state_dict(model):
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_trainable_state(torch, model, state):
    if not state:
        print("[resume] checkpoint has no trainable_model_state", flush=True)
        return

    params = dict(model.named_parameters())
    loaded = 0
    skipped = []
    with torch.no_grad():
        for name, tensor in state.items():
            param = params.get(name)
            if param is None or tuple(param.shape) != tuple(tensor.shape):
                skipped.append(name)
                continue
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded += 1
    print(f"[resume] loaded {loaded} trainable tensor(s)", flush=True)
    if skipped:
        print(f"[resume] skipped {len(skipped)} tensor(s) with missing/mismatched names", flush=True)


def load_proxy_state(torch, model, checkpoint):
    online = checkpoint.get("online_proxy")
    momentum = checkpoint.get("momentum_proxy")
    if online is None:
        return None, None

    embedding = get_lm_embedding_layer(model)
    online = torch.nn.Parameter(
        online.to(device=embedding.weight.device, dtype=embedding.weight.dtype).clone()
    )
    if momentum is None:
        momentum = online.detach().clone()
    else:
        momentum = momentum.to(device=embedding.weight.device, dtype=embedding.weight.dtype).clone()
    print(f"[resume] loaded proxy tensors shape={tuple(online.shape)}", flush=True)
    return online, momentum


def build_choice_prompt(sample: Sample) -> str:
    question = str(sample.question or "").strip()
    if "choices:" in question.lower() or "answer:" in question.lower():
        if "respond with" in question.lower() or "option letter" in question.lower():
            return question
        return f"{question}\nRespond with the correct option letter only."
    if not sample.choices:
        return question

    lines = [f"Question: {question}", "Choices:"]
    labels = CHOICE_LABELS
    for label, choice in zip(labels, sample.choices):
        choice = choice.strip()
        if choice[:2].upper() in {f"{label}:", f"{label}."}:
            lines.append(choice)
        else:
            lines.append(f"{label}. {choice}")
    lines.append("Respond with the correct option letter only.")
    lines.append("Answer:")
    return "\n".join(lines)


def build_vqa_prompt(sample: Sample, eval_format: str) -> str:
    if eval_format == "blank":
        return str(sample.blank_question or sample.question or "").strip()
    if eval_format == "choice":
        return build_choice_prompt(sample)
    raise ValueError(f"Unsupported eval_format: {eval_format}")


def build_prompt(
    sample: Sample,
    task: str,
    include_instruction: bool,
    caption_instruction: str,
    eval_format: str,
) -> str:
    if not include_instruction:
        return ""
    if task == "vqa":
        return build_vqa_prompt(sample, eval_format)
    if task == "caption":
        return caption_instruction
    raise ValueError(f"Unsupported task: {task}")


def target_text(sample: Sample, task: str, target_format: str = "answer") -> str:
    if task == "vqa":
        if target_format == "choice-label":
            return str(infer_answer_label(sample) or sample.answer or "")
        if target_format == "auto":
            return str(infer_answer_label(sample) or sample.answer or "")
        return str(sample.answer or "")
    return str(sample.text or sample.answer or "")


def eval_target_text(sample: Sample, task: str, eval_format: str, choice_target_format: str) -> str:
    if task != "vqa":
        return target_text(sample, task)
    if eval_format == "choice":
        return target_text(sample, task, target_format=choice_target_format)
    return str(sample.answer or "")


def extract_choice_label(text: str) -> str | None:
    normalized = normalize_text(text).upper()
    normalized = normalized.replace("OPTION ", "")
    patterns = [
        r"^\s*([ABCDE])\s*$",
        r"^\s*([ABCDE])[\.\):\-]\s+",
        r"\b(?:ANSWER|ANS|OPTION|CHOICE)\s*(?:IS|:)?\s*([ABCDE])\b",
        r"\b(?:THE\s+)?(?:CORRECT\s+)?(?:ANSWER|OPTION|CHOICE)\s+(?:IS\s+)?([ABCDE])\b",
        r"\(([ABCDE])\)",
    ]
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return match.group(1)
    for label in CHOICE_LABELS:
        if re.search(rf"\b{label}\b", normalized) and len(normalized.split()) <= 5:
            return label
    return None


def shuffle_response(text: str, rng: random.Random, separator: str) -> str:
    parts = [part.strip() for part in text.split(separator) if part.strip()]
    if len(parts) <= 1:
        return text
    rng.shuffle(parts)
    return f"{separator} ".join(parts)


def make_batch(
    processor,
    tokenizer,
    batch: Sequence[Sample],
    task: str,
    include_instruction: bool,
    caption_instruction: str,
    eval_format: str,
    target_format: str,
    max_answer_len: int,
    response_shuffle: bool,
    shuffle_separator: str,
    rng: random.Random,
):
    from PIL import Image

    images = []
    for sample in batch:
        with Image.open(sample.image) as image:
            images.append(image.convert("RGB").copy())
    prompts = [
        build_prompt(
            s,
            task,
            include_instruction=include_instruction,
            caption_instruction=caption_instruction,
            eval_format=eval_format,
        )
        for s in batch
    ]
    targets = [target_text(s, task, target_format=target_format) for s in batch]
    if response_shuffle:
        targets = [shuffle_response(t, rng, shuffle_separator) for t in targets]

    enc = processor(images=images, text=prompts, padding=True, return_tensors="pt")
    tgt = tokenizer(
        targets,
        padding=True,
        truncation=True,
        max_length=max_answer_len,
        return_tensors="pt",
    )
    labels = tgt["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100
    return enc, labels


def move_to_device(inputs, labels, device):
    inputs = {k: v.to(device) for k, v in inputs.items()}
    return inputs, labels.to(device)


def get_lm_embedding_layer(model):
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    return model.language_model.get_input_embeddings()


def init_proxy_parameters(torch, model, proxy_len: int):
    embedding = get_lm_embedding_layer(model)
    hidden_size = embedding.embedding_dim
    std = float(getattr(getattr(model, "config", None), "initializer_range", 0.02) or 0.02)
    online_proxy = torch.nn.Parameter(
        torch.empty(proxy_len, hidden_size, device=embedding.weight.device, dtype=embedding.weight.dtype)
    )
    torch.nn.init.normal_(online_proxy, mean=0.0, std=std)
    momentum_proxy = online_proxy.detach().clone()
    return online_proxy, momentum_proxy


def proxy_forward_value(online_proxy, momentum_proxy, batch_size: int, training: bool):
    if online_proxy is None or momentum_proxy is None:
        return None
    if training:
        # Forward value is the EMA proxy, but gradient flows to online_proxy.
        proxy = momentum_proxy.detach() + (online_proxy - online_proxy.detach())
    else:
        proxy = momentum_proxy.detach()
    return proxy.unsqueeze(0).expand(batch_size, -1, -1)


def update_momentum_proxy(torch, online_proxy, momentum_proxy, ema: float):
    if online_proxy is None or momentum_proxy is None:
        return momentum_proxy
    with torch.no_grad():
        momentum_proxy.mul_(ema).add_(online_proxy.detach(), alpha=1.0 - ema)
    return momentum_proxy


def compute_lm_inputs(model, inputs, proxy_embeds=None):
    import torch

    pixel_values = inputs["pixel_values"]
    vision_outputs = model.vision_model(pixel_values=pixel_values, return_dict=True)
    image_embeds = vision_outputs[0]
    image_attention_mask = torch.ones(
        image_embeds.size()[:-1],
        dtype=torch.long,
        device=image_embeds.device,
    )

    query_tokens = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
    query_attention_mask = torch.ones(
        query_tokens.size()[:-1],
        dtype=torch.long,
        device=query_tokens.device,
    )

    qformer_kwargs = {
        "query_embeds": query_tokens,
        "encoder_hidden_states": image_embeds,
        "encoder_attention_mask": image_attention_mask,
        "return_dict": True,
    }
    if "qformer_input_ids" in inputs:
        qformer_text_mask = inputs.get("qformer_attention_mask")
        if qformer_text_mask is None:
            qformer_text_mask = torch.ones_like(inputs["qformer_input_ids"])
        qformer_kwargs["input_ids"] = inputs["qformer_input_ids"]
        qformer_kwargs["attention_mask"] = torch.cat(
            [query_attention_mask, qformer_text_mask],
            dim=1,
        )
    else:
        qformer_kwargs["attention_mask"] = query_attention_mask

    query_outputs = model.qformer(**qformer_kwargs)
    query_output = query_outputs[0][:, : query_tokens.size(1), :]
    visual_lm_embeds = model.language_projection(query_output)
    visual_lm_mask = torch.ones(
        visual_lm_embeds.size()[:-1],
        dtype=torch.long,
        device=visual_lm_embeds.device,
    )

    text_embeds = get_lm_embedding_layer(model)(inputs["input_ids"])
    text_mask = inputs.get("attention_mask")
    if text_mask is None:
        text_mask = torch.ones(inputs["input_ids"].shape, dtype=torch.long, device=text_embeds.device)

    embed_parts = [visual_lm_embeds]
    mask_parts = [visual_lm_mask]
    if proxy_embeds is not None:
        proxy_mask = torch.ones(proxy_embeds.size()[:-1], dtype=torch.long, device=proxy_embeds.device)
        embed_parts.append(proxy_embeds)
        mask_parts.append(proxy_mask)
    embed_parts.append(text_embeds)
    mask_parts.append(text_mask)

    inputs_embeds = torch.cat(embed_parts, dim=1)
    attention_mask = torch.cat(mask_parts, dim=1)
    prefix_len = attention_mask.shape[1] - inputs["input_ids"].shape[1]
    return inputs_embeds, attention_mask, prefix_len


def forward_model(model, inputs, labels, proxy_embeds=None):
    import torch

    inputs_embeds, attention_mask, prefix_len = compute_lm_inputs(model, inputs, proxy_embeds)
    lm_labels = labels
    if getattr(model.config, "use_decoder_only_language_model", False):
        ignore = torch.full(
            (labels.shape[0], prefix_len),
            -100,
            dtype=labels.dtype,
            device=labels.device,
        )
        lm_labels = torch.cat([ignore, labels], dim=1)
    return model.language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=lm_labels,
        return_dict=True,
    )


def generate_model(model, tokenizer, inputs, max_new_tokens: int, proxy_embeds=None) -> str:
    inputs_embeds, attention_mask, _ = compute_lm_inputs(model, inputs, proxy_embeds)
    output_ids = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def bleu_tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    return re.findall(r"[a-z0-9]+(?:[\.\-][a-z0-9]+)*", text)


def ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(0, len(tokens) - n + 1))


def cumulative_bleu(rows, max_order: int) -> float:
    matches_by_order = [0] * max_order
    possible_by_order = [0] * max_order
    ref_len = 0
    pred_len = 0

    for row in rows:
        reference = bleu_tokenize(row.get("target", ""))
        prediction = bleu_tokenize(row.get("prediction", ""))
        if not reference:
            continue

        ref_len += len(reference)
        pred_len += len(prediction)
        for order in range(1, max_order + 1):
            pred_counts = ngram_counts(prediction, order)
            ref_counts = ngram_counts(reference, order)
            overlap = pred_counts & ref_counts
            matches_by_order[order - 1] += sum(overlap.values())
            possible_by_order[order - 1] += max(0, len(prediction) - order + 1)

    if pred_len == 0 or ref_len == 0:
        return 0.0

    precisions = []
    smooth = 1.0
    for matches, possible in zip(matches_by_order, possible_by_order):
        if possible == 0:
            continue
        if matches > 0:
            precisions.append(matches / possible)
        else:
            smooth *= 2.0
            precisions.append(1.0 / (smooth * possible))

    if not precisions:
        return 0.0

    brevity_penalty = 1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / pred_len)
    return brevity_penalty * math.exp(sum(math.log(p) for p in precisions) / len(precisions))


def bleu_summary(rows):
    return {
        "bleu": cumulative_bleu(rows, 4),
        "bleu1": cumulative_bleu(rows, 1),
        "bleu2": cumulative_bleu(rows, 2),
        "bleu3": cumulative_bleu(rows, 3),
        "bleu4": cumulative_bleu(rows, 4),
    }


def token_f1(target: str, prediction: str) -> float:
    target_tokens = bleu_tokenize(target)
    pred_tokens = bleu_tokenize(prediction)
    if not target_tokens or not pred_tokens:
        return 0.0
    overlap = Counter(target_tokens) & Counter(pred_tokens)
    common = sum(overlap.values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(target_tokens)
    return 2 * precision * recall / (precision + recall)


def closest_choice_label(prediction: str, choices: list[str] | None) -> str | None:
    if not prediction or not choices:
        return None
    prediction_text = normalize_text(prediction)
    best_label = None
    best_score = -1.0
    for label, choice in zip(CHOICE_LABELS, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if not choice_text:
            continue
        score = SequenceMatcher(None, prediction_text, choice_text).ratio()
        if choice_text in prediction_text or prediction_text in choice_text:
            score = max(score, 0.95)
        if score > best_score:
            best_score = score
            best_label = label
    return best_label


def summarize_rows(rows):
    lengths = [len(r["prediction"].split()) for r in rows if r.get("prediction")]
    avg_len = sum(lengths) / max(1, len(lengths))
    correct = 0
    total = 0
    f1_scores = []
    choice_match_correct = 0
    choice_match_total = 0
    for row in rows:
        target = normalize_text(row.get("target", ""))
        prediction = normalize_text(row.get("prediction", ""))
        if target:
            total += 1
            if row.get("eval_format") == "choice":
                pred_label = extract_choice_label(row.get("prediction", ""))
                target_label = extract_choice_label(row.get("target", "")) or row.get("target", "").strip().upper()
                is_correct = pred_label is not None and pred_label == target_label
            else:
                is_correct = target == prediction
                f1_scores.append(token_f1(row.get("target", ""), row.get("prediction", "")))
                choices = row.get("choices")
                target_label = row.get("answer_label") or infer_answer_label_from_text(
                    row.get("target"), choices
                )
                pred_label = closest_choice_label(row.get("prediction", ""), choices)
                if target_label and pred_label:
                    choice_match_total += 1
                    if pred_label == target_label:
                        choice_match_correct += 1
            if is_correct:
                correct += 1
    summary = {
        "num_samples": len(rows),
        "avg_prediction_words": avg_len,
        "exact_match": correct / total if total else None,
    }
    if rows and rows[0].get("eval_format") == "blank":
        summary.update(bleu_summary(rows))
        summary.update(
            {
                "token_f1": sum(f1_scores) / max(1, len(f1_scores)),
                "choice_match_acc": (
                    choice_match_correct / choice_match_total if choice_match_total else None
                ),
                "choice_match_samples": choice_match_total,
            }
        )
    return summary


def build_amp(torch, device, dtype):
    use_amp = device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}
    use_scaler = use_amp and dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    return use_amp, use_scaler, scaler


def resolve_train_format(args) -> str:
    if args.train_task == "caption":
        return "blank"
    if args.train_format != "auto":
        return args.train_format
    if args.eval_format in {"blank", "choice"}:
        return args.eval_format
    if args.train_target_format == "choice-label":
        return "choice"
    return "blank"


def validate_train_samples(samples: Sequence[Sample], train_task: str):
    if train_task != "caption":
        return
    missing = sum(1 for sample in samples if not str(sample.text or "").strip())
    if missing:
        raise SystemExit(
            "--train-task caption requires every train JSONL row to contain a non-empty "
            "'text', 'caption', or 'description' field. "
            f"Missing description in {missing}/{len(samples)} train sample(s)."
        )


def optimizer_step(torch, optimizer, scaler, use_scaler, params, grad_clip_norm: float) -> bool:
    if grad_clip_norm > 0:
        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            return False
    if use_scaler:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return True


def build_optimizer_param_groups(model_params, online_proxy, lr: float, proxy_lr: float, weight_decay: float):
    groups = []
    model_params = list(model_params)
    if model_params:
        groups.append({"params": model_params, "lr": lr, "weight_decay": weight_decay})
    if online_proxy is not None:
        groups.append({"params": [online_proxy], "lr": proxy_lr, "weight_decay": 0.0})
    return groups


def save_checkpoint(
    torch,
    path: Path,
    model,
    optimizer,
    epoch: int,
    online_proxy,
    momentum_proxy,
    config: TrainConfig,
    losses: Sequence[float],
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "trainable_model_state": trainable_state_dict(model),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "online_proxy": online_proxy.detach().cpu() if online_proxy is not None else None,
        "momentum_proxy": momentum_proxy.detach().cpu() if momentum_proxy is not None else None,
        "config": asdict(config),
        "losses": list(losses),
    }
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None, help="Single JSONL for random train/eval split")
    parser.add_argument("--train-jsonl", type=Path, default=None, help="Official train JSONL")
    parser.add_argument("--test-jsonl", type=Path, default=None, help="Official test JSONL")
    parser.add_argument("--limit", type=int, default=None, help="Limit loaded samples or official train samples")
    parser.add_argument("--eval-limit", type=int, default=None, help="Optional limit for official/random test samples")
    parser.add_argument(
        "--paper-preset",
        choices=["none", "instfree"],
        default="none",
        help=(
            "instfree applies the paper-like setup: train image-description pairs "
            "with momentum proxy, response shuffling, then evaluate VQA choice "
            "without proxy."
        ),
    )
    parser.add_argument("--task", choices=["caption", "vqa"], default="vqa")
    parser.add_argument(
        "--train-task",
        choices=["caption", "vqa"],
        default=None,
        help="Task/objective used for training. Defaults to --task.",
    )
    parser.add_argument(
        "--eval-task",
        choices=["caption", "vqa"],
        default=None,
        help="Task used for evaluation. Defaults to --task.",
    )
    parser.add_argument("--experiment-kind", choices=["reproduction", "adaptation"], default="adaptation")
    parser.add_argument("--model", type=str, default="Salesforce/instructblip-flan-t5-xl")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--proxy-warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--proxy-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout-frac", type=float, default=0.25)
    parser.add_argument("--proxy-len", type=int, default=8)
    parser.add_argument("--ema", type=float, default=0.995)
    parser.add_argument("--max-answer-len", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--caption-instruction", type=str, default="Describe the image.")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("instructblip_proxy_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/proxymomentum"))
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume training from a checkpoint saved by this script.",
    )
    parser.add_argument(
        "--eval-format",
        choices=["blank", "choice", "both"],
        default="both",
        help="PMC-VQA evaluation prompt format.",
    )
    parser.add_argument(
        "--train-format",
        choices=["auto", "blank", "choice"],
        default="auto",
        help=(
            "Prompt format used during training. auto follows --eval-format when it is "
            "blank/choice; with eval-format=both, auto uses choice for choice-label "
            "targets and blank otherwise."
        ),
    )
    parser.add_argument(
        "--train-target-format",
        choices=["answer", "choice-label", "auto"],
        default="answer",
        help="Training target format. Use answer for blank/free-answer, choice-label for option labels.",
    )
    parser.add_argument(
        "--choice-target-format",
        choices=["answer", "choice-label", "auto"],
        default="auto",
        help="Target format used when evaluating --eval-format choice.",
    )
    parser.add_argument(
        "--train-variant",
        choices=["proxy-only", "qformer-only", "proxy-qformer"],
        default="proxy-qformer",
        help="Ablation variant to train.",
    )
    parser.add_argument(
        "--train-prefixes",
        type=str,
        default="qformer,language_projection",
        help="Comma-separated parameter-name fragments for qformer variants.",
    )
    parser.add_argument("--train-lm", action="store_true")
    parser.add_argument(
        "--train-with-instruction",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Keep question/caption prompt in training. Default: True for VQA adaptation, "
            "False for caption/report reproduction."
        ),
    )
    parser.add_argument(
        "--eval-with-proxy",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use proxy at tuned evaluation. Default: auto-enable when the train variant uses proxy.",
    )
    parser.add_argument("--response-shuffle", action="store_true")
    parser.add_argument("--shuffle-separator", type=str, default=",")
    parser.add_argument(
        "--mode",
        choices=["baseline", "proxy", "train", "both"],
        default="both",
        help="baseline: clean pretrained eval; train/proxy: train selected variant; both: eval then train.",
    )
    args = parser.parse_args()
    if args.mode == "proxy":
        args.mode = "train"

    if args.paper_preset == "instfree":
        args.experiment_kind = "adaptation"
        args.task = "vqa"
        args.train_task = "caption"
        args.eval_task = "vqa"
        args.train_with_instruction = False
        args.eval_format = "choice"
        args.train_format = "blank"
        args.train_target_format = "answer"
        args.choice_target_format = "choice-label"
        args.eval_with_proxy = False
        args.response_shuffle = True
        args.proxy_len = 8
        args.ema = 0.999
        print(
            "[preset] instfree: train image->description with momentum proxy + "
            "response shuffling; eval multiple-choice VQA without proxy.",
            flush=True,
        )

    if args.train_task is None:
        args.train_task = args.task
    if args.eval_task is None:
        args.eval_task = args.task

    torch = _require_torch()
    AutoProcessor, InstructBlipForConditionalGeneration = _require_transformers()

    if args.train_with_instruction is None:
        args.train_with_instruction = args.train_task == "vqa"
    if args.train_task == "vqa" and not args.train_with_instruction:
        print(
            "[warn] VQA training without question prompt is proxy-only image->answer. "
            "This is closer to strict instruction-free reproduction but may be weak for PMC-VQA.",
            flush=True,
        )
    if args.train_task == "caption" and args.eval_task == "vqa":
        print(
            "[mode] instruction-free setup: training image->description/caption with proxy; "
            "evaluation uses VQA text questions.",
            flush=True,
        )
    if args.experiment_kind == "reproduction" and args.train_task == "vqa":
        print(
            "[warn] Paper reproduction expects image->description/report targets. "
            "PMC-VQA question-answer training should be reported as adaptation.",
            flush=True,
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.train_jsonl is not None or args.test_jsonl is not None:
        if args.train_jsonl is None or args.test_jsonl is None:
            raise SystemExit("--train-jsonl and --test-jsonl must be provided together")
        train_samples = load_jsonl(args.train_jsonl)
        test_samples = load_jsonl(args.test_jsonl)
        if args.limit is not None:
            train_samples = train_samples[: args.limit]
        if args.eval_limit is not None:
            test_samples = test_samples[: args.eval_limit]
        print(
            f"[data] using official split train={args.train_jsonl} test={args.test_jsonl}",
            flush=True,
        )
    else:
        if args.data is None:
            raise SystemExit("Provide either --data or both --train-jsonl and --test-jsonl")
        samples = load_jsonl(args.data)
        if args.limit is not None:
            samples = samples[: args.limit]
        train_samples, test_samples = split_samples(samples, args.seed, args.holdout_frac)
        if args.eval_limit is not None:
            test_samples = test_samples[: args.eval_limit]
        print(
            f"[data] using random split from {args.data} holdout_frac={args.holdout_frac}",
            flush=True,
        )
    if args.mode in {"train", "both"}:
        validate_train_samples(train_samples, args.train_task)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "bfloat16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else (
            "float16" if device.type == "cuda" else "float32"
        )
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype_name]
    use_amp, use_scaler, scaler = build_amp(torch, device, dtype)
    train_format = resolve_train_format(args)
    if args.eval_format == "both" and train_format not in {"blank", "choice"}:
        raise SystemExit(f"Invalid resolved train_format: {train_format}")
    if args.eval_format == "both":
        print(
            f"[format] --eval-format both includes blank and choice; training uses --train-format {train_format}.",
            flush=True,
        )

    processor = AutoProcessor.from_pretrained(args.model)
    model = InstructBlipForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)

    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    eval_formats = ["blank", "choice"] if args.eval_format == "both" else [args.eval_format]

    def eval_generations(use_proxy: bool, online_proxy=None, momentum_proxy=None):
        try:
            from tqdm import tqdm
        except ImportError as exc:
            raise SystemExit("Install tqdm to show evaluation progress: pip install tqdm") from exc

        model.eval()
        by_format = {}
        for eval_format in eval_formats:
            rows = []
            with torch.no_grad():
                iterator = tqdm(
                    test_samples,
                    desc=f"eval-{eval_format}",
                    dynamic_ncols=True,
                    leave=True,
                )
                for sample in iterator:
                    from PIL import Image

                    with Image.open(sample.image) as raw_image:
                        image = raw_image.convert("RGB").copy()
                    prompt = build_prompt(
                        sample,
                        args.eval_task,
                        include_instruction=True,
                        caption_instruction=args.caption_instruction,
                        eval_format=eval_format,
                    )
                    inputs = processor(images=image, text=prompt, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    proxy_embeds = None
                    if use_proxy and momentum_proxy is not None:
                        proxy_embeds = proxy_forward_value(
                            online_proxy,
                            momentum_proxy,
                            batch_size=1,
                            training=False,
                        )
                    with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                        prediction = generate_model(
                            model,
                            tokenizer,
                            inputs,
                            max_new_tokens=args.max_new_tokens,
                            proxy_embeds=proxy_embeds,
                        )
                    rows.append(
                        {
                            "image": sample.image,
                            "question": sample.question,
                            "eval_format": eval_format,
                            "prompt": prompt,
                            "target": eval_target_text(
                                sample,
                                args.eval_task,
                                eval_format,
                                args.choice_target_format,
                            ),
                            "prediction": prediction,
                            "choices": sample.choices,
                            "answer_label": infer_answer_label(sample),
                        }
                    )
            by_format[eval_format] = rows
        return by_format

    # Clean baseline: no proxy object, no tokenizer resize, no trainable changes.
    baseline_by_format = None
    if args.mode in {"baseline", "both"}:
        baseline_by_format = eval_generations(use_proxy=False)

    config = TrainConfig(
        experiment_kind=args.experiment_kind,
        train_variant=args.train_variant,
        train_with_instruction=args.train_with_instruction,
        task=args.task,
        train_task=args.train_task,
        eval_task=args.eval_task,
        train_format=train_format,
        eval_format=args.eval_format,
        train_target_format=args.train_target_format,
        choice_target_format=args.choice_target_format,
        proxy_len=args.proxy_len,
        ema=args.ema,
        train_prefixes=args.train_prefixes,
        train_lm=args.train_lm,
        dtype=dtype_name,
        grad_clip_norm=args.grad_clip_norm,
        weight_decay=args.weight_decay,
        response_shuffle=args.response_shuffle,
    )

    warmup_losses: list[float] = []
    losses: list[float] = []
    tuned_by_format = None
    tuned_eval_uses_proxy = None
    online_proxy = None
    momentum_proxy = None
    resume_checkpoint = None
    resume_epoch = 0
    if args.resume_from is not None:
        if args.mode not in {"train", "both"}:
            raise SystemExit("--resume-from only makes sense with --mode train or --mode both")
        if not args.resume_from.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")
        resume_checkpoint = torch.load(args.resume_from, map_location="cpu")
        resume_epoch = int(resume_checkpoint.get("epoch", 0) or 0)
        losses = list(resume_checkpoint.get("losses") or [])
        print(
            f"[resume] loaded checkpoint {args.resume_from} at epoch={resume_epoch}",
            flush=True,
        )

    if args.mode in {"train", "both"}:
        use_proxy = args.train_variant in {"proxy-only", "proxy-qformer"}
        use_qformer = args.train_variant in {"qformer-only", "proxy-qformer"}

        if use_proxy:
            if resume_checkpoint is not None and resume_checkpoint.get("online_proxy") is not None:
                online_proxy, momentum_proxy = load_proxy_state(torch, model, resume_checkpoint)
            else:
                online_proxy, momentum_proxy = init_proxy_parameters(torch, model, args.proxy_len)

        if use_proxy and args.proxy_warmup_epochs > 0 and resume_checkpoint is None:
            freeze_all_params(model)
            proxy_optimizer = torch.optim.AdamW(
                build_optimizer_param_groups(
                    [],
                    online_proxy,
                    lr=args.lr,
                    proxy_lr=args.proxy_lr,
                    weight_decay=args.weight_decay,
                )
            )
            for epoch in range(1, args.proxy_warmup_epochs + 1):
                model.train()
                rng = random.Random(args.seed + epoch)
                for step, batch in enumerate(
                    batch_iter(train_samples, args.batch_size, seed=args.seed + epoch),
                    start=1,
                ):
                    enc, labels = make_batch(
                        processor,
                        tokenizer,
                        batch,
                        args.train_task,
                        include_instruction=args.train_with_instruction,
                        caption_instruction=args.caption_instruction,
                        eval_format=train_format,
                        target_format=args.train_target_format,
                        max_answer_len=args.max_answer_len,
                        response_shuffle=args.response_shuffle,
                        shuffle_separator=args.shuffle_separator,
                        rng=rng,
                    )
                    enc, labels = move_to_device(enc, labels, device)
                    proxy_embeds = proxy_forward_value(
                        online_proxy,
                        momentum_proxy,
                        batch_size=labels.shape[0],
                        training=True,
                    )
                    with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                        loss = forward_model(model, enc, labels, proxy_embeds=proxy_embeds).loss
                    if not torch.isfinite(loss):
                        print(f"[warmup] non-finite loss epoch={epoch} step={step}, skipping", flush=True)
                        proxy_optimizer.zero_grad(set_to_none=True)
                        continue
                    proxy_optimizer.zero_grad(set_to_none=True)
                    if use_scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    stepped = optimizer_step(
                        torch,
                        proxy_optimizer,
                        scaler,
                        use_scaler,
                        [online_proxy],
                        args.grad_clip_norm,
                    )
                    if stepped:
                        momentum_proxy = update_momentum_proxy(torch, online_proxy, momentum_proxy, args.ema)
                    warmup_losses.append(float(loss.item()))
                    print(f"warmup_epoch={epoch} step={step} loss={loss.item():.4f}", flush=True)

        freeze_all_params(model)
        train_params = []
        if use_qformer:
            train_patterns = [p.strip() for p in args.train_prefixes.split(",") if p.strip()]
            unfreeze_by_name(model, train_patterns)
            if args.train_lm:
                unfreeze_by_name(model, ["language_model", "lm_head"])
            train_params.extend([p for p in model.parameters() if p.requires_grad])
        if use_proxy:
            train_params.append(online_proxy)
        if not train_params:
            raise SystemExit("No trainable parameters selected. Check --train-variant.")

        if resume_checkpoint is not None:
            load_trainable_state(torch, model, resume_checkpoint.get("trainable_model_state"))

        model_train_params = [p for p in train_params if p is not online_proxy]
        optimizer = torch.optim.AdamW(
            build_optimizer_param_groups(
                model_train_params,
                online_proxy if use_proxy else None,
                lr=args.lr,
                proxy_lr=args.proxy_lr,
                weight_decay=args.weight_decay,
            )
        )
        if resume_checkpoint is not None and resume_checkpoint.get("optimizer_state") is not None:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if hasattr(value, "to"):
                        state[key] = value.to(device)
            print("[resume] loaded optimizer state", flush=True)

        start_epoch = resume_epoch + 1
        if start_epoch > args.epochs:
            print(
                f"[resume] checkpoint epoch={resume_epoch} already reached --epochs {args.epochs}; "
                "skipping training and running evaluation.",
                flush=True,
            )
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            rng = random.Random(args.seed + 1000 + epoch)
            for step, batch in enumerate(
                batch_iter(train_samples, args.batch_size, seed=args.seed + 1000 + epoch),
                start=1,
            ):
                enc, labels = make_batch(
                    processor,
                    tokenizer,
                    batch,
                    args.train_task,
                    include_instruction=args.train_with_instruction,
                    caption_instruction=args.caption_instruction,
                    eval_format=train_format,
                    target_format=args.train_target_format,
                    max_answer_len=args.max_answer_len,
                    response_shuffle=args.response_shuffle,
                    shuffle_separator=args.shuffle_separator,
                    rng=rng,
                )
                enc, labels = move_to_device(enc, labels, device)
                proxy_embeds = None
                if use_proxy:
                    proxy_embeds = proxy_forward_value(
                        online_proxy,
                        momentum_proxy,
                        batch_size=labels.shape[0],
                        training=True,
                    )
                with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                    loss = forward_model(model, enc, labels, proxy_embeds=proxy_embeds).loss
                if not torch.isfinite(loss):
                    print(f"[train] non-finite loss epoch={epoch} step={step}, skipping", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.zero_grad(set_to_none=True)
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                stepped = optimizer_step(
                    torch,
                    optimizer,
                    scaler,
                    use_scaler,
                    train_params,
                    args.grad_clip_norm,
                )
                if stepped and use_proxy:
                    momentum_proxy = update_momentum_proxy(torch, online_proxy, momentum_proxy, args.ema)
                losses.append(float(loss.item()))
                print(f"epoch={epoch} step={step} loss={loss.item():.4f}", flush=True)

            save_checkpoint(
                torch,
                args.output_dir / f"{args.train_variant}_epoch{epoch:03d}.pt",
                model,
                optimizer,
                epoch,
                online_proxy,
                momentum_proxy,
                config,
                losses,
            )
            save_checkpoint(
                torch,
                args.output_dir / f"{args.train_variant}_latest.pt",
                model,
                optimizer,
                epoch,
                online_proxy,
                momentum_proxy,
                config,
                losses,
            )

        if args.eval_with_proxy is None:
            tuned_eval_uses_proxy = False if args.train_task == "caption" else use_proxy
        else:
            tuned_eval_uses_proxy = args.eval_with_proxy
        if use_proxy and not tuned_eval_uses_proxy:
            print("[eval] proxy is discarded during tuned evaluation", flush=True)
        tuned_by_format = eval_generations(
            use_proxy=tuned_eval_uses_proxy,
            online_proxy=online_proxy,
            momentum_proxy=momentum_proxy,
        )

    result = {
        "train_size": len(train_samples),
        "test_size": len(test_samples),
        "config": asdict(config),
        "warmup_loss_mean": sum(warmup_losses) / max(1, len(warmup_losses)),
        "loss_mean": sum(losses) / max(1, len(losses)),
        "loss_last": losses[-1] if losses else None,
        "baseline_summary": (
            {fmt: summarize_rows(rows) for fmt, rows in baseline_by_format.items()}
            if baseline_by_format is not None
            else None
        ),
        "baseline": baseline_by_format,
        "tuned_summary": (
            {fmt: summarize_rows(rows) for fmt, rows in tuned_by_format.items()}
            if tuned_by_format is not None
            else None
        ),
        "tuned": tuned_by_format,
        "model": args.model,
        "mode": args.mode,
        "eval_with_proxy": tuned_eval_uses_proxy,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
