"""
Proxy-Guided Adaptive Visual Prompting for InstructBLIP medical VQA.

This file implements the framework in the user's diagram as a practical
InstructBLIP adaptation:

Stage 1:
  image -> description/caption

Stage 2:
  image + question -> answer

Stage 3:
  optional downstream VQA fine-tuning with the same objective as Stage 2.

Architecture:
  frozen vision encoder
  question-conditioned AdaptiveVisualPromptCreator
  online Q-Former + language_projection
  EMA teacher branch: prompt creator + Q-Former + language_projection
  generation loss + proxy alignment loss
  optional LoRA on the language model

Compatibility notes:
  - HuggingFace InstructBLIP does not expose a separate "Proxy Q-Former"
    module. This implementation uses an EMA copy of the online Q-Former and
    prompt creator as the momentum proxy branch.
  - Adaptive visual prompts are inserted as extra Q-Former query embeddings,
    not as tokenizer tokens.
  - The EMA teacher branch is used only for alignment during training. At
    inference, the online branch can use or skip adaptive prompts with
    --eval-with-adaptive-prompt / --no-eval-with-adaptive-prompt.
"""

from __future__ import annotations

import argparse
import copy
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
    except Exception as exc:
        raise SystemExit("Install PyTorch before running this script.") from exc


def _require_transformers():
    try:
        from transformers import AutoProcessor, InstructBlipForConditionalGeneration

        return AutoProcessor, InstructBlipForConditionalGeneration
    except Exception as exc:
        raise SystemExit("Install transformers with InstructBLIP support.") from exc


def _try_apply_lora(args, model):
    if not args.use_lora:
        return model
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except Exception as exc:
        raise SystemExit("Install PEFT to use --use-lora: pip install peft") from exc

    target_modules = [item.strip() for item in args.lora_target_modules.split(",") if item.strip()]
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
        target_modules=target_modules,
    )
    model.language_model = get_peft_model(model.language_model, config)
    model.language_model.print_trainable_parameters()
    return model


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
class RunConfig:
    stage: str
    model: str
    train_variant: str
    train_task: str
    eval_task: str
    train_format: str
    eval_format: str
    train_target_format: str
    choice_target_format: str
    choice_prompt_style: str
    prompt_len: int
    teacher_ema: float
    align_weight: float
    train_prefixes: str
    train_lm: bool
    use_lora: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: str
    lr: float
    lora_lr: float
    prompt_lr: float
    blank_answer_instruction: str
    weight_decay: float
    dtype: str
    response_shuffle: bool


def normalize_text(text: object) -> str:
    return " ".join(str(text or "").lower().strip().split())


def strip_choice_prefix(choice: str) -> str:
    choice = choice.strip()
    for sep in (":", "."):
        if sep in choice:
            prefix, rest = choice.split(sep, 1)
            if prefix.strip().upper() in set(CHOICE_LABELS):
                return rest.strip()
    return choice


def clean_question_text(question: str) -> str:
    question = str(question or "").strip()
    question = re.split(r"\bChoices\s*:", question, maxsplit=1, flags=re.IGNORECASE)[0]
    question = re.split(r"\bAnswer\s*:", question, maxsplit=1, flags=re.IGNORECASE)[0]
    question = re.sub(r"^\s*Question\s*:\s*", "", question, flags=re.IGNORECASE).strip()
    question = re.sub(r"^\s*Fill\s+in\s+the\s+blank\s*:\s*", "", question, flags=re.IGNORECASE).strip()
    return question


def infer_answer_label(sample: Sample) -> str | None:
    if sample.answer_label:
        return sample.answer_label.strip().upper()
    if not sample.answer or not sample.choices:
        return None
    answer = normalize_text(sample.answer)
    for label, choice in zip(CHOICE_LABELS, sample.choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if answer == choice_text:
            return label
    for label, choice in zip(CHOICE_LABELS, sample.choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if choice_text and (choice_text in answer or answer in choice_text):
            return label
    return None


def infer_label_from_answer(answer: str | None, choices: list[str] | None) -> str | None:
    if not answer or not choices:
        return None
    label = extract_choice_label(answer)
    if label:
        return label
    answer_text = normalize_text(answer)
    for label, choice in zip(CHOICE_LABELS, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if answer_text == choice_text:
            return label
    for label, choice in zip(CHOICE_LABELS, choices):
        choice_text = normalize_text(strip_choice_prefix(choice))
        if choice_text and (choice_text in answer_text or answer_text in choice_text):
            return label
    return None


def load_jsonl(path: Path) -> list[Sample]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find data file: {path}")
    samples = []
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


def batch_iter(samples: Sequence[Sample], batch_size: int, seed: int, shuffle: bool = True):
    rng = random.Random(seed)
    items = list(samples)
    if shuffle:
        rng.shuffle(items)
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def freeze_all_params(model):
    for param in model.parameters():
        param.requires_grad = False


def freeze_module(module):
    module.eval()
    for param in module.parameters():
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


def load_matching_state_dict(module, state, label: str):
    if not state:
        print(f"[resume] no {label} state found", flush=True)
        return
    current = module.state_dict()
    filtered = {}
    skipped = []
    for name, tensor in state.items():
        if name in current and tuple(current[name].shape) == tuple(tensor.shape):
            filtered[name] = tensor
        else:
            skipped.append(name)
    missing, unexpected = module.load_state_dict(filtered, strict=False)
    print(
        f"[resume] loaded {label}: {len(filtered)} tensor(s), "
        f"skipped={len(skipped)}, missing={len(missing)}, unexpected={len(unexpected)}",
        flush=True,
    )


def build_choice_prompt(sample: Sample, prompt_style: str = "label") -> str:
    question = clean_question_text(str(sample.question or ""))
    if not sample.choices:
        question = str(sample.question or "").strip()
        if "option letter" in question.lower() or "respond with" in question.lower():
            return question
        return f"{question}\nRespond with the correct option letter only."

    lines = [f"Question: {question}", "Choices:"]
    for label, choice in zip(CHOICE_LABELS, sample.choices):
        lines.append(f"{label}. {strip_choice_prefix(choice)}")
    if prompt_style == "answer":
        lines.append("Respond with the answer text only.")
    else:
        lines.append("Respond with the correct option letter only.")
    lines.append("Answer:")
    return "\n".join(lines)


def build_blank_prompt(sample: Sample, answer_instruction: str = "Answer:") -> str:
    question = clean_question_text(sample.question or sample.blank_question or "")
    if not question:
        question = clean_question_text(sample.blank_question or sample.question or "")
    answer_instruction = str(answer_instruction or "Answer:").strip()
    return f"Question: {question}\n{answer_instruction}"


def build_vqa_prompt(
    sample: Sample,
    eval_format: str,
    choice_prompt_style: str = "label",
    blank_answer_instruction: str = "Answer:",
) -> str:
    if eval_format == "blank":
        return build_blank_prompt(sample, answer_instruction=blank_answer_instruction)
    if eval_format == "choice":
        return build_choice_prompt(sample, prompt_style=choice_prompt_style)
    raise ValueError(f"Unsupported eval_format: {eval_format}")


def build_prompt(
    sample: Sample,
    task: str,
    include_instruction: bool,
    caption_instruction: str,
    eval_format: str,
    choice_prompt_style: str = "label",
    blank_answer_instruction: str = "Answer:",
) -> str:
    if not include_instruction:
        return ""
    if task == "caption":
        return caption_instruction
    if task == "vqa":
        return build_vqa_prompt(
            sample,
            eval_format,
            choice_prompt_style=choice_prompt_style,
            blank_answer_instruction=blank_answer_instruction,
        )
    raise ValueError(f"Unsupported task: {task}")


def target_text(sample: Sample, task: str, target_format: str) -> str:
    if task == "caption":
        return str(sample.text or sample.answer or "")
    if target_format == "choice-label":
        return str(infer_answer_label(sample) or sample.answer or "")
    if target_format == "auto":
        return str(infer_answer_label(sample) or sample.answer or "")
    if target_format == "answer":
        label = extract_choice_label(sample.answer) if sample.answer else None
        if label is None and sample.answer_label:
            label = extract_choice_label(sample.answer_label)
        if label and sample.choices and label in CHOICE_LABELS:
            index = CHOICE_LABELS.index(label)
            if index < len(sample.choices):
                return strip_choice_prefix(sample.choices[index])
    return str(sample.answer or "")


def eval_target_text(sample: Sample, task: str, eval_format: str, choice_target_format: str) -> str:
    if task != "vqa":
        return target_text(sample, task, "answer")
    if eval_format == "choice":
        return target_text(sample, task, choice_target_format)
    return str(sample.answer or "")


def extract_choice_label(text: object) -> str | None:
    normalized = normalize_text(text).upper().replace("OPTION ", "")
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
    choice_prompt_style: str,
    blank_answer_instruction: str,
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
            sample,
            task,
            include_instruction=include_instruction,
            caption_instruction=caption_instruction,
            eval_format=eval_format,
            choice_prompt_style=choice_prompt_style,
            blank_answer_instruction=blank_answer_instruction,
        )
        for sample in batch
    ]
    targets = [target_text(sample, task, target_format) for sample in batch]
    if response_shuffle:
        targets = [shuffle_response(target, rng, shuffle_separator) for target in targets]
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
    inputs = {key: value.to(device) for key, value in inputs.items()}
    return inputs, labels.to(device)


def get_lm_embedding_layer(model):
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    return model.language_model.get_input_embeddings()


def get_qformer_word_embeddings_from_module(qformer):
    embeddings = getattr(qformer, "embeddings", None)
    if embeddings is not None and hasattr(embeddings, "word_embeddings"):
        return embeddings.word_embeddings
    return None


def get_qformer_word_embeddings(model):
    return get_qformer_word_embeddings_from_module(model.qformer)


class AdaptiveVisualPromptCreator:
    def __new__(cls, *args, **kwargs):
        torch = _require_torch()
        import torch.nn as nn

        class _Module(nn.Module):
            def __init__(
                self,
                vision_hidden: int,
                text_hidden: int,
                qformer_hidden: int,
                prompt_len: int,
                num_heads: int,
                dropout: float,
                use_question_condition: bool,
            ):
                super().__init__()
                self.prompt_len = prompt_len
                self.use_question_condition = use_question_condition
                self.visual_proj = nn.Linear(vision_hidden, qformer_hidden)
                self.text_proj = nn.Linear(text_hidden, qformer_hidden)
                self.prompt_tokens = nn.Parameter(torch.empty(prompt_len, qformer_hidden))
                self.null_text = nn.Parameter(torch.zeros(qformer_hidden))
                self.cross_attn = nn.MultiheadAttention(
                    qformer_hidden,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                )
                self.gate = nn.Sequential(
                    nn.Linear(qformer_hidden * 2, qformer_hidden),
                    nn.Sigmoid(),
                )
                self.norm = nn.LayerNorm(qformer_hidden)
                nn.init.normal_(self.prompt_tokens, mean=0.0, std=0.02)

            def forward(self, image_embeds, text_embeds=None, text_mask=None):
                visual = self.visual_proj(image_embeds)
                batch_size = visual.shape[0]
                if self.use_question_condition and text_embeds is not None:
                    text = self.text_proj(text_embeds)
                    if text_mask is not None:
                        mask = text_mask.to(dtype=text.dtype).unsqueeze(-1)
                        denom = mask.sum(dim=1).clamp_min(1.0)
                        condition = (text * mask).sum(dim=1) / denom
                    else:
                        condition = text.mean(dim=1)
                else:
                    condition = self.null_text.unsqueeze(0).expand(batch_size, -1)

                prompt = self.prompt_tokens.unsqueeze(0).expand(batch_size, -1, -1)
                prompt = prompt + condition.unsqueeze(1)
                attended, _ = self.cross_attn(prompt, visual, visual, need_weights=False)
                gate = self.gate(torch.cat([prompt, attended], dim=-1))
                return self.norm(prompt + gate * attended)

        return _Module(*args, **kwargs)


def build_prompt_creator(model, prompt_len: int, num_heads: int, dropout: float, use_question_condition: bool):
    qformer_hidden = int(model.query_tokens.shape[-1])
    vision_hidden = int(getattr(model.vision_model.config, "hidden_size", qformer_hidden))
    qformer_embeddings = get_qformer_word_embeddings(model)
    text_hidden = int(qformer_embeddings.embedding_dim if qformer_embeddings is not None else qformer_hidden)
    return AdaptiveVisualPromptCreator(
        vision_hidden=vision_hidden,
        text_hidden=text_hidden,
        qformer_hidden=qformer_hidden,
        prompt_len=prompt_len,
        num_heads=num_heads,
        dropout=dropout,
        use_question_condition=use_question_condition,
    )


def clone_teacher_branch(model, prompt_creator):
    teacher_prompt_creator = copy.deepcopy(prompt_creator)
    teacher_qformer = copy.deepcopy(model.qformer)
    teacher_projection = copy.deepcopy(model.language_projection)
    freeze_module(teacher_prompt_creator)
    freeze_module(teacher_qformer)
    freeze_module(teacher_projection)
    return teacher_prompt_creator, teacher_qformer, teacher_projection


def ema_update_module(torch, teacher, online, ema: float):
    with torch.no_grad():
        teacher_params = dict(teacher.named_parameters())
        online_params = dict(online.named_parameters())
        for name, teacher_param in teacher_params.items():
            online_param = online_params.get(name)
            if online_param is not None and tuple(teacher_param.shape) == tuple(online_param.shape):
                teacher_param.mul_(ema).add_(online_param.detach(), alpha=1.0 - ema)
        teacher_buffers = dict(teacher.named_buffers())
        online_buffers = dict(online.named_buffers())
        for name, teacher_buffer in teacher_buffers.items():
            online_buffer = online_buffers.get(name)
            if online_buffer is not None and tuple(teacher_buffer.shape) == tuple(online_buffer.shape):
                teacher_buffer.copy_(online_buffer.detach())


def update_teacher_branch(torch, model, prompt_creator, teacher_prompt_creator, teacher_qformer, teacher_projection, ema: float):
    ema_update_module(torch, teacher_prompt_creator, prompt_creator, ema)
    ema_update_module(torch, teacher_qformer, model.qformer, ema)
    ema_update_module(torch, teacher_projection, model.language_projection, ema)


def qformer_text_embeds(model, inputs, qformer=None):
    if "qformer_input_ids" not in inputs:
        return None, None
    qformer_embeddings = (
        get_qformer_word_embeddings_from_module(qformer)
        if qformer is not None
        else get_qformer_word_embeddings(model)
    )
    if qformer_embeddings is None:
        return None, None
    return qformer_embeddings(inputs["qformer_input_ids"]), inputs.get("qformer_attention_mask")


def run_qformer_branch(
    torch,
    model,
    inputs,
    image_embeds,
    image_attention_mask,
    prompt_creator=None,
    qformer=None,
    language_projection=None,
    use_adaptive_prompt: bool = True,
):
    qformer = qformer or model.qformer
    language_projection = language_projection or model.language_projection
    query_tokens = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
    qformer_query_embeds = query_tokens
    prompt_tokens = None
    if use_adaptive_prompt and prompt_creator is not None:
        text_embeds, text_mask = qformer_text_embeds(model, inputs, qformer=qformer)
        prompt_tokens = prompt_creator(image_embeds, text_embeds, text_mask)
        qformer_query_embeds = torch.cat([query_tokens, prompt_tokens], dim=1)

    query_attention_mask = torch.ones(
        qformer_query_embeds.size()[:-1],
        dtype=torch.long,
        device=qformer_query_embeds.device,
    )
    qformer_kwargs = {
        "query_embeds": qformer_query_embeds,
        "encoder_hidden_states": image_embeds,
        "encoder_attention_mask": image_attention_mask,
        "return_dict": True,
    }
    if "qformer_input_ids" in inputs:
        qformer_text_mask = inputs.get("qformer_attention_mask")
        if qformer_text_mask is None:
            qformer_text_mask = torch.ones_like(inputs["qformer_input_ids"])
        qformer_kwargs["input_ids"] = inputs["qformer_input_ids"]
        qformer_kwargs["attention_mask"] = torch.cat([query_attention_mask, qformer_text_mask], dim=1)
    else:
        qformer_kwargs["attention_mask"] = query_attention_mask

    qformer_outputs = qformer(**qformer_kwargs)
    qformer_prefix = qformer_outputs[0][:, : qformer_query_embeds.shape[1], :]
    lm_prefix = language_projection(qformer_prefix)
    return qformer_prefix, lm_prefix, prompt_tokens


def compute_lm_inputs(
    torch,
    model,
    inputs,
    prompt_creator=None,
    use_adaptive_prompt: bool = True,
    teacher_branch=None,
):
    pixel_values = inputs["pixel_values"]
    vision_outputs = model.vision_model(pixel_values=pixel_values, return_dict=True)
    image_embeds = vision_outputs[0]
    image_attention_mask = torch.ones(
        image_embeds.size()[:-1],
        dtype=torch.long,
        device=image_embeds.device,
    )

    online_qformer_prefix, online_lm_prefix, _ = run_qformer_branch(
        torch,
        model,
        inputs,
        image_embeds,
        image_attention_mask,
        prompt_creator=prompt_creator,
        use_adaptive_prompt=use_adaptive_prompt,
    )
    teacher_lm_prefix = None
    if teacher_branch is not None and use_adaptive_prompt:
        teacher_prompt_creator, teacher_qformer, teacher_projection = teacher_branch
        with torch.no_grad():
            _, teacher_lm_prefix, _ = run_qformer_branch(
                torch,
                model,
                inputs,
                image_embeds.detach(),
                image_attention_mask,
                prompt_creator=teacher_prompt_creator,
                qformer=teacher_qformer,
                language_projection=teacher_projection,
                use_adaptive_prompt=True,
            )

    prefix_mask = torch.ones(
        online_lm_prefix.size()[:-1],
        dtype=torch.long,
        device=online_lm_prefix.device,
    )
    text_embeds = get_lm_embedding_layer(model)(inputs["input_ids"])
    text_mask = inputs.get("attention_mask")
    if text_mask is None:
        text_mask = torch.ones(inputs["input_ids"].shape, dtype=torch.long, device=text_embeds.device)
    inputs_embeds = torch.cat([online_lm_prefix, text_embeds], dim=1)
    attention_mask = torch.cat([prefix_mask, text_mask], dim=1)
    prefix_len = online_lm_prefix.shape[1]
    return inputs_embeds, attention_mask, prefix_len, online_lm_prefix, teacher_lm_prefix


def proxy_alignment_loss(torch, online_lm_prefix, teacher_lm_prefix) -> object:
    if teacher_lm_prefix is None:
        return online_lm_prefix.new_tensor(0.0)
    import torch.nn.functional as F

    online = F.normalize(online_lm_prefix, dim=-1)
    teacher = F.normalize(teacher_lm_prefix.detach(), dim=-1)
    return 1.0 - F.cosine_similarity(online, teacher, dim=-1).mean()


def forward_model(
    torch,
    model,
    inputs,
    labels,
    prompt_creator=None,
    use_adaptive_prompt: bool = True,
    teacher_branch=None,
    align_weight: float = 0.0,
):
    inputs_embeds, attention_mask, prefix_len, online_prefix, teacher_prefix = compute_lm_inputs(
        torch,
        model,
        inputs,
        prompt_creator=prompt_creator,
        use_adaptive_prompt=use_adaptive_prompt,
        teacher_branch=teacher_branch,
    )
    lm_labels = labels
    if getattr(model.config, "use_decoder_only_language_model", False):
        ignore = torch.full(
            (labels.shape[0], prefix_len),
            -100,
            dtype=labels.dtype,
            device=labels.device,
        )
        lm_labels = torch.cat([ignore, labels], dim=1)
    outputs = model.language_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=lm_labels,
        return_dict=True,
    )
    align_loss = proxy_alignment_loss(torch, online_prefix, teacher_prefix)
    total_loss = outputs.loss + align_weight * align_loss
    return outputs, total_loss, align_loss


def generate_model(torch, model, tokenizer, inputs, max_new_tokens: int, prompt_creator=None, use_adaptive_prompt: bool = True) -> str:
    inputs_embeds, attention_mask, _, _, _ = compute_lm_inputs(
        torch,
        model,
        inputs,
        prompt_creator=prompt_creator,
        use_adaptive_prompt=use_adaptive_prompt,
        teacher_branch=None,
    )
    output_ids = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def bleu_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[\.\-][a-z0-9]+)*", normalize_text(text))


def clean_generated_answer(text: object) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^(answer|prediction|pred)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^the\s+(answer|prediction)\s+is\s+", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^it\s+is\s+", "", text, flags=re.IGNORECASE).strip()
    for separator in ("\n", "\r", ";"):
        if separator in text:
            text = text.split(separator, 1)[0].strip()
    return text.strip(" \t\"'")


def normalize_answer_text(text: object) -> str:
    text = clean_generated_answer(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(0, len(tokens) - n + 1))


def cumulative_bleu(rows, max_order: int) -> float:
    matches_by_order = [0] * max_order
    possible_by_order = [0] * max_order
    ref_len = 0
    pred_len = 0
    for row in rows:
        reference = bleu_tokenize(row.get("target", ""))
        prediction = bleu_tokenize(row.get("cleaned_prediction", row.get("prediction", "")))
        if not reference:
            continue
        ref_len += len(reference)
        pred_len += len(prediction)
        for order in range(1, max_order + 1):
            overlap = ngram_counts(prediction, order) & ngram_counts(reference, order)
            matches_by_order[order - 1] += sum(overlap.values())
            possible_by_order[order - 1] += max(0, len(prediction) - order + 1)
    if pred_len == 0 or ref_len == 0:
        return 0.0
    precisions = []
    smooth = 1.0
    for matches, possible in zip(matches_by_order, possible_by_order):
        if possible == 0:
            continue
        if matches:
            precisions.append(matches / possible)
        else:
            smooth *= 2.0
            precisions.append(1.0 / (smooth * possible))
    if not precisions:
        return 0.0
    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - ref_len / pred_len)
    return bp * math.exp(sum(math.log(p) for p in precisions) / len(precisions))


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


def closest_choice_label_paper(prediction: str, choices: list[str] | None) -> str | None:
    if not prediction or not choices:
        return None
    prediction_text = normalize_answer_text(prediction)
    best_label = None
    best_score = -1.0
    for label, choice in zip(CHOICE_LABELS, choices):
        choice_text = normalize_answer_text(strip_choice_prefix(choice))
        score = SequenceMatcher(None, prediction_text, choice_text).ratio()
        if score > best_score:
            best_score = score
            best_label = label
    return best_label


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l_score(target: object, prediction: object) -> float:
    target_tokens = bleu_tokenize(target)
    pred_tokens = bleu_tokenize(prediction)
    if not target_tokens or not pred_tokens:
        return 0.0
    lcs = lcs_length(target_tokens, pred_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(target_tokens)
    beta = precision / (recall + 1e-12)
    return ((1 + beta * beta) * precision * recall) / (recall + beta * beta * precision + 1e-12)


def summarize_caption_rows(rows):
    lengths = [
        len(str(row.get("cleaned_prediction", row.get("prediction", ""))).split())
        for row in rows
        if row.get("prediction") or row.get("cleaned_prediction")
    ]
    f1_scores = [
        token_f1(row.get("target", ""), row.get("cleaned_prediction", row.get("prediction", "")))
        for row in rows
        if row.get("target")
    ]
    rouge_scores = [
        rouge_l_score(row.get("target", ""), row.get("cleaned_prediction", row.get("prediction", "")))
        for row in rows
        if row.get("target")
    ]
    return {
        "num_samples": len(rows),
        "avg_prediction_words": sum(lengths) / max(1, len(lengths)),
        "bleu1": cumulative_bleu(rows, 1),
        "bleu2": cumulative_bleu(rows, 2),
        "bleu3": cumulative_bleu(rows, 3),
        "bleu4": cumulative_bleu(rows, 4),
        "rouge_l": sum(rouge_scores) / max(1, len(rouge_scores)),
        "token_f1": sum(f1_scores) / max(1, len(f1_scores)),
    }


def summarize_rows(rows):
    lengths = [
        len(str(row.get("cleaned_prediction", row.get("prediction", ""))).split())
        for row in rows
        if row.get("prediction") or row.get("cleaned_prediction")
    ]
    correct = 0
    total = 0
    raw_exact = 0
    normalized_exact = 0
    contains_match = 0
    f1_scores = []
    rouge_scores = []
    choice_match_correct = 0
    choice_match_total = 0
    paper_choice_correct = 0
    paper_choice_total = 0
    for row in rows:
        if row.get("eval_format") == "caption":
            return summarize_caption_rows(rows)
        row_choice_prompt_style = row.get("choice_prompt_style")
        target_raw = str(row.get("target", "") or "")
        prediction_raw = str(row.get("prediction", "") or "")
        cleaned_prediction = row.get("cleaned_prediction")
        if cleaned_prediction is None:
            cleaned_prediction = clean_generated_answer(prediction_raw)
            row["cleaned_prediction"] = cleaned_prediction
        if row.get("eval_format") == "blank":
            target = normalize_answer_text(target_raw)
            prediction = normalize_answer_text(cleaned_prediction)
        else:
            target = normalize_text(target_raw)
            prediction = normalize_text(cleaned_prediction)
        if not target:
            continue
        total += 1
        if row.get("eval_format") == "choice":
            pred_label = extract_choice_label(prediction_raw)
            target_label = extract_choice_label(target_raw) or target_raw.strip().upper()
            is_correct = pred_label is not None and pred_label == target_label
            row["strict_choice_label_prediction"] = pred_label
            if row_choice_prompt_style == "answer":
                paper_pred_label = closest_choice_label_paper(prediction_raw, row.get("choices"))
                paper_target_label = row.get("answer_label") or infer_label_from_answer(target_raw, row.get("choices"))
                row["paper_choice_prediction"] = paper_pred_label
                row["paper_choice_target"] = paper_target_label
            else:
                paper_pred_label = None
                paper_target_label = None
            if row_choice_prompt_style == "answer" and paper_target_label is not None:
                paper_choice_total += 1
                paper_choice_correct += int(paper_pred_label is not None and paper_pred_label == paper_target_label)
        else:
            raw_exact += int(target_raw.strip() == prediction_raw.strip())
            normalized_exact += int(target == prediction)
            contains_match += int(bool(target and prediction and (target in prediction or prediction in target)))
            is_correct = target == prediction
            f1_scores.append(token_f1(target_raw, cleaned_prediction))
            rouge_scores.append(rouge_l_score(target_raw, cleaned_prediction))
            choices = row.get("choices")
            target_label = row.get("answer_label") or infer_label_from_answer(target_raw, choices)
            pred_label = closest_choice_label(cleaned_prediction, choices)
            paper_pred_label = closest_choice_label_paper(cleaned_prediction, choices)
            row["choice_matched_prediction"] = pred_label
            row["paper_choice_prediction"] = paper_pred_label
            row["choice_matched_target"] = target_label
            if target_label is not None:
                choice_match_total += 1
                choice_match_correct += int(pred_label is not None and pred_label == target_label)
            if target_label is not None:
                paper_choice_total += 1
                paper_choice_correct += int(paper_pred_label is not None and paper_pred_label == target_label)
        correct += int(is_correct)
    summary = {
        "num_samples": len(rows),
        "avg_prediction_words": sum(lengths) / max(1, len(lengths)),
        "exact_match": correct / total if total else None,
    }
    if rows and rows[0].get("eval_format") == "choice":
        prompt_style = rows[0].get("choice_prompt_style")
        summary.update(
            {
                "strict_choice_label_acc": correct / total if total else None,
                "paper_choice_acc": (
                    paper_choice_correct / paper_choice_total
                    if prompt_style == "answer" and paper_choice_total
                    else None
                ),
                "paper_choice_samples": paper_choice_total if prompt_style == "answer" else 0,
            }
        )
    if rows and rows[0].get("eval_format") == "blank":
        choice_acc = choice_match_correct / choice_match_total if choice_match_total else None
        paper_choice_acc = paper_choice_correct / paper_choice_total if paper_choice_total else None
        summary.update(
            {
                "raw_exact_match": raw_exact / total if total else None,
                "normalized_exact_match": normalized_exact / total if total else None,
                "contains_match": contains_match / total if total else None,
                "pmc_vqa_acc": choice_acc if choice_acc is not None else (normalized_exact / total if total else None),
                "blank_acc": choice_acc if choice_acc is not None else (normalized_exact / total if total else None),
                "bleu": cumulative_bleu(rows, 4),
                "bleu1": cumulative_bleu(rows, 1),
                "bleu2": cumulative_bleu(rows, 2),
                "bleu3": cumulative_bleu(rows, 3),
                "bleu4": cumulative_bleu(rows, 4),
                "token_f1": sum(f1_scores) / max(1, len(f1_scores)),
                "rouge_l": sum(rouge_scores) / max(1, len(rouge_scores)),
                "choice_match_acc": choice_acc,
                "choice_match_samples": choice_match_total,
                "paper_choice_acc": paper_choice_acc,
                "paper_choice_samples": paper_choice_total,
            }
        )
    return summary


def build_amp(torch, device, dtype):
    use_amp = device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}
    use_scaler = use_amp and dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    return use_amp, use_scaler, scaler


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


def build_optimizer_param_groups(
    named_model_params,
    prompt_creator,
    lr: float,
    lora_lr: float,
    prompt_lr: float,
    weight_decay: float,
):
    groups = []
    base_params = []
    lora_params = []
    for name, param in named_model_params:
        if not param.requires_grad:
            continue
        if "lora_" in name.lower():
            lora_params.append(param)
        else:
            base_params.append(param)
    if base_params:
        groups.append({"params": base_params, "lr": lr, "weight_decay": weight_decay})
    if lora_params:
        groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": 0.0})
    if prompt_creator is not None:
        groups.append({"params": list(prompt_creator.parameters()), "lr": prompt_lr, "weight_decay": 0.0})
    return groups


def count_parameters(params: Iterable) -> int:
    return sum(int(param.numel()) for param in params)


def save_checkpoint(torch, path: Path, model, prompt_creator, teacher_branch, optimizer, epoch: int, config: RunConfig, losses, align_losses):
    path.parent.mkdir(parents=True, exist_ok=True)
    teacher_prompt_creator, teacher_qformer, teacher_projection = teacher_branch if teacher_branch is not None else (None, None, None)
    payload = {
        "epoch": epoch,
        "trainable_model_state": trainable_state_dict(model),
        "prompt_creator_state": prompt_creator.state_dict() if prompt_creator is not None else None,
        "teacher_prompt_creator_state": teacher_prompt_creator.state_dict() if teacher_prompt_creator is not None else None,
        "teacher_qformer_state": teacher_qformer.state_dict() if teacher_qformer is not None else None,
        "teacher_projection_state": teacher_projection.state_dict() if teacher_projection is not None else None,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "config": asdict(config),
        "losses": list(losses),
        "align_losses": list(align_losses),
    }
    torch.save(payload, path)


def validate_samples(samples: Sequence[Sample], train_task: str):
    if train_task == "caption":
        missing = sum(1 for sample in samples if not str(sample.text or "").strip())
        if missing:
            raise SystemExit(f"Caption training requires text/caption/description; missing {missing}/{len(samples)}")


def metric_for_selection(
    summary: dict,
    train_task: str,
    eval_format: str,
    select_metric: str,
    choice_prompt_style: str,
) -> tuple[float | None, bool]:
    if not summary:
        return None, True
    if select_metric == "auto":
        select_metric = infer_auto_select_metric(train_task, eval_format, choice_prompt_style)
    minimize = select_metric in {"val_loss", "loss"}
    value = summary.get(select_metric)
    if value is None and select_metric == "strict_choice_label_acc":
        value = summary.get("exact_match")
    if value is None and select_metric == "pmc_vqa_acc":
        value = summary.get("blank_acc") or summary.get("exact_match")
    return value, minimize


def infer_auto_select_metric(train_task: str, eval_format: str, choice_prompt_style: str) -> str:
    if train_task == "caption" or eval_format == "caption":
        return "val_loss"
    if eval_format == "choice":
        return "paper_choice_acc" if choice_prompt_style == "answer" else "strict_choice_label_acc"
    return "pmc_vqa_acc"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Salesforce/instructblip-flan-t5-xl")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--test-jsonl", type=Path, required=True)
    parser.add_argument("--stage", choices=["stage1-caption", "stage2-vqa", "stage3-downstream"], default="stage2-vqa")
    parser.add_argument("--train-task", choices=["caption", "vqa"], default=None)
    parser.add_argument("--eval-task", choices=["caption", "vqa"], default="vqa")
    parser.add_argument("--eval-format", choices=["blank", "choice", "both", "caption"], default="choice")
    parser.add_argument("--train-format", choices=["blank", "choice"], default="blank")
    parser.add_argument("--train-target-format", choices=["answer", "choice-label", "auto"], default="answer")
    parser.add_argument("--choice-target-format", choices=["answer", "choice-label", "auto"], default="choice-label")
    parser.add_argument(
        "--choice-prompt-style",
        choices=["label", "answer"],
        default="label",
        help="label asks for A/B/C/D; answer asks for answer text then maps it with SequenceMatcher.",
    )
    parser.add_argument("--train-with-instruction", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--caption-instruction", type=str, default="Describe the medical image.")
    parser.add_argument(
        "--train-variant",
        choices=["qformer-only", "adaptive-prompt", "proxy-guided"],
        default="proxy-guided",
    )
    parser.add_argument("--train-prefixes", type=str, default="qformer,language_projection")
    parser.add_argument("--train-lm", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", type=str, default="q,v")
    parser.add_argument(
        "--lora-lr",
        type=float,
        default=None,
        help="Learning rate for LoRA weights. Defaults to --lr for backward compatibility.",
    )
    parser.add_argument("--prompt-len", type=int, default=8)
    parser.add_argument("--prompt-heads", type=int, default=8)
    parser.add_argument("--prompt-dropout", type=float, default=0.0)
    parser.add_argument("--no-question-condition", action="store_true")
    parser.add_argument("--teacher-ema", type=float, default=0.999)
    parser.add_argument("--align-weight", type=float, default=0.1)
    parser.add_argument("--eval-with-adaptive-prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--prompt-lr", type=float, default=1e-4)
    parser.add_argument(
        "--blank-answer-instruction",
        type=str,
        default="Answer:",
        help=(
            "Final line of a Blank prompt. For concise generation, use "
            "'Answer using one concise medical term or phrase:'."
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument(
        "--select-metric",
        type=str,
        default="auto",
        help=(
            "Validation metric for best checkpoint. auto uses val_loss for caption, "
            "strict_choice_label_acc for label-choice, paper_choice_acc for answer-choice, "
            "and pmc_vqa_acc for blank."
        ),
    )
    parser.add_argument("--max-answer-len", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--response-shuffle", action="store_true")
    parser.add_argument("--shuffle-separator", type=str, default=",")
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Load a checkpoint from this script, e.g. Stage 1 -> Stage 2.",
    )
    parser.add_argument(
        "--resume-optimizer",
        action="store_true",
        help="Also resume optimizer state. Usually leave this off when switching stages.",
    )
    parser.add_argument("--mode", choices=["baseline", "train", "both"], default="train")
    parser.add_argument("--output", type=Path, default=Path("runs/proxy_guided_adaptive_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/proxy_guided_adaptive"))
    args = parser.parse_args()

    if args.lora_lr is None:
        args.lora_lr = args.lr

    if args.train_task is None:
        args.train_task = "caption" if args.stage == "stage1-caption" else "vqa"
    if args.train_with_instruction is None:
        args.train_with_instruction = args.train_task == "vqa"
    if args.stage == "stage1-caption":
        args.eval_task = "caption"
        args.eval_format = "caption"
        if args.max_new_tokens == 16:
            args.max_new_tokens = 64
    if args.train_format == "choice" or args.eval_format == "choice":
        if args.choice_prompt_style == "label":
            args.train_target_format = "choice-label"
            args.choice_target_format = "choice-label"
            if args.max_new_tokens == 16:
                args.max_new_tokens = 4
        else:
            args.train_target_format = "answer"
            args.choice_target_format = "answer"

    random.seed(args.seed)
    torch = _require_torch()
    torch.manual_seed(args.seed)
    AutoProcessor, InstructBlipForConditionalGeneration = _require_transformers()

    train_samples = load_jsonl(args.train_jsonl)
    val_samples = load_jsonl(args.val_jsonl) if args.val_jsonl is not None else None
    test_samples = load_jsonl(args.test_jsonl)
    if args.limit is not None:
        train_samples = train_samples[: args.limit]
    if val_samples is not None and args.val_limit is not None:
        val_samples = val_samples[: args.val_limit]
    if args.eval_limit is not None:
        test_samples = test_samples[: args.eval_limit]
    if args.mode in {"train", "both"}:
        validate_samples(train_samples, args.train_task)
        if val_samples is not None:
            validate_samples(val_samples, args.train_task)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_name = args.dtype
    if dtype_name == "auto":
        dtype_name = "bfloat16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else (
            "float16" if device.type == "cuda" else "float32"
        )
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_name]
    use_amp, use_scaler, scaler = build_amp(torch, device, dtype)

    processor = AutoProcessor.from_pretrained(args.model)
    model = InstructBlipForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype)
    model.to(device)
    model = _try_apply_lora(args, model)

    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    use_adaptive_prompt = args.train_variant in {"adaptive-prompt", "proxy-guided"}
    use_teacher = args.train_variant == "proxy-guided"
    prompt_creator = None
    teacher_branch = None
    if use_adaptive_prompt:
        prompt_creator = build_prompt_creator(
            model,
            prompt_len=args.prompt_len,
            num_heads=args.prompt_heads,
            dropout=args.prompt_dropout,
            use_question_condition=not args.no_question_condition,
        ).to(device=device, dtype=dtype)
    if use_teacher:
        teacher_branch = clone_teacher_branch(model, prompt_creator)
        teacher_branch = tuple(module.to(device=device, dtype=dtype) for module in teacher_branch)

    resume_checkpoint = None
    resume_epoch = 0
    if args.resume_from is not None:
        if not args.resume_from.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")
        resume_checkpoint = torch.load(args.resume_from, map_location="cpu")
        resume_epoch = int(resume_checkpoint.get("epoch", 0) or 0)
        resume_config = resume_checkpoint.get("config") or {}
        resume_variant = resume_config.get("train_variant")
        if args.train_variant == "adaptive-prompt" and resume_variant == "proxy-guided":
            print(
                "[resume][warning] adaptive-prompt is loading a proxy-guided checkpoint. "
                "Momentum is disabled for this stage, but this is not an end-to-end "
                "no-momentum ablation.",
                flush=True,
            )
        load_matching_state_dict(
            model,
            resume_checkpoint.get("trainable_model_state"),
            "trainable model",
        )
        if prompt_creator is not None:
            load_matching_state_dict(
                prompt_creator,
                resume_checkpoint.get("prompt_creator_state"),
                "prompt creator",
            )
        if teacher_branch is not None:
            teacher_prompt_creator, teacher_qformer, teacher_projection = teacher_branch
            load_matching_state_dict(
                teacher_prompt_creator,
                resume_checkpoint.get("teacher_prompt_creator_state"),
                "teacher prompt creator",
            )
            load_matching_state_dict(
                teacher_qformer,
                resume_checkpoint.get("teacher_qformer_state"),
                "teacher qformer",
            )
            load_matching_state_dict(
                teacher_projection,
                resume_checkpoint.get("teacher_projection_state"),
                "teacher projection",
            )
        print(f"[resume] loaded checkpoint {args.resume_from} epoch={resume_epoch}", flush=True)

    eval_formats = ["blank", "choice"] if args.eval_format == "both" else [args.eval_format]

    def eval_generations(
        samples: Sequence[Sample],
        use_prompt: bool,
        eval_task: str | None = None,
        formats: list[str] | None = None,
        desc_prefix: str = "eval",
    ):
        from PIL import Image
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = lambda x, **_: x

        eval_task = eval_task or args.eval_task
        formats = formats or eval_formats
        include_instruction = args.train_with_instruction if eval_task == "caption" else True
        model.eval()
        if prompt_creator is not None:
            prompt_creator.eval()
        by_format = {}
        with torch.no_grad():
            for eval_format in formats:
                rows = []
                for sample in tqdm(samples, desc=f"{desc_prefix}-{eval_format}", dynamic_ncols=True):
                    with Image.open(sample.image) as image:
                        image = image.convert("RGB").copy()
                    prompt = build_prompt(
                        sample,
                        eval_task,
                        include_instruction=include_instruction,
                        caption_instruction=args.caption_instruction,
                        eval_format=eval_format,
                        choice_prompt_style=args.choice_prompt_style,
                        blank_answer_instruction=args.blank_answer_instruction,
                    )
                    inputs = processor(images=image, text=prompt, return_tensors="pt")
                    inputs = {key: value.to(device) for key, value in inputs.items()}
                    with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                        prediction = generate_model(
                            torch,
                            model,
                            tokenizer,
                            inputs,
                            max_new_tokens=args.max_new_tokens,
                            prompt_creator=prompt_creator if use_prompt else None,
                            use_adaptive_prompt=use_prompt,
                        )
                    rows.append(
                        {
                            "image": sample.image,
                            "question": sample.question,
                            "eval_format": eval_format,
                            "choice_prompt_style": args.choice_prompt_style if eval_format == "choice" else None,
                            "prompt": prompt,
                            "target": eval_target_text(sample, eval_task, eval_format, args.choice_target_format),
                            "prediction": prediction,
                            "cleaned_prediction": (
                                clean_generated_answer(prediction)
                                if eval_format in {"blank", "caption"}
                                else prediction
                            ),
                            "choices": sample.choices,
                            "answer_label": infer_answer_label(sample),
                        }
                    )
                by_format[eval_format] = rows
        return by_format

    def eval_loss(samples: Sequence[Sample], eval_task: str, eval_format: str) -> float | None:
        if not samples:
            return None
        model.eval()
        if prompt_creator is not None:
            prompt_creator.eval()
        total_loss = 0.0
        total_batches = 0
        rng = random.Random(args.seed)
        with torch.no_grad():
            for batch in batch_iter(samples, args.batch_size, args.seed, shuffle=False):
                enc, labels = make_batch(
                    processor,
                    tokenizer,
                    batch,
                    eval_task,
                    include_instruction=args.train_with_instruction if eval_task == args.train_task else True,
                    caption_instruction=args.caption_instruction,
                    eval_format=eval_format,
                    choice_prompt_style=args.choice_prompt_style,
                    blank_answer_instruction=args.blank_answer_instruction,
                    target_format=args.train_target_format if eval_task == args.train_task else "answer",
                    max_answer_len=args.max_answer_len,
                    response_shuffle=False,
                    shuffle_separator=args.shuffle_separator,
                    rng=rng,
                )
                enc, labels = move_to_device(enc, labels, device)
                with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                    outputs, loss, _ = forward_model(
                        torch,
                        model,
                        enc,
                        labels,
                        prompt_creator=prompt_creator,
                        use_adaptive_prompt=use_adaptive_prompt,
                        teacher_branch=None,
                        align_weight=0.0,
                    )
                if torch.isfinite(outputs.loss):
                    total_loss += float(outputs.loss.item())
                    total_batches += 1
        return total_loss / total_batches if total_batches else None

    baseline_by_format = None
    if args.mode in {"baseline", "both"}:
        baseline_by_format = eval_generations(test_samples, use_prompt=False, desc_prefix="baseline")

    config = RunConfig(
        stage=args.stage,
        model=args.model,
        train_variant=args.train_variant,
        train_task=args.train_task,
        eval_task=args.eval_task,
        train_format=args.train_format,
        eval_format=args.eval_format,
        train_target_format=args.train_target_format,
        choice_target_format=args.choice_target_format,
        choice_prompt_style=args.choice_prompt_style,
        prompt_len=args.prompt_len,
        teacher_ema=args.teacher_ema,
        align_weight=args.align_weight,
        train_prefixes=args.train_prefixes,
        train_lm=args.train_lm,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
        lr=args.lr,
        lora_lr=args.lora_lr,
        prompt_lr=args.prompt_lr,
        blank_answer_instruction=args.blank_answer_instruction,
        weight_decay=args.weight_decay,
        dtype=dtype_name,
        response_shuffle=args.response_shuffle,
    )

    losses = list(resume_checkpoint.get("losses", []) if (resume_checkpoint and args.resume_optimizer) else [])
    align_losses = list(
        resume_checkpoint.get("align_losses", [])
        if (resume_checkpoint and args.resume_optimizer)
        else []
    )
    tuned_by_format = None
    val_history = []
    best_checkpoint = None
    best_metric_value = None
    best_metric_name = None
    if args.mode in {"train", "both"}:
        freeze_all_params(model)
        train_params = []
        if args.train_variant in {"qformer-only", "adaptive-prompt", "proxy-guided"}:
            train_patterns = [item.strip() for item in args.train_prefixes.split(",") if item.strip()]
            unfreeze_by_name(model, train_patterns)
            if args.train_lm:
                unfreeze_by_name(model, ["language_model", "lm_head"])
        if args.use_lora:
            unfreeze_by_name(model, ["lora_"])
        train_params.extend([param for param in model.parameters() if param.requires_grad])
        if prompt_creator is not None:
            train_params.extend(list(prompt_creator.parameters()))
        if not train_params:
            raise SystemExit("No trainable parameters selected.")

        named_model_train_params = [
            (name, param) for name, param in model.named_parameters() if param.requires_grad
        ]
        model_train_params = [param for _, param in named_model_train_params]
        lora_train_params = [
            param for name, param in named_model_train_params if "lora_" in name.lower()
        ]
        base_train_params = [
            param for name, param in named_model_train_params if "lora_" not in name.lower()
        ]
        print(
            "[trainable] "
            f"model_base={count_parameters(base_train_params):,} "
            f"lora={count_parameters(lora_train_params):,} "
            f"prompt_creator={count_parameters(prompt_creator.parameters()) if prompt_creator is not None else 0:,} "
            f"total={count_parameters(train_params):,} "
            f"lr={args.lr:g} lora_lr={args.lora_lr:g} prompt_lr={args.prompt_lr:g}",
            flush=True,
        )
        optimizer = torch.optim.AdamW(
            build_optimizer_param_groups(
                named_model_train_params,
                prompt_creator,
                lr=args.lr,
                lora_lr=args.lora_lr,
                prompt_lr=args.prompt_lr,
                weight_decay=args.weight_decay,
            )
        )
        if args.resume_optimizer and resume_checkpoint is not None and resume_checkpoint.get("optimizer_state") is not None:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if hasattr(value, "to"):
                        state[key] = value.to(device)
            print("[resume] loaded optimizer state", flush=True)

        start_epoch = resume_epoch + 1 if args.resume_optimizer else 1
        if start_epoch > args.epochs:
            print(
                f"[resume] checkpoint epoch={resume_epoch} already reached --epochs {args.epochs}; "
                "skipping training and running evaluation.",
                flush=True,
            )
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            if prompt_creator is not None:
                prompt_creator.train()
            rng = random.Random(args.seed + epoch)
            for step, batch in enumerate(batch_iter(train_samples, args.batch_size, args.seed + epoch), start=1):
                enc, labels = make_batch(
                    processor,
                    tokenizer,
                    batch,
                    args.train_task,
                    include_instruction=args.train_with_instruction,
                    caption_instruction=args.caption_instruction,
                    eval_format=args.train_format,
                    choice_prompt_style=args.choice_prompt_style,
                    blank_answer_instruction=args.blank_answer_instruction,
                    target_format=args.train_target_format,
                    max_answer_len=args.max_answer_len,
                    response_shuffle=args.response_shuffle,
                    shuffle_separator=args.shuffle_separator,
                    rng=rng,
                )
                enc, labels = move_to_device(enc, labels, device)
                with torch.autocast(device_type="cuda", dtype=dtype) if use_amp else nullcontext():
                    outputs, loss, align_loss = forward_model(
                        torch,
                        model,
                        enc,
                        labels,
                        prompt_creator=prompt_creator,
                        use_adaptive_prompt=use_adaptive_prompt,
                        teacher_branch=teacher_branch if use_teacher else None,
                        align_weight=args.align_weight if use_teacher else 0.0,
                    )
                if not torch.isfinite(loss):
                    print(f"[train] non-finite loss epoch={epoch} step={step}, skipping", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.zero_grad(set_to_none=True)
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                stepped = optimizer_step(torch, optimizer, scaler, use_scaler, train_params, args.grad_clip_norm)
                if stepped and use_teacher:
                    update_teacher_branch(
                        torch,
                        model,
                        prompt_creator,
                        teacher_branch[0],
                        teacher_branch[1],
                        teacher_branch[2],
                        args.teacher_ema,
                    )
                losses.append(float(outputs.loss.item()))
                align_losses.append(float(align_loss.item()))
                print(
                    f"epoch={epoch} step={step} gen_loss={outputs.loss.item():.4f} "
                    f"align_loss={align_loss.item():.4f} total_loss={loss.item():.4f}",
                    flush=True,
                )

            save_checkpoint(
                torch,
                args.output_dir / f"{args.train_variant}_epoch{epoch:03d}.pt",
                model,
                prompt_creator,
                teacher_branch,
                optimizer,
                epoch,
                config,
                losses,
                align_losses,
            )
            save_checkpoint(
                torch,
                args.output_dir / f"{args.train_variant}_latest.pt",
                model,
                prompt_creator,
                teacher_branch,
                optimizer,
                epoch,
                config,
                losses,
                align_losses,
            )
            if val_samples is not None:
                if args.train_task == "caption":
                    val_formats = ["caption"]
                    val_eval_task = "caption"
                    val_format_for_loss = "blank"
                else:
                    val_formats = [args.eval_format] if args.eval_format != "both" else ["blank", "choice"]
                    val_eval_task = args.eval_task
                    val_format_for_loss = args.train_format
                val_loss_value = eval_loss(val_samples, args.train_task, val_format_for_loss)
                val_rows_by_format = eval_generations(
                    val_samples,
                    use_prompt=args.eval_with_adaptive_prompt and use_adaptive_prompt,
                    eval_task=val_eval_task,
                    formats=val_formats,
                    desc_prefix=f"val-epoch{epoch}",
                )
                val_summary = {fmt: summarize_rows(rows) for fmt, rows in val_rows_by_format.items()}
                primary_fmt = val_formats[0]
                val_summary[primary_fmt]["val_loss"] = val_loss_value
                metric_value, minimize = metric_for_selection(
                    val_summary[primary_fmt],
                    args.train_task,
                    primary_fmt,
                    args.select_metric,
                    args.choice_prompt_style,
                )
                metric_name = args.select_metric
                if metric_name == "auto":
                    metric_name = infer_auto_select_metric(
                        args.train_task,
                        primary_fmt,
                        args.choice_prompt_style,
                    )
                val_history.append(
                    {
                        "epoch": epoch,
                        "summary": val_summary,
                        "select_metric": metric_name,
                        "select_metric_value": metric_value,
                    }
                )
                print(f"[val] epoch={epoch} {metric_name}={metric_value}", flush=True)
                is_best = metric_value is not None and (
                    best_metric_value is None
                    or (metric_value < best_metric_value if minimize else metric_value > best_metric_value)
                )
                if is_best:
                    best_metric_value = metric_value
                    best_metric_name = metric_name
                    best_checkpoint = args.output_dir / f"{args.train_variant}_best.pt"
                    save_checkpoint(
                        torch,
                        best_checkpoint,
                        model,
                        prompt_creator,
                        teacher_branch,
                        optimizer,
                        epoch,
                        config,
                        losses,
                        align_losses,
                    )
                    print(f"[val] saved best checkpoint: {best_checkpoint}", flush=True)

        print(f"[eval] use adaptive prompt: {args.eval_with_adaptive_prompt and use_adaptive_prompt}", flush=True)
        if best_checkpoint is not None and best_checkpoint.exists():
            best_state = torch.load(best_checkpoint, map_location="cpu")
            load_matching_state_dict(model, best_state.get("trainable_model_state"), "best trainable model")
            if prompt_creator is not None:
                load_matching_state_dict(prompt_creator, best_state.get("prompt_creator_state"), "best prompt creator")
            if teacher_branch is not None:
                teacher_prompt_creator, teacher_qformer, teacher_projection = teacher_branch
                load_matching_state_dict(
                    teacher_prompt_creator,
                    best_state.get("teacher_prompt_creator_state"),
                    "best teacher prompt creator",
                )
                load_matching_state_dict(
                    teacher_qformer,
                    best_state.get("teacher_qformer_state"),
                    "best teacher qformer",
                )
                load_matching_state_dict(
                    teacher_projection,
                    best_state.get("teacher_projection_state"),
                    "best teacher projection",
                )
            print(f"[test] loaded best checkpoint before final test: {best_checkpoint}", flush=True)
        tuned_by_format = eval_generations(
            test_samples,
            use_prompt=args.eval_with_adaptive_prompt and use_adaptive_prompt,
            desc_prefix="test",
        )

    result = {
        "train_size": len(train_samples),
        "test_size": len(test_samples),
        "config": asdict(config),
        "loss_mean": sum(losses) / max(1, len(losses)) if losses else None,
        "loss_last": losses[-1] if losses else None,
        "align_loss_mean": sum(align_losses) / max(1, len(align_losses)) if align_losses else None,
        "align_loss_last": align_losses[-1] if align_losses else None,
        "val_history": val_history,
        "best_checkpoint": str(best_checkpoint) if best_checkpoint is not None else None,
        "best_metric_name": best_metric_name,
        "best_metric_value": best_metric_value,
        "baseline_summary": {fmt: summarize_rows(rows) for fmt, rows in baseline_by_format.items()} if baseline_by_format else None,
        "baseline": baseline_by_format,
        "tuned_summary": {fmt: summarize_rows(rows) for fmt, rows in tuned_by_format.items()} if tuned_by_format else None,
        "tuned": tuned_by_format,
        "model": args.model,
        "mode": args.mode,
        "eval_with_adaptive_prompt": args.eval_with_adaptive_prompt and use_adaptive_prompt if tuned_by_format else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
