<img width="1402" height="1122" alt="ảnh" src="https://github.com/user-attachments/assets/13d03924-4d4f-414a-8c06-8704caaf2639" />


# Proxy-Guided Adaptive Visual Prompting for Medical Visual Question Answering

This repository contains the implementation of a **Proxy-Guided Adaptive Visual Prompting** framework for Medical Visual Question Answering (VQA), built upon **InstructBLIP**.

The proposed approach introduces **question-conditioned adaptive visual prompts** into the Q-Former query space. An **Exponential Moving Average (EMA) proxy branch** is further employed to provide a stable representation target during training.

Experiments are conducted on the **PMC-VQA** dataset under multiple-choice and open-ended VQA settings.

---

## Method Overview

Our framework extends InstructBLIP with a question-conditioned adaptive visual prompt generator.

Given an image-question pair, the frozen vision encoder first extracts visual features. The adaptive prompt generator combines learnable prompt embeddings with the question representation and incorporates visual information through cross-attention.

The generated adaptive prompts are concatenated with the original InstructBLIP query embeddings before being processed by the Q-Former.

During training, an EMA proxy branch provides a slowly evolving representation target. The online visual representation is aligned with the proxy representation using a cosine alignment objective.

### Architecture

```text
Image ──► Frozen Vision Encoder ─────────┐
                                        │
Question ──► Adaptive Prompt Creator     │
                    │                   │
                    ▼                   │
             Adaptive Prompts           │
                    │                   │
                    ▼                   ▼
          Original Queries + Adaptive Queries
                         │
                         ▼
                      Q-Former
                         │
                         ▼
                Language Projection
                         │
                         ▼
                   FLAN-T5 + LoRA
                         │
                         ▼
                       Answer


## Dataset

We evaluate the proposed method on **PMC-VQA**, a large-scale medical Visual Question Answering dataset constructed from biomedical figures and associated question-answer pairs.

The experiments consider two VQA settings:

- **Multiple-choice VQA**: the model selects the correct answer from a set of candidate options.
- **Open-ended VQA**: the model directly generates the answer without being provided with candidate choices.

### Data Preparation

The repository provides preprocessing scripts for converting the original PMC-VQA data into JSONL files used during training and evaluation.

```text
PMC-VQA
   │
   ├── Multiple-Choice
   │       │
   │       └── pmc_vqa_multichoice_csv_to_jsonl.py
   │
   ├── Open-Ended / Blank
   │       │
   │       └── pmc_vqa_csv_to_blank_jsonl.py
   │
   └── Mixed Format
           │
           └── pmc_vqa_csv_to_mixed_jsonl.py## Dataset

We evaluate the proposed method on **PMC-VQA**, a large-scale medical Visual Question Answering dataset constructed from biomedical figures and associated question-answer pairs.

The experiments consider two VQA settings:

- **Multiple-choice VQA**: the model selects the correct answer from a set of candidate options.
- **Open-ended VQA**: the model directly generates the answer without being provided with candidate choices.

### Data Preparation

The repository provides preprocessing scripts for converting the original PMC-VQA data into JSONL files used during training and evaluation.

```text
PMC-VQA
   │
   ├── Multiple-Choice
   │       │
   │       └── pmc_vqa_multichoice_csv_to_jsonl.py
   │
   ├── Open-Ended / Blank
   │       │
   │       └── pmc_vqa_csv_to_blank_jsonl.py
   │
   └── Mixed Format
           │
           └── pmc_vqa_csv_to_mixed_jsonl.py

---

## Experimental Setup

Experiments are conducted using **InstructBLIP with FLAN-T5-XL** as the backbone.

To reduce the number of trainable parameters, **LoRA** is applied to the language model while the vision encoder remains frozen. Adaptive visual prompts are introduced into the Q-Former query space to enable question-conditioned visual adaptation.

The main experimental configuration is summarized below:

| Component | Configuration |
|---|---|
| Backbone | InstructBLIP FLAN-T5-XL |
| Dataset | PMC-VQA |
| Prompt Type | Adaptive Visual Prompt |
| Prompt Length | 8 |
| Language Adaptation | LoRA |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0.05 |
| LoRA Target Modules | q, v |
| Batch Size | 1 |
| Epochs | 3 |

> Hyperparameters may vary across individual ablation experiments.

---

## Evaluation

We evaluate the model separately under multiple-choice and open-ended VQA settings.

### Multiple-Choice VQA

For multiple-choice questions, model predictions are mapped to the corresponding answer choices and evaluated using **accuracy**.

**Accuracy** = Number of Correct Predictions / Total Number of Questions

### Open-Ended VQA

For open-ended questions, generated answers are compared with the ground-truth answers using:

- **Exact Match (EM)**
- **Token-level F1**
- **ROUGE-L**

These metrics evaluate both exact correctness and lexical overlap between generated and reference answers.

## Experimental Results

Experiments are conducted on **PMC-VQA** using **InstructBLIP with FLAN-T5-XL** as the backbone.

### Multiple-Choice VQA

| Method                                | Adaptive / Proxy | LoRA | Momentum Proxy | Paper Choice Accuracy |
| ------------------------------------- | :--------------: | :--: | :------------: | --------------------: |
| Adaptive/Proxy Prompting              |         ✓        |   ✗  |        ✓       |                37.64% |
| Proxy-Guided + LoRA                   |         ✓        |   ✓  |        ✓       |                56.46% |
| Adaptive Prompt + LoRA (w/o Momentum) |         ✓        |   ✓  |        ✗       |                56.37% |

Enabling LoRA on the FLAN-T5 language model substantially improves multiple-choice performance. Paper choice accuracy increases from **37.64% to 56.46%**, corresponding to an absolute improvement of **18.82 percentage points**.

Removing the momentum proxy branch results in only a small change from **56.46% to 56.37%** (-0.09 percentage points), suggesting that the momentum proxy does not provide a clear accuracy improvement in the current multiple-choice experiments.

### Open-Ended VQA

| Method                                | Momentum Proxy | Blank Accuracy | BLEU-1 | Token F1 | ROUGE-L |
| ------------------------------------- | :------------: | -------------: | -----: | -------: | ------: |
| Proxy-Guided + LoRA                   |        ✓       |         27.76% |      - |        - |       - |
| Adaptive Prompt + LoRA (w/o Momentum) |        ✗       |         27.89% | 16.57% |   19.07% |  17.79% |

Open-ended VQA remains substantially more challenging than the multiple-choice setting.

Removing the momentum proxy branch slightly increases blank accuracy from **27.76% to 27.89%** (+0.13 percentage points). For the adaptive-prompt + LoRA model without momentum, the model obtains **16.57% BLEU-1**, **19.07% token-F1**, and **17.79% ROUGE-L**.

 Ablation Analysis

The current experiments highlight two main observations.

Effect of LoRA. LoRA provides the largest observed improvement in the multiple-choice setting. When LoRA is enabled for FLAN-T5, paper choice accuracy improves from 37.64% to 56.46%. This indicates that adapting the language model is important for effectively learning the PMC-VQA answer space.

Effect of the Momentum Proxy. The current results do not show a clear performance benefit from the momentum proxy branch. Removing momentum changes multiple-choice accuracy only marginally (56.46% → 56.37%) and slightly improves blank accuracy (27.76% → 27.89%).

Therefore, based on the current experiments, the performance gain is primarily associated with **LoRA-based language-model adaptation**, while the contribution of the momentum proxy remains inconclusive and requires further investigation.

