# ToolCall-200M

ToolCall-200M is a compact language model project focused on tool selection, function calling, and structured action generation. Its goal is to map a user request and available tool schemas to a grounded tool call, clarification request, or no-call decision.

This repository contains tokenizer and data pipelines, model scaling experiments, pretraining code, and SFT, DPO, GRPO, and DecisionFormer experiments. It is an active research project. Results below describe specific runs and evaluation sets, not a general guarantee of model performance.

## Project goals

The model is intended to:

- Select an available tool from the supplied schemas.
- Generate arguments that follow the selected tool’s schema.
- Identify missing required information and ask for clarification.
- Avoid unsupported tools and arguments.
- Handle requests that should not trigger a tool call.

The project evaluates structured action behavior rather than general chat quality.

## Model

The final pretraining implementation defines a 200,184,576-parameter decoder-only transformer:

- 24 layers and hidden size 768
- 12 query heads and 4 key/value heads
- SwiGLU, RoPE, and RMSNorm
- 32,000-token SentencePiece vocabulary
- Untied input and output embeddings
- Context length 2,048

The final run uses two T4 GPUs with DeepSpeed ZeRO-2, FP16, gradient accumulation, activation checkpointing, and resumable checkpoints.

## Results and progress

The project progressed from tokenizer and data-pipeline checks to scaling studies, 200M-model pretraining, supervised fine-tuning, and preference-optimization experiments.

| Milestone | Result |
| --- | --- |
| **July 2026 — Scaling experiments** | Completed M13, M30, and M60 model-size sweeps on the shared 470M-token scaling corpus. Loss decreased as each model received more training tokens. |
| **August 2026 — Extended scaling** | M30 completed 469M prediction tokens with general validation loss **2.851** and structured validation loss **2.098**. M60 reached 468.7M tokens before pausing, with general loss **2.352** and structured loss **2.107**. |
| **August 2026 — 200M pretraining** | The final pretraining report records a completed 4,005,822,464-prediction-token run. Final general validation loss was **3.137**; structured validation loss was **0.948**. The report records no FP16 overflows. |
| **SFT v4 — 600-example strict evaluation** | Strict JSON validity **98.50%**, exact target match **55.00%**, decision accuracy **81.00%**, and tool-name accuracy **93.83%**. |
| **Corrective v2 — same 600-example benchmark** | Exact target match rose to **58.33%** (+3.33 percentage points), decision accuracy to **86.00%** (+5.00 points), and exact arguments to **60.17%** (+3.50 points). Strict JSON validity was **98.17%**, slightly below the baseline’s 98.50%. Action-contract validity also fell from **91.33%** to **88.00%**. |
| **DPO — 914-example BFCL comparison** | The main DPO run did not improve over SFT v4 on this comparison: greedy exact-call rate was **20.25%** versus **23.71%** for SFT v4, and strict JSON validity was **82.50%** versus **92.23%**. Format-only DPO reached **24.75%** exact calls, close to the baseline’s 23.71%, but strict JSON validity was **86.25%**. |
| **GRPO — 914-example BFCL experiments** | The ToolACE GRPO report records **25.53%** exact calls and **529/658** correct tools, compared with SFT v4’s **23.71%** exact calls and **479/658** correct tools in the same report. Other GRPO variants were mixed; results depend on the training data and decoding mode. |

The 600-example strict evaluation and 914-example BFCL comparison use different datasets and scoring procedures. Compare models within each benchmark. Do not compare their percentages directly.

The BFCL GRPO results also include constrained decoding. In the fresh constrained run, schema-constrained decoding reached **99.67%** strict JSON validity and **100%** schema validity for emitted calls, while exact-call rate was **26.60%**. The SFT v4 schema-constrained comparison recorded **97.59%** strict JSON validity and **27.51%** exact calls. Constrained decoding improves format guarantees, but did not produce the highest exact-call score in that comparison.

DecisionFormer is an additional tool-selection experiment. Its saved metrics report **29.64%** test top-1 accuracy and **59.34%** test top-3 accuracy. These are classifier metrics and are not directly comparable to end-to-end call-generation scores.

## Repository map

- [`docs/`](docs/) — model and dataset strategy.
- [`experiments/tokenizer/`](experiments/tokenizer/) — frozen tokenizer and preprocessing pipeline, including validation shards and manifests.
- [`experiments/corpus_builder/pre_training/`](experiments/corpus_builder/pre_training/) — source audit and 4B-token corpus-building workflow.
- [`experiments/corpus_builder/sft/`](experiments/corpus_builder/sft/) — SFT corpus builder notebooks.
- [`experiments/scaling/`](experiments/scaling/) — 470M-token data pipeline, scaling runs, and reports.
- [`experiments/pilotruns/smoke_test/`](experiments/pilotruns/smoke_test/) — small end-to-end training pipeline check.
- [`training/final_pretraining/`](training/final_pretraining/) — final model, trainer, configuration, preflight checks, and export tools.
- [`training/sft_training/`](training/sft_training/) — SFT notebooks and evaluation artifacts.
- [`training/dpo/`](training/dpo/) — DPO notebooks and BFCL comparison artifacts.
- [`training/grpo/`](training/grpo/) — GRPO notebooks and result archives.
- [`training/decision/`](training/decision/) — DecisionFormer notebook and result archive.
- [`scaling_470m/`](scaling_470m/) — generated scaling data bundle, when present locally.

## Suggested reading order

1. Read [`docs/model_strategy.md`](docs/model_strategy.md) and [`docs/dataset_strategy.md`](docs/dataset_strategy.md) for the project design.
2. Read [`experiments/corpus_builder/pre_training/README.md`](experiments/corpus_builder/pre_training/README.md) for the corpus workflow.
3. Read [`training/final_pretraining/README.md`](training/final_pretraining/README.md) for pretraining, resume, and export details.
4. Use the stage-specific READMEs and result summaries under `experiments/scaling/` and `training/` for experiment procedures and metric definitions.

## Data and generated artifacts

Several workflows target Google Colab or Kaggle. Check each stage’s README and notebook for runtime, input data, storage, and checkpoint requirements.

Generated shards, checkpoints, run directories, and archives can be large. The root `.gitignore` excludes common training artifacts and archive formats. Evaluation summaries, manifests, and compact reports are useful for reviewing results; check file sizes before adding raw predictions or checkpoint archives to Git.
