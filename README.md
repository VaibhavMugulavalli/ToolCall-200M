# ToolCall-200M

ToolCall-200M is a decoder-only language model project focused on local function calling, tool routing, and structured JSON action generation. The repository contains data and tokenizer pipelines, model scaling experiments, pretraining code, and supervised and preference-tuning artifacts.

## Repository layout

- `docs/` — model and dataset strategies.
- `experiments/tokenizer/` — frozen SentencePiece tokenizer and preprocessing pipeline, including small smoke datasets.
- `experiments/corpus_builder/pre_training/` — source capacity audit and CPU workflow for building the final 4B-token pretraining corpus.
- `experiments/corpus_builder/sft/` — supervised fine-tuning corpus builder notebooks.
- `experiments/scaling/` — 470M-token scaling data workflow, model runs, and reports.
- `experiments/pilotruns/smoke_test/` — small end-to-end training smoke test.
- `training/final_pretraining/` — restartable 200M-model pretraining implementation, configuration, and Colab/Kaggle notebooks.
- `training/sft_training/` — SFT notebooks and evaluation outputs.
- `training/dpo/` — DPO notebooks and comparison artifacts.
- `scaling_470m/` — checked-in scaling data bundle used by the scaling workflow.

## Suggested reading and workflow

1. Read [model strategy](docs/model_strategy.md) and [dataset strategy](docs/dataset_strategy.md) for project goals and design.
2. Read the [final pretraining corpus workflow](experiments/corpus_builder/pre_training/README.md) before building the 4B-token corpus.
3. Use [final pretraining instructions](training/final_pretraining/README.md) to qualify, train, resume, and export the 200M model.
4. Consult [scaling instructions](experiments/scaling/README.md) for the earlier 470M-token scaling experiments.

## Current scope

The repository includes both exploratory scaling work and a separate final-pretraining pipeline. The 4B-token corpus and 200M-model run are defined by their configuration and workflow files; their presence does not by itself imply that training has completed. SFT and DPO folders contain notebooks and saved evaluation artifacts from separate stages.

## Data and generated artifacts

Training notebooks target hosted Colab or Kaggle runtimes. Check each stage's README for runtime assumptions, required datasets, storage needs, and artifact handling. Binary shards and checkpoint files can be large; the root `.gitignore` excludes shard files and common checkpoint formats.
