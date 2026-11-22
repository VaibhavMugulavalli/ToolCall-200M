# Supervised fine-tuning

This directory contains notebooks for the ToolCall-200M SFT v4 baseline and corrective v2 training/evaluation runs. Saved reports and predictions are grouped under `results/` by run; these are experiment artifacts, not source datasets.

## Contents

- `notebooks/` — Colab training and fresh-600 evaluation notebooks.
- `results/sft_v4_baseline/` — strict evaluation report, category metrics, failures, and predictions for the baseline.
- `results/sft_v4_corrective_v2/` — equivalent artifacts plus the baseline comparison for corrective v2.
- `results/toolcall_200m_bfcl/` — BFCL prediction and comparison files.

The strict summaries document their sample size, metrics, and evaluation definitions. Follow the environment and checkpoint instructions inside each notebook before running it.
