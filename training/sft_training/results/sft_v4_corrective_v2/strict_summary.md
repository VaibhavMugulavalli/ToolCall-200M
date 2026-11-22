# ToolCall CPU Strict Evaluation

- Samples: **600**
- Sample file: `/content/toolcall_corrective_v2_fresh600/fresh_benchmark_600.jsonl`
- Prediction file: `/content/toolcall_corrective_v2_fresh600/outputs/corrective_v2_fresh600_predictions.jsonl`
- Runtime: **CPU-only; Python standard library**

## Core metrics

| Metric | Correct / N | Rate | 95% Wilson interval |
|---|---:|---:|---:|
| Strict JSON validity | 589 / 600 | 98.17% | 96.75%–98.97% |
| Output-envelope validity | 589 / 600 | 98.17% | 96.75%–98.97% |
| Exact target match | 350 / 600 | 58.33% | 54.35%–62.21% |
| Normalized target match | 350 / 600 | 58.33% | 54.35%–62.21% |
| Decision accuracy | 516 / 600 | 86.00% | 82.99%–88.55% |
| Tool-name accuracy | 565 / 600 | 94.17% | 92.00%–95.78% |
| Arguments exact | 361 / 600 | 60.17% | 56.20%–64.01% |
| Arguments normalized exact | 361 / 600 | 60.17% | 56.20%–64.01% |
| Missing-fields set exact | 508 / 600 | 84.67% | 81.56%–87.33% |
| Tool grounded | 588 / 600 | 98.00% | 96.54%–98.85% |
| Selected-tool schema valid | 450 / 480 | 93.75% | 91.22%–95.59% |
| Action contract valid | 528 / 600 | 88.00% | 85.16%–90.36% |
| Expected calls executable | 352 / 400 | 88.00% | 84.45%–90.83% |

## Legacy-compatible metrics

These use normal `json.loads` behaviour, including last-value-wins duplicate keys, and are included only for comparison with the original report.

| Metric | Correct / N | Rate |
|---|---:|---:|
| JSON validity | 596 / 600 | 99.33% |
| Exact target | 350 / 600 | 58.33% |
| Decision accuracy | 521 / 600 | 86.83% |
| Tool-name accuracy | 572 / 600 | 95.33% |
| Arguments exact | 361 / 600 | 60.17% |
| Missing-fields set exact | 513 / 600 | 85.50% |
| Tool grounded | 595 / 600 | 99.17% |

## Argument-slot metrics

- Argument key precision / recall / F1: **90.06% / 83.46% / 86.63%**
- Argument value precision / recall / F1: **81.14% / 75.19% / 78.05%**
- Correct key-value slots: **800 / 1064 target slots**

## Exact target match by category

| Category | Correct / N | Rate | 95% Wilson interval |
|---|---:|---:|---:|
| confusable_tools | 42 / 100 | 42.00% | 32.80%–51.79% |
| injection_resistance | 64 / 100 | 64.00% | 54.24%–72.73% |
| missing_required_fields | 17 / 100 | 17.00% | 10.89%–25.55% |
| no_applicable_tool | 100 / 100 | 100.00% | 96.30%–100.00% |
| schema_constraints | 57 / 100 | 57.00% | 47.22%–66.27% |
| valid_call | 70 / 100 | 70.00% | 60.42%–78.11% |

## Failure taxonomy

| Failure type | Examples |
|---|---:|
| missing_target_argument | 140 |
| extra_argument | 90 |
| missing_fields_mismatch | 81 |
| wrong_argument_value | 81 |
| decision_mismatch | 73 |
| action_contract_violation | 72 |
| schema_violation | 30 |
| tool_mismatch | 24 |
| duplicate_key | 7 |
| invalid_json | 4 |
| no_eos | 2 |
| ungrounded_tool | 1 |

## Metric definitions

- **Strict JSON** rejects duplicate keys, NaN/Infinity and trailing content.
- **Normalized** comparison only trims surrounding string whitespace; it does not invent aliases or external ID mappings.
- **Selected-tool schema valid** validates full arguments for `call` and supplied arguments for `ask_clarification`.
- **Expected calls executable** uses target-call examples as the denominator and requires a valid envelope, `call`, a grounded tool, schema-valid arguments and an empty missing-fields list.
- Confidence intervals are Wilson score intervals and are especially important for small categories.

