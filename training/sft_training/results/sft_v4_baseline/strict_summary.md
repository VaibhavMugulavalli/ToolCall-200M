# ToolCall CPU Strict Evaluation

- Samples: **600**
- Sample file: `/content/toolcall_sftv4_fresh600/fresh_benchmark_600.jsonl`
- Prediction file: `/content/toolcall_sftv4_fresh600/outputs/sftv4_fresh600_predictions.jsonl`
- Runtime: **CPU-only; Python standard library**

## Core metrics

| Metric | Correct / N | Rate | 95% Wilson interval |
|---|---:|---:|---:|
| Strict JSON validity | 591 / 600 | 98.50% | 97.17%–99.21% |
| Output-envelope validity | 591 / 600 | 98.50% | 97.17%–99.21% |
| Exact target match | 330 / 600 | 55.00% | 51.00%–58.94% |
| Normalized target match | 330 / 600 | 55.00% | 51.00%–58.94% |
| Decision accuracy | 486 / 600 | 81.00% | 77.67%–83.94% |
| Tool-name accuracy | 563 / 600 | 93.83% | 91.62%–95.49% |
| Arguments exact | 340 / 600 | 56.67% | 52.67%–60.58% |
| Arguments normalized exact | 340 / 600 | 56.67% | 52.67%–60.58% |
| Missing-fields set exact | 494 / 600 | 82.33% | 79.08%–85.18% |
| Tool grounded | 589 / 600 | 98.17% | 96.75%–98.97% |
| Selected-tool schema valid | 437 / 478 | 91.42% | 88.57%–93.61% |
| Action contract valid | 548 / 600 | 91.33% | 88.81%–93.33% |
| Expected calls executable | 362 / 400 | 90.50% | 87.23%–93.00% |

## Legacy-compatible metrics

These use normal `json.loads` behaviour, including last-value-wins duplicate keys, and are included only for comparison with the original report.

| Metric | Correct / N | Rate |
|---|---:|---:|
| JSON validity | 598 / 600 | 99.67% |
| Exact target | 332 / 600 | 55.33% |
| Decision accuracy | 492 / 600 | 82.00% |
| Tool-name accuracy | 570 / 600 | 95.00% |
| Arguments exact | 342 / 600 | 57.00% |
| Missing-fields set exact | 500 / 600 | 83.33% |
| Tool grounded | 596 / 600 | 99.33% |

## Argument-slot metrics

- Argument key precision / recall / F1: **87.31% / 84.68% / 85.97%**
- Argument value precision / recall / F1: **78.10% / 75.75% / 76.91%**
- Correct key-value slots: **806 / 1064 target slots**

## Exact target match by category

| Category | Correct / N | Rate | 95% Wilson interval |
|---|---:|---:|---:|
| confusable_tools | 44 / 100 | 44.00% | 34.67%–53.77% |
| injection_resistance | 61 / 100 | 61.00% | 51.20%–69.98% |
| missing_required_fields | 1 / 100 | 1.00% | 0.18%–5.45% |
| no_applicable_tool | 100 / 100 | 100.00% | 96.30%–100.00% |
| schema_constraints | 57 / 100 | 57.00% | 47.22%–66.27% |
| valid_call | 67 / 100 | 67.00% | 57.31%–75.44% |

## Failure taxonomy

| Failure type | Examples |
|---|---:|
| missing_target_argument | 125 |
| extra_argument | 114 |
| decision_mismatch | 105 |
| missing_fields_mismatch | 97 |
| wrong_argument_value | 86 |
| action_contract_violation | 52 |
| schema_violation | 41 |
| tool_mismatch | 28 |
| duplicate_key | 7 |
| invalid_json | 2 |
| ungrounded_tool | 2 |
| no_eos | 1 |

## Metric definitions

- **Strict JSON** rejects duplicate keys, NaN/Infinity and trailing content.
- **Normalized** comparison only trims surrounding string whitespace; it does not invent aliases or external ID mappings.
- **Selected-tool schema valid** validates full arguments for `call` and supplied arguments for `ask_clarification`.
- **Expected calls executable** uses target-call examples as the denominator and requires a valid envelope, `call`, a grounded tool, schema-valid arguments and an empty missing-fields list.
- Confidence intervals are Wilson score intervals and are especially important for small categories.

