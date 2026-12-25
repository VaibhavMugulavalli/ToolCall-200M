"""Convert the pinned AgentToolDecisions release into ToolCall DecisionFormer splits."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
import sentencepiece as spm
from decisionformer.formats import get_format
from decisionformer.prompting import answer_codes, candidate_codes
from decisionformer.schema import parse_request

SOURCE = "MaziyarPanahi/AgentToolDecisions-180K"
REVISION = "22b91136648789a2881183dfc2f77d756659444c"
DECISIONFORMER_REVISION = "3c7c6ed3f4038029d77a16866a9af5ec3b324354"
TOKENIZER_SHA = "427581f5bf5a38ab9ce5b8900fead0780baae72cdef5e0b1761da6349302ff2b"
FAMILIES = {"tool_selection", "agent_next_action_type"}
OUTPUT_NAMES = {"train": "train", "validation": "dev", "test": "test"}
EXPECTED_COUNTS = {"train": 171056, "validation": 2713, "test": 6231}
COLUMNS = (
    "row_id", "group_id", "output_split", "task_family", "primitive", "question_key",
    "question_text", "state_json", "criteria_json", "gold_label", "candidate_count",
    "source_dataset", "source_revision", "source_config", "source_split", "source_row_id",
    "source_license", "label_source",
)
MAX_CONTEXT = 2048
SMOKE_ROWS_PER_TASK = {"train": 32, "validation": 16}
WORKER_AUDIT = None
SEED = 202


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def source_files(directory, split):
    count = 9 if split == "train" else 1
    return [directory / f"{split}-{i:05d}-of-{count:05d}.parquet" for i in range(count)]


def prepare_record(row):
    state = json.loads(row["state_json"])
    criteria = json.loads(row["criteria_json"])
    label = row["gold_label"]
    task = row["task_family"]
    key = row["question_key"]
    if row["primitive"] != "choice" or not isinstance(criteria, dict) or label not in criteria:
        raise ValueError(f"Malformed choice or target on {row['row_id']}")
    if row["candidate_count"] != len(criteria):
        raise ValueError(f"Candidate count differs from criteria on {row['row_id']}")
    if not key or not row["group_id"] or not row["row_id"]:
        raise ValueError("A row is missing a stable identity")
    provenance = {field: row[field] for field in COLUMNS if field.startswith("source_")}
    provenance["label_source"] = row["label_source"]
    return {
        "id": row["row_id"],
        "family": row["group_id"],
        "task": task,
        "state": state,
        "questions": {
            key: {"type": "choice", "instructions": row["question_text"], "criteria": criteria},
        },
        "gold": {key: label},
        "provenance": provenance,
    }


class PlainPromptAudit:
    """Render upstream D3/plain text and measure with the original SentencePiece model."""

    chat_template = None

    def __init__(self, path):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA:
            raise ValueError("Expected the exact SFT-v4 SentencePiece model")
        self.sp = spm.SentencePieceProcessor(model_proto=raw)
        self.unk_token_id = self.sp.unk_id()
        self.format = get_format("d3")
        self.single_token_codes, _ = answer_codes(self, "plain", {}, 255)
        self.codes = candidate_codes()[:255]

    def encode(self, text, add_special_tokens=False):
        return self.sp.encode(text, out_type=int)

    def length(self, decision):
        user, _ = self.format.user_text(
            decision.state, decision.question, self.codes, list(range(decision.num_options)),
        )
        prompt = self.format.system + "\n\n" + user + "\nAnswer:"
        # Budget one leading BOS and one token of headroom.
        return len(self.encode(prompt)) + 2


def shorten(value, limit, audit):
    ids = audit.encode(value)
    if len(ids) <= limit:
        return value
    head = limit * 2 // 3
    return audit.sp.decode(ids[:head]) + "\n[...]\n" + audit.sp.decode(ids[-(limit - head):])


def recent_conversation(messages, count, limit, audit):
    indices = set(range(max(0, len(messages) - count), len(messages)))
    user_indices = [i for i, message in enumerate(messages) if message.get("role") == "user"]
    if user_indices:
        indices.update((user_indices[0], user_indices[-1]))
    result = []
    for i in sorted(indices):
        msg = dict(messages[i])
        if isinstance(msg.get("content"), str):
            msg["content"] = shorten(msg["content"], limit, audit)
        result.append(msg)
    return result


def fit_record(record, audit):
    # The routing criteria name the tools but often omit their descriptions.
    # Move descriptions and required fields from the state into the displayed menu.
    key, = record["questions"]
    question = record["questions"][key]
    state = record["state"]
    tools = {}
    for tool in state.get("available_tools", []):
        description = tool.get("description") or ""
        required = tool.get("required_parameters") or []
        if required:
            description += " Required parameters: " + ", ".join(required)
        tools[tool["name"]] = description
    if record["task"] == "tool_selection" and tools.keys() <= question["criteria"].keys():
        question["criteria"] = {
            name: tools.get(name) or description
            for name, description in question["criteria"].items()
        }
        state = {k: v for k, v in state.items() if k != "available_tools"}
    else:
        state = {**state, "available_tools": tools}
    record["state"] = state

    decision, = parse_request(record)
    if decision.num_options > len(audit.codes):
        return None, "option_overflow", 0
    length = audit.length(decision)
    if length <= MAX_CONTEXT:
        return decision, "full_context", length

    messages = state.get("conversation", [])
    policy = state.get("policy")
    for count, content_budget, policy_budget in ((4, 420, None), (4, 300, 600), (3, 190, 320), (2, 110, 160)):
        fitted = {**state, "conversation": recent_conversation(messages, count, content_budget, audit)}
        if isinstance(policy, str) and policy_budget is not None:
            fitted["policy"] = shorten(policy, policy_budget, audit)
        record["state"] = fitted
        decision, = parse_request(record)
        length = audit.length(decision)
        if length <= MAX_CONTEXT:
            return decision, "compacted_context", length
    return None, "context_overflow", length


def init_worker(tokenizer_path):
    global WORKER_AUDIT
    WORKER_AUDIT = PlainPromptAudit(tokenizer_path)


def convert(row):
    record = prepare_record(row)
    decision, status, length = fit_record(record, WORKER_AUDIT)
    options = decision.num_options if decision else 0
    return record, status, length, options


def identity(row):
    return tuple(row[k] for k in (
        "source_dataset", "source_revision", "source_config", "source_split", "source_row_id",
    ))


def write_smoke(split, candidates, output):
    if split not in SMOKE_ROWS_PER_TASK:
        return {}
    counts = Counter()
    rng = random.Random(SEED)
    with (output / f"smoke_{OUTPUT_NAMES[split]}.jsonl").open("w", encoding="utf-8") as stream:
        for task, classes in sorted(candidates.items()):
            groups = [list(rows) for rows in classes.values() if rows]
            for group in groups:
                rng.shuffle(group)
            seen = set()
            for i in range(SMOKE_ROWS_PER_TASK[split]):
                if not any(groups):
                    break
                group = groups[i % len(groups)]
                if not group:
                    group = next(g for g in groups if g)
                record = group.pop()
                if record["id"] not in seen:
                    stream.write(json_line(record) + "\n")
                    counts[task] += 1
                    seen.add(record["id"])
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    audit = PlainPromptAudit(args.tokenizer)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    group_splits, source_splits, ids, input_splits = {}, {}, set(), {}
    report = {
        "dataset": SOURCE,
        "dataset_revision": REVISION,
        "decisionformer_source_revision": DECISIONFORMER_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA,
        "prompt_audit": {"style": "d3/plain", "max_tokens": MAX_CONTEXT,
                         "extra_token_budget": 2, "single_token_codes": len(audit.single_token_codes),
                         "head": "option_scoring"},
        "task_families": sorted(FAMILIES),
        "splits": {},
    }
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.tokenizer,)) as workers:
        convert_splits(args.input_dir, args.output_dir, workers, report, group_splits,
                       source_splits, ids, input_splits)
    for path in sorted(args.output_dir.glob("*.jsonl")):
        with path.open("rb") as stream:
            report.setdefault("file_sha256", {})[path.name] = hashlib.file_digest(
                stream, "sha256",
            ).hexdigest()
    (args.output_dir / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )


def convert_splits(input_dir, output_dir, workers, report, group_splits, source_splits, ids, input_splits):
    for split in ("test", "validation", "train"):
        stats = defaultdict(Counter)
        smoke = defaultdict(lambda: defaultdict(list))
        seen = kept = cross_split_duplicates = 0
        cap = SMOKE_ROWS_PER_TASK.get(split, 0) * 8
        output_path = output_dir / f"{OUTPUT_NAMES[split]}.jsonl"
        with output_path.open("w", encoding="utf-8") as out:
            for path in source_files(input_dir, split):
                for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=COLUMNS):
                    rows = batch.to_pylist()
                    seen += len(rows)
                    if any(row["output_split"] != split for row in rows):
                        raise ValueError(f"Unexpected source rows in {path}")
                    selected = [row for row in rows if row["task_family"] in FAMILIES]
                    converted = workers.map(convert, selected, chunksize=32)
                    for row, (record, status, length, option_count) in zip(selected, converted, strict=True):
                        task = row["task_family"]
                        stats[task]["selected"] += 1
                        if record["id"] in ids:
                            raise ValueError(f"Duplicate decision ID {record['id']}")
                        ids.add(record["id"])
                        other = group_splits.setdefault(record["family"], split)
                        previous = source_splits.setdefault(identity(row), split)
                        if other != split or previous != split:
                            raise ValueError(f"Source or group crosses splits on {record['id']}")
                        stats[task][status] += 1
                        if not option_count:
                            continue
                        record["context_status"] = status
                        fingerprint = hashlib.sha256(json.dumps(
                            [task, record["state"], record["questions"]], sort_keys=True,
                            ensure_ascii=False, separators=(",", ":")).encode()).digest()
                        previous = input_splits.setdefault(fingerprint, split)
                        if previous != split:
                            stats[task]["duplicate_in_heldout"] += 1
                            cross_split_duplicates += 1
                            continue
                        stats[task]["kept"] += 1
                        stats[task]["max_kept_tokens"] = max(stats[task]["max_kept_tokens"], length)
                        stats[task]["max_kept_options"] = max(
                            stats[task]["max_kept_options"], option_count,
                        )
                        if task == "agent_next_action_type":
                            stats[task][f"label_{row['gold_label']}"] += 1
                        kept += 1
                        out.write(json_line(record) + "\n")
                        if cap:
                            bucket = row["gold_label"] if task == "agent_next_action_type" else "route"
                            if len(smoke[task][bucket]) < cap:
                                smoke[task][bucket].append(record)
        if seen != EXPECTED_COUNTS[split] or not kept:
            raise ValueError(f"Incomplete source split {split}: read {seen}, kept {kept}")
        smoke_counts = write_smoke(split, smoke, output_dir)
        report["splits"][split] = {"source_rows": seen, "rows": kept,
                                  "duplicate_inputs_removed": cross_split_duplicates,
                                  "tasks": stats, "smoke_rows": smoke_counts}
        print(split, json_line(report["splits"][split]), flush=True)


if __name__ == "__main__":
    main()
