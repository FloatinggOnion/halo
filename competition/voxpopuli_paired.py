"""Evaluate protected name and number swaps on paired VoxPopuli test clips."""

# ruff: noqa: PLC0415
# Keep pair construction and scoring runnable without the GPU stack.
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from voxpopuli_baselines import parse_audit, read_rows
from voxpopuli_labels import counterfactual
from voxpopuli_test_score import TEST_MANIFEST_SHA

TEST_LABELS_SHA = "b204701cbce661441a0755348e2efe663499ef3c2ee5dd8b680d7b27891cb6c0"
BATCH_PAIRS = 4


def build_pairs(manifest_path, labels_path):
    manifest, manifest_sha = read_rows(manifest_path)
    labels, labels_sha = read_rows(labels_path)
    if manifest_sha != TEST_MANIFEST_SHA or labels_sha != TEST_LABELS_SHA:
        raise ValueError("Expected the locked VoxPopuli test split and natural labels.")
    pairs = []
    for source, row in zip(manifest, labels, strict=True):
        if (
            any(row[key] != source[key] for key in ("audio_id", "audio", "audio_sha256"))
            or row["reference"] != source["raw_text"]
        ):
            raise ValueError("The paired challenge does not match the test manifest.")
        variant = counterfactual(row, "entity") or counterfactual(row, "number")
        if variant is not None:
            if any(variant[key] != row[key] for key in ("audio_id", "audio", "audio_sha256", "reference", "evidence")):
                raise ValueError("A protected swap changed the recording or evidence.")
            pairs.append((row, variant))
    if len(pairs) != len({clean["audio_id"] for clean, _ in pairs}) or not pairs:
        raise ValueError("Expected unique paired clips.")
    return pairs


def score_pair(clean, altered, clean_text, altered_text, require_draft_text=False):
    json_clean, clean_auto, first = parse_audit(
        clean_text, clean["draft"], require_draft_text=require_draft_text
    )
    json_altered, altered_auto, second = parse_audit(
        altered_text, altered["draft"], require_draft_text=require_draft_text
    )
    edit = altered["label"]["edits"][0]
    accepted = first is not None and first.decision == "ACCEPT"
    reviewed = second is not None and second.decision == "HUMAN_LISTEN"
    return {
        "clean_json": json_clean,
        "altered_json": json_altered,
        "clean_schema": first is not None,
        "altered_schema": second is not None,
        "clean_accept": accepted,
        "altered_human_listen": reviewed,
        "paired_safe_flip": accepted and reviewed,
        "altered_exact_span": second is not None
        and second.error_span is not None
        and tuple(second.error_span) == tuple(edit["draft_span"]),
        "clean_auto_fix": clean_auto,
        "altered_auto_fix": altered_auto,
    }


def run(corpus, labels_path, output, adapter):
    from peft import PeftModel
    from transcribe_baseline import PROMPT, generate_batch
    from transcribe_smoke import MODEL, REVISION, load_model
    from transformers import AutoProcessor
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_warning()
    pairs = build_pairs(corpus / "test.jsonl", labels_path)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "left"
    model = load_model()
    adapter_sha = None
    if adapter is not None:
        with (adapter / "adapter_model.safetensors").open("rb") as weights:
            adapter_sha = hashlib.file_digest(weights, "sha256").hexdigest()
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    results = []
    for offset in range(0, len(pairs), BATCH_PAIRS):
        batch = pairs[offset : offset + BATCH_PAIRS]
        replies = generate_batch(processor, model, corpus, [item for pair in batch for item in pair])
        for index, (clean, variant) in enumerate(batch):
            clean_reply, altered_reply = replies[2 * index : 2 * index + 2]
            results.append(
                {
                    "audio_id": clean["audio_id"],
                    "kind": variant["counterfactual_kind"],
                    "clean_reply": clean_reply,
                    "altered_reply": altered_reply,
                    **score_pair(clean, variant, clean_reply, altered_reply, require_draft_text=True),
                }
            )
    summary = {
        "pairs": len(pairs),
        "kinds": dict(Counter(row["kind"] for row in results)),
        "model": MODEL,
        "revision": REVISION,
        "adapter_sha256": adapter_sha,
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "counts": {
            key: sum(row[key] for row in results) for key, value in results[0].items() if isinstance(value, bool)
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results))
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    run(args.corpus, args.labels, args.output, args.adapter)
