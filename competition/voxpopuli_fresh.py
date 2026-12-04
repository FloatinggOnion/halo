"""Score frozen counterfactual pairs from the fresh VoxPopuli split."""

# ruff: noqa: PLC0415
# Keep frozen-pair validation runnable without the GPU stack.
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from voxpopuli_paired import score_pair

BATCH_PAIRS = 4
INVARIANT_FIELDS = ("audio_id", "audio_sha256", "reference", "evidence")


def _canonical_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _combined_sha256(hashes):
    return hashlib.sha256("".join(f"{value}\n" for value in hashes).encode()).hexdigest()


def load_pairs(path):
    raw = path.read_bytes()
    pairs = []
    seen = set()
    for line in raw.splitlines():
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("clean"), dict):
            raise ValueError("Each frozen pair must contain clean and altered objects.")
        clean = record["clean"]
        altered = record.get("altered")
        if not isinstance(altered, dict):
            raise ValueError("Each frozen pair must contain clean and altered objects.")
        if any(field not in clean or field not in altered for field in INVARIANT_FIELDS):
            raise ValueError("Every frozen pair must carry its audio and evidence provenance.")
        if any(clean[field] != altered[field] for field in INVARIANT_FIELDS):
            raise ValueError("A frozen counterfactual changed its audio or evidence provenance.")
        audio_id = clean["audio_id"]
        if not isinstance(audio_id, str) or not audio_id or audio_id in seen:
            raise ValueError("Frozen pairs must have unique, nonempty audio IDs.")
        seen.add(audio_id)
        pairs.append(
            {
                "clean": clean,
                "altered": altered,
                "kind": record.get("kind", altered.get("counterfactual_kind")),
                "pair_sha256": _canonical_sha256(record),
                "provenance_sha256": _canonical_sha256({field: clean[field] for field in INVARIANT_FIELDS}),
            }
        )
    if not pairs:
        raise ValueError("Expected at least one frozen fresh pair.")
    return pairs, hashlib.sha256(raw).hexdigest()


def _write_text(path, content):
    pending = path.with_suffix(".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def run(corpus, output, adapter=None, batch_size=BATCH_PAIRS):
    if batch_size < 1:
        raise ValueError("The generation batch size must be positive.")
    pairs, pairs_sha = load_pairs(corpus / "phase4" / "fresh" / "pairs.jsonl")

    from peft import PeftModel
    from transcribe_baseline import PROMPT, generate_batch
    from transcribe_smoke import MODEL, REVISION, load_model
    from transformers import AutoProcessor
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_warning()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "left"
    adapter_metadata = {"adapter_sha256": None, "adapter_config_sha256": None}
    if adapter is not None:
        config_bytes = (adapter / "adapter_config.json").read_bytes()
        config = json.loads(config_bytes)
        if config.get("base_model_name_or_path") != MODEL or config.get("revision") != REVISION:
            raise ValueError("The adapter must name the pinned Nemotron Transcribe base and revision.")
        with (adapter / "adapter_model.safetensors").open("rb") as weights:
            adapter_metadata = {
                "adapter_sha256": hashlib.file_digest(weights, "sha256").hexdigest(),
                "adapter_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            }
    model = load_model()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    results = []
    for offset in range(0, len(pairs), batch_size):
        batch = pairs[offset : offset + batch_size]
        rows = [row for pair in batch for row in (pair["clean"], pair["altered"])]
        replies = generate_batch(processor, model, corpus, rows)
        for pair, (clean_reply, altered_reply) in zip(batch, zip(replies[::2], replies[1::2], strict=True), strict=True):
            clean, altered = pair["clean"], pair["altered"]
            results.append(
                {
                    "audio_id": clean["audio_id"],
                    "kind": pair["kind"],
                    "pair_sha256": pair["pair_sha256"],
                    "provenance_sha256": pair["provenance_sha256"],
                    "clean_reply": clean_reply,
                    "altered_reply": altered_reply,
                    **score_pair(clean, altered, clean_reply, altered_reply, require_draft_text=True),
                }
            )

    summary = {
        "pairs": len(pairs),
        "kinds": dict(Counter(row["kind"] for row in results)),
        "model": MODEL,
        "revision": REVISION,
        **adapter_metadata,
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "pairs_sha256": pairs_sha,
        "pair_set_sha256": _combined_sha256(pair["pair_sha256"] for pair in pairs),
        "provenance_sha256": _combined_sha256(pair["provenance_sha256"] for pair in pairs),
        "counts": {
            key: sum(row[key] for row in results) for key, value in results[0].items() if isinstance(value, bool)
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_text(
        output / "outputs.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in results),
    )
    _write_text(output / "metrics.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(summary, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=BATCH_PAIRS)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    run(args.corpus, args.output, args.adapter, args.batch_size)
