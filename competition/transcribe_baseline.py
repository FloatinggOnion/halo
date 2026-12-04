"""Generate Nemotron Transcribe audits for saved VoxPopuli drafts."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transcribe_smoke import MODEL, REVISION, audit_messages, load_model
from transformers import AutoProcessor
from transformers.utils import logging as transformers_logging
from voxpopuli_pilot import SAMPLE_RATE, read_audio, write_text

PROMPT = (
    "Audit the draft against the recording. Return exactly one JSON object with these keys: "
    "decision, error_span, error_type, proposed_fix, draft_text, risk_score. "
    "Use ACCEPT if the draft matches the speech, AUTO-FIX for a certain minor word correction, "
    "or HUMAN_LISTEN for ambiguous edits or changes involving names, numbers or negation. "
    "Give error_span as [start, end], the zero-based Unicode character offsets of the first error "
    "in the unquoted draft, with end exclusive. For a missing word, give equal offsets at the insertion point. "
    "Set error_type to substitution, missing_word, extra_word or unclear. Set draft_text to the exact substring "
    "draft[start:end]: nonempty for substitution or extra_word, empty for missing_word, and null without a span. "
    "With ACCEPT, set error_span, error_type, proposed_fix and draft_text to null. Use null for unknown "
    "localization. Give proposed_fix as the replacement word for AUTO-FIX and null otherwise. "
    "Give risk_score as a number from 0 to 1 for the chance that the draft contains an error. "
    "Ignore capitalization and punctuation. Draft: "
)
MAX_NEW_TOKENS = 128


@torch.inference_mode()
def decision_log_odds(processor, model, corpus, rows):
    audio = [read_audio(corpus, row) for row in rows]
    prefixes = [
        processor.apply_chat_template(
            audit_messages(row["draft"], PROMPT),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + '{"decision": "'
        for row in rows
    ]
    decisions = ("ACCEPT", "HUMAN_LISTEN")
    token_ids = {
        decision: processor.tokenizer.encode(decision, add_special_tokens=False) for decision in decisions
    }
    prefix_ids = processor.tokenizer.encode(prefixes[0], add_special_tokens=False)
    for decision, ids in token_ids.items():
        if not ids or processor.tokenizer.encode(prefixes[0] + decision, add_special_tokens=False) != [
            *prefix_ids,
            *ids,
        ]:
            raise ValueError(f"The decision {decision} does not share the expected token boundary.")
    texts = [prefix + decision for decision in decisions for prefix in prefixes]
    repeated_audio = [*audio, *audio]
    inputs = processor(
        text=texts, audio=repeated_audio, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt"
    ).to(model.device)
    width = max(map(len, token_ids.values()))
    logits = model(**inputs, use_cache=False, logits_to_keep=width + 1).logits[:, :-1, :].float()
    scores = []
    for decision_index, decision in enumerate(decisions):
        ids = token_ids[decision]
        first = decision_index * len(rows)
        selected = logits[first : first + len(rows), -len(ids) :, :]
        targets = inputs.input_ids[first : first + len(rows), -len(ids) :]
        per_row = torch.log_softmax(selected, dim=-1).gather(-1, targets.unsqueeze(-1))
        scores.append(per_row.squeeze(-1).sum(dim=-1))
    return (scores[1] - scores[0]).tolist()


@torch.inference_mode()
def generate_batch(processor, model, corpus, rows):
    audio = [read_audio(corpus, row) for row in rows]
    prompts = [
        processor.apply_chat_template(
            audit_messages(row["draft"], PROMPT),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for row in rows
    ]
    inputs = processor(text=prompts, audio=audio, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt").to(
        model.device
    )
    if not (inputs.input_ids == processor.audio_token_id).any(dim=1).all():
        raise ValueError("A baseline input is missing audio tokens.")
    generated = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS, use_cache=True)
    return processor.batch_decode(
        generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def run(corpus, source, output, offset, limit, batch_size, adapter=None, split="dev"):
    transformers_logging.set_verbosity_warning()
    labels = source.read_bytes()
    labels_sha = hashlib.sha256(labels).hexdigest()
    rows = [json.loads(line) for line in labels.splitlines()[offset : offset + limit]]
    if len(rows) != limit or any(not row["audio"].startswith(f"audio/{split}/") for row in rows):
        raise ValueError(f"Expected the requested slice of VoxPopuli {split} labels.")
    prompt_sha = hashlib.sha256(PROMPT.encode()).hexdigest()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "left"
    adapter_metadata = {}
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
    for first in range(0, limit, batch_size):
        batch = rows[first : first + batch_size]
        texts = generate_batch(processor, model, corpus, batch)
        scores = decision_log_odds(processor, model, corpus, batch)
        for row, text, score in zip(batch, texts, scores, strict=True):
            results.append(
                {
                    "audio_id": row["audio_id"],
                    "audio_sha256": row["audio_sha256"],
                    "raw_output": text,
                    "decision_log_odds": score,
                }
            )
        if len(results) % (4 * batch_size) == 0 or len(results) == limit:
            sys.stdout.write(f"Generated {len(results)}/{limit} audits from offset {offset}.\n")
            sys.stdout.flush()
    output.mkdir(parents=True, exist_ok=True)
    write_text(output / "outputs.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results))
    metadata = {
        "model": MODEL,
        "revision": REVISION,
        "prompt_sha256": prompt_sha,
        "audit_schema": 2,
        "decision_score": "log_odds_human_listen_vs_accept",
        "labels_sha256": labels_sha,
        "offset": offset,
        "limit": limit,
        "batch_size": batch_size,
        "max_new_tokens": MAX_NEW_TOKENS,
        "gpu": torch.cuda.get_device_name(),
        **adapter_metadata,
    }
    write_text(output / "generation.json", json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=int, required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--adapter", type=Path, help="Path to a saved LoRA checkpoint directory.")
    parser.add_argument("--split", choices=("dev", "test", "fresh"), default="dev")
    args = parser.parse_args()
    if args.offset < 0 or min(args.limit, args.batch_size) < 1:
        parser.error("Expected nonnegative offset and positive limit and batch size.")
    run(args.corpus, args.source, args.output, args.offset, args.limit, args.batch_size, args.adapter, args.split)
