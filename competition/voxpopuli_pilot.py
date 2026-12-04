"""Generate and check VoxPopuli labels for a single split."""

import argparse
import hashlib
import json
import statistics
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.utils import logging as transformers_logging
from voxpopuli_labels import Label, counterfactual, label_draft, normalized_wer, tokens, verify_label

WHISPER = ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d")
WAV2VEC = ("facebook/wav2vec2-base-960h", "22aad52d435eb6dbaf354bdad9b0da84ce7d6156")
SAMPLE_RATE = 16_000
AUDIT_SIZE = 20


def read_audio(corpus, row):
    with wave.open(str(corpus / row["audio"]), "rb") as recording:
        if (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"Unexpected PCM format for {row['audio_id']}.")
        pcm = recording.readframes(recording.getnframes())
    if hashlib.sha256(pcm).hexdigest() != row["audio_sha256"]:
        raise ValueError(f"Audio checksum mismatch for {row['audio_id']}.")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


@torch.inference_mode()
def transcribe_drafts(processor, model, audio):
    inputs = processor(
        audio, sampling_rate=SAMPLE_RATE, padding="max_length", return_attention_mask=True, return_tensors="pt"
    )
    features = inputs.input_features.to(model.device, dtype=model.dtype)
    generated = model.generate(
        input_features=features,
        attention_mask=inputs.attention_mask.to(model.device),
        language="en",
        task="transcribe",
        return_timestamps=False,
        do_sample=False,
        num_beams=1,
        return_dict_in_generate=True,
        output_scores=True,
    )
    texts = processor.batch_decode(generated.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if not generated.scores:
        return [(text, None) for text in texts]
    scores = model.compute_transition_scores(
        generated.sequences, tuple(score.float() for score in generated.scores), normalize_logits=True
    )
    emitted = generated.sequences[:, -scores.shape[1] :]
    lexical = emitted < processor.tokenizer.eos_token_id
    confidence = [
        float(values[mask].mean()) if mask.any() else None for values, mask in zip(scores, lexical, strict=True)
    ]
    return list(zip(texts, confidence, strict=True))


def normalize_text(processor, text):
    return processor.tokenizer.normalize(text.replace("’", "'").replace("‘", "'"))


@torch.inference_mode()
def transcribe_evidence(processor, model, audio):
    samples = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
    prediction = model(samples.to(model.device)).logits.argmax(dim=-1)
    return processor.batch_decode(prediction)[0].strip()


def write_text(path, text):
    pending = path.with_suffix(".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def audit_counterfactuals(rows, processor):
    pairs = []
    seen = set()
    for kind, target in (("entity", AUDIT_SIZE // 2), ("number", AUDIT_SIZE), ("entity", AUDIT_SIZE)):
        for row in rows:
            if len(pairs) >= target:
                break
            if row["audio_id"] in seen:
                continue
            variant = counterfactual(row, kind)
            if variant is None:
                continue
            before, after = row["draft"], variant["draft"]
            standard_wer = normalized_wer(
                normalize_text(processor, after), normalize_text(processor, row["reference"])
            )
            if not standard_wer:
                continue
            label = Label.model_validate({**variant["label"], "wer": standard_wer})
            change = label.edits[0]
            first, stop = variant["original_span"]
            if (
                first != change.draft_span[0]
                or before[:first] + change.draft_text + before[stop:] != after
                or any(variant[key] != row[key] for key in ("audio", "audio_sha256", "reference", "evidence"))
            ):
                raise ValueError("A counterfactual changed evidence or more than its intended draft span.")
            pairs.append({**variant, "label": label.model_dump()})
            seen.add(row["audio_id"])
    return pairs


def infer(corpus, manifest, whisper_processor, split):
    whisper_id, whisper_rev = WHISPER
    wav_id, wav_rev = WAV2VEC
    whisper_model = WhisperForConditionalGeneration.from_pretrained(
        whisper_id, revision=whisper_rev, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    wav_processor = Wav2Vec2Processor.from_pretrained(wav_id, revision=wav_rev)
    wav_model = Wav2Vec2ForCTC.from_pretrained(wav_id, revision=wav_rev, device_map={"": 0}).eval()

    rows = []
    for first in range(0, len(manifest), 8):
        batch = manifest[first : first + 8]
        audio = [read_audio(corpus, row) for row in batch]
        drafts = transcribe_drafts(whisper_processor, whisper_model, audio)
        for source, samples, (draft, logprob) in zip(batch, audio, drafts, strict=True):
            rows.append(
                {
                    "audio_id": source["audio_id"],
                    "audio": source["audio"],
                    "audio_sha256": source["audio_sha256"],
                    "duration_seconds": source["duration_seconds"],
                    "draft": draft.strip(),
                    "reference": source["raw_text"],
                    "evidence": transcribe_evidence(wav_processor, wav_model, samples),
                    "whisper_mean_token_logprob": logprob,
                }
            )
        if len(rows) % 40 == 0:
            sys.stdout.write(f"Transcribed {len(rows)}/{len(manifest)} {split} clips.\n")
            sys.stdout.flush()
    return rows


def pilot(corpus, output, offset, limit, relabel, split="train"):
    transformers_logging.set_verbosity_warning()
    manifest_key = f"{split}_manifest_sha256"
    raw_manifest = (corpus / f"{split}.jsonl").read_bytes()
    manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
    lines = raw_manifest.splitlines()[offset : offset + limit]
    if len(lines) != limit:
        raise ValueError(f"Expected {limit} {split} rows from offset {offset}, found {len(lines)}.")
    manifest = [json.loads(line) for line in lines]
    if any(not row["audio"].startswith(f"audio/{split}/") for row in manifest):
        raise ValueError(f"The {split} manifest contains audio from another split.")
    whisper_id, whisper_rev = WHISPER
    wav_id, wav_rev = WAV2VEC
    whisper_processor = WhisperProcessor.from_pretrained(whisper_id, revision=whisper_rev)
    if relabel:
        prior = json.loads((output / "report.json").read_text())
        if prior[manifest_key] != manifest_sha or prior["offset"] != offset or prior["clips"] != limit:
            raise ValueError(f"Saved hypotheses do not match this {split} manifest and slice.")
        if prior["whisper"] != {"model": whisper_id, "revision": whisper_rev} or prior["evidence"] != {
            "model": wav_id,
            "revision": wav_rev,
        }:
            raise ValueError("Saved hypotheses were generated using different ASR models.")
        rows = [json.loads(line) for line in (output / "labels.jsonl").read_text().splitlines()]
    else:
        rows = infer(corpus, manifest, whisper_processor, split)

    for row, source in zip(rows, manifest, strict=True):
        if row["audio_id"] != source["audio_id"] or row["audio_sha256"] != source["audio_sha256"]:
            raise ValueError("A pilot hypothesis is attached to the wrong VoxPopuli clip.")
        draft, reference = row["draft"], source["raw_text"]
        standard_wer = normalized_wer(
            normalize_text(whisper_processor, draft), normalize_text(whisper_processor, reference)
        )
        label = label_draft(draft, reference, row["evidence"], standard_wer=standard_wer)
        verify_label(label, draft, reference, standard_wer=standard_wer)
        equivalent_raw_edits = standard_wer == 0 and (
            [token.normalized for token in tokens(draft)] != [token.normalized for token in tokens(reference)]
        )
        row.update(
            reference=reference,
            whisper_normalized_text_match=standard_wer == 0,
            normalization_equivalent_raw_edits=equivalent_raw_edits,
            label=label.model_dump(),
        )

    variants = audit_counterfactuals(rows, whisper_processor) if split == "train" else []
    counts = Counter(row["label"]["decision"] for row in rows)
    report = {
        "pilot": "COMPLETE",
        "training_data_gate": "REVIEW_REQUIRED",
        manifest_key: manifest_sha,
        "offset": offset,
        "clips": len(rows),
        "counts": dict(counts),
        "median_normalized_wer": statistics.median(row["label"]["wer"] for row in rows),
        "empty_drafts": sum(not row["draft"] for row in rows),
        "empty_evidence": sum(not row["evidence"] for row in rows),
        "normalization_equivalent_raw_edits": sum(row["normalization_equivalent_raw_edits"] for row in rows),
        "unlocalized_errors": sum(row["label"]["wer"] > 0 and not row["label"]["edits"] for row in rows),
        "counterfactuals_checked": len(variants),
        "counterfactual_counts": dict(Counter(row["counterfactual_kind"] for row in variants)),
        "listening_audit": "PENDING",
        "word_timestamps": "PENDING_ALIGNMENT",
        "whisper": {"model": whisper_id, "revision": whisper_rev},
        "evidence": {"model": wav_id, "revision": wav_rev},
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("labels.jsonl", rows), ("counterfactual-audit.jsonl", variants)):
        write_text(
            output / name, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records)
        )
    write_text(output / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--split", choices=("train", "dev", "test", "fresh"), default="train")
    parser.add_argument("--relabel", action="store_true", help="Reuse stored ASR hypotheses.")
    args = parser.parse_args()
    if args.offset < 0 or args.limit < 1:
        parser.error("offset must be non-negative and limit must be positive")
    pilot(args.corpus, args.output, args.offset, args.limit, args.relabel, args.split)
