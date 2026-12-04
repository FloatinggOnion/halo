"""Verify the training-label shards and collect unreviewed natural fixes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from transformers import WhisperProcessor
from voxpopuli_baselines import confirmed_auto_fix, parse_audit, read_rows
from voxpopuli_labels import Label, counterfactual, label_draft, normalized_wer, verify_label
from voxpopuli_pilot import WHISPER, normalize_text


def verify_training_label(row, processor):
    standard_wer = normalized_wer(
        normalize_text(processor, row["draft"]), normalize_text(processor, row["reference"])
    )
    expected = label_draft(row["draft"], row["reference"], row["evidence"], standard_wer=standard_wer)
    label = Label.model_validate(row["label"])
    if label != expected:
        raise ValueError(f"The stored label does not match its draft, reference and evidence: {row['audio_id']}.")
    verify_label(label, row["draft"], row["reference"], standard_wer=standard_wer)


def collect(manifest_path, shards, verdicts_path):
    processor = WhisperProcessor.from_pretrained(*WHISPER)
    manifest, manifest_sha = read_rows(manifest_path)
    verdicts = {}
    if verdicts_path is not None:
        reviews, _ = read_rows(verdicts_path)
        verdicts = {row["audio_id"]: row["verdict"] for row in reviews}
        if len(verdicts) != len(reviews) or set(verdicts.values()) - {"reference", "draft", "unclear"}:
            raise ValueError("Listening verdicts must be unique and use reference, draft or unclear.")

    by_id = {}
    counts = Counter()
    auto_reviews = Counter()
    candidates = []
    model_ids = None
    for shard in shards:
        report = json.loads((shard / "report.json").read_text())
        labels, _ = read_rows(shard / "labels.jsonl")
        offset, count = report["offset"], report["clips"]
        sources = manifest[offset : offset + count]
        models = (report["whisper"], report["evidence"])
        if report["train_manifest_sha256"] != manifest_sha or (model_ids is not None and model_ids != models):
            raise ValueError(f"Manifest or ASR settings differ in {shard}.")
        if offset < 0 or not count or len(sources) != count or len(labels) != count:
            raise ValueError(f"Label count differs in {shard}.")
        model_ids = models
        for source, row in zip(sources, labels, strict=True):
            clip = row["audio_id"]
            if (
                clip in by_id
                or any(source[key] != row[key] for key in ("audio_id", "audio", "audio_sha256"))
                or source["raw_text"] != row["reference"]
                or not row["audio"].startswith("audio/train/")
            ):
                raise ValueError(f"Duplicate or mismatched training clip: {clip}.")
            by_id[clip] = row
            verify_training_label(row, processor)
            label = Label.model_validate(row["label"])
            counts[label.decision] += 1
            if label.decision == "AUTO-FIX":
                verdict = verdicts.get(clip, "pending")
                auto_reviews[verdict] += 1
                if verdict == "pending":
                    candidates.append(row)

    if not manifest or len(by_id) != len(manifest) or verdicts.keys() - by_id.keys():
        raise ValueError("Expected complete coverage of the training manifest and listening verdicts.")
    summary = {
        "clips": len(by_id),
        "train_manifest_sha256": manifest_sha,
        "counts": dict(counts),
        "natural_auto_fix_reviews": dict(auto_reviews),
        "prior_listening_verdicts": dict(Counter(verdicts.values())),
    }
    return sorted(candidates, key=lambda row: row["audio_id"]), summary, by_id, verdicts


def training_target(row, verdict=None):
    label = row["label"]
    decision = "HUMAN_LISTEN" if verdict == "unclear" else label["decision"]
    edit = label["edits"][0] if label["edits"] and verdict != "unclear" else None
    error_span = edit["draft_span"] if edit else None
    audit = {
        "decision": decision,
        "error_span": error_span,
        "error_type": edit["kind"] if edit else "unclear" if decision == "HUMAN_LISTEN" else None,
        "proposed_fix": label["proposed_fix"] if decision == "AUTO-FIX" else None,
        "draft_text": row["draft"][slice(*error_span)] if error_span is not None else None,
        "risk_score": 0.1 if decision == "ACCEPT" else 0.9,
    }
    _, auto, parsed = parse_audit(json.dumps(audit, allow_nan=False), row["draft"], require_draft_text=True)
    confirmation = {**row, "listening_verdict": verdict}
    if parsed is None or (auto and not confirmed_auto_fix(confirmation)):
        raise ValueError(f"Invalid or unconfirmed training target: {row['audio_id']}.")
    target = {
        **{field: row[field] for field in ("audio_id", "audio", "audio_sha256", "draft")},
        "target": audit,
        "listening_verdict": verdict,
        "source": "natural",
    }
    if "fix_verification" in row:
        target["fix_verification"] = row["fix_verification"]
    return target


def supervised_targets(rows, verdicts, controls_path):
    processor = WhisperProcessor.from_pretrained(*WHISPER)
    targets = [training_target(row, verdicts.get(clip)) for clip, row in rows.items() if verdicts.get(clip) != "draft"]
    controls, digest = read_rows(controls_path)
    verified = set()
    for control in controls:
        clip = control["audio_id"]
        original = rows[clip]
        expected = counterfactual(original, control["counterfactual_kind"])
        if (
            expected is None
            or clip in verified
            or any(
                control[key] != expected[key] for key in ("draft", "audio", "audio_sha256", "reference", "evidence")
            )
            or control["label"]["decision"] != "HUMAN_LISTEN"
        ):
            raise ValueError(f"Unexpected protected training control: {clip}.")
        verify_training_label(control, processor)
        targets.append({**training_target(control, "reference"), "source": "protected_counterfactual"})
        verified.add(clip)
    return targets, digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--verdicts", type=Path)
    parser.add_argument("--reviewed-controls", type=Path)
    args = parser.parse_args()
    candidates, report, rows, verdicts = collect(args.manifest, args.shards, args.verdicts)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "candidates.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in candidates)
    )
    if args.reviewed_controls is not None:
        if candidates:
            raise ValueError("The natural automatic fixes are awaiting listening verdicts.")
        targets, digest = supervised_targets(rows, verdicts, args.reviewed_controls)
        report["training_targets"] = dict(Counter(row["target"]["decision"] for row in targets))
        report["reviewed_controls_sha256"] = digest
        (args.output / "targets.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in targets)
        )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
