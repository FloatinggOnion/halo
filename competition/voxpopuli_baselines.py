"""Score baselines and trained adapters against the same VoxPopuli development labels."""

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from itertools import groupby
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from scipy.optimize import minimize
from scipy.special import expit
from voxpopuli_labels import supports_context, tokens

SEED = 42
BUDGETS = (10, 20)
SFT_MINIMUM_JSON_VALID_RATE = 0.99


class Audit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["ACCEPT", "AUTO-FIX", "HUMAN_LISTEN"]
    error_span: list[int] | None = Field(min_length=2, max_length=2)
    error_type: Literal["substitution", "missing_word", "extra_word", "unclear"] | None
    proposed_fix: str | None
    draft_text: str | None = None
    risk_score: float = Field(ge=0, le=1)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def confirmed_auto_fix(row):
    return row.get("listening_verdict") == "reference" or row.get("fix_verification") == "independent_asr_context"


def rank_metrics(scores, positives):
    ranked = sorted(scores, key=lambda clip: (-scores[clip], clip))
    metrics = {}
    for percent in BUDGETS:
        budget = len(ranked) * percent // 100
        caught = len(positives.intersection(ranked[:budget]))
        metrics[f"recall_at_{percent}pct"] = {
            "reviewed": budget,
            "caught": caught,
            "recall": ratio(caught, len(positives)),
        }

    wins = negatives_seen = 0
    for _, tied in groupby(reversed(ranked), key=scores.__getitem__):
        group = list(tied)
        positive_count = len(positives.intersection(group))
        negative_count = len(group) - positive_count
        wins += positive_count * (negatives_seen + negative_count / 2)
        negatives_seen += negative_count
    metrics["auroc"] = ratio(wins, len(positives) * negatives_seen)
    return metrics


def fit_platt(scores, positives, ridge=1e-4):
    if ridge < 0:
        raise ValueError("Platt calibration ridge must be nonnegative.")
    keys = sorted(scores)
    values = np.array([scores[key] for key in keys], dtype=np.float64)
    outcomes = np.array([key in positives for key in keys], dtype=np.float64)
    if not np.isfinite(values).all() or len(set(outcomes.tolist())) != 2:
        raise ValueError("Platt calibration needs finite scores and both outcome classes.")

    def objective(parameters):
        slope, intercept = parameters
        logits = slope * values + intercept
        loss = np.mean(np.logaddexp(0, logits) - outcomes * logits) + ridge * slope**2
        residual = expit(logits) - outcomes
        gradient = np.array(
            [np.mean(residual * values) + 2 * ridge * slope, np.mean(residual)]
        )
        return loss, gradient

    result = minimize(objective, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=((0, None), (None, None)))
    if not result.success:
        raise RuntimeError(f"Platt calibration failed: {result.message}.")
    return {
        "slope": float(result.x[0]),
        "intercept": float(result.x[1]),
        "ridge": ridge,
        "rows": len(keys),
        "positive_rows": int(outcomes.sum()),
    }


def apply_platt(scores, parameters):
    return {
        key: float(expit(parameters["slope"] * score + parameters["intercept"]))
        for key, score in scores.items()
    }


def calibration_metrics(probabilities, positives):
    keys = sorted(probabilities)
    predicted = np.array([probabilities[key] for key in keys], dtype=np.float64)
    outcomes = np.array([key in positives for key in keys], dtype=np.float64)
    clipped = np.clip(predicted, 1e-7, 1 - 1e-7)
    bins = np.minimum((predicted * 10).astype(int), 9)
    ece = 0.0
    for index in range(10):
        selected = bins == index
        if selected.any():
            ece += selected.mean() * abs(predicted[selected].mean() - outcomes[selected].mean())
    return {
        "brier_score": float(np.mean((predicted - outcomes) ** 2)),
        "log_loss": float(-np.mean(outcomes * np.log(clipped) + (1 - outcomes) * np.log(1 - clipped))),
        "expected_calibration_error": float(ece),
    }


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def resolve_audit_strict(metadata):
    schema = metadata.get("audit_schema", 1)
    if not isinstance(schema, int) or isinstance(schema, bool) or schema not in (1, 2):
        raise ValueError(f"Unknown audit schema: {schema!r}.")
    return schema == 2


def parse_audit(raw, draft, require_draft_text=False):
    try:
        value = json.loads(raw, parse_constant=reject_constant)
    except ValueError:
        return False, False, None
    auto = isinstance(value, dict) and value.get("decision") == "AUTO-FIX"
    has_draft_text = isinstance(value, dict) and "draft_text" in value
    if require_draft_text and isinstance(value, dict) and not has_draft_text:
        return True, auto, None
    try:
        audit = Audit.model_validate(value)
    except ValidationError:
        return True, auto, None
    expected_draft_text = None
    if audit.error_span is not None:
        start, end = audit.error_span
        if not 0 <= start <= end <= len(draft):
            return True, auto, None
        if audit.error_type in ("substitution", "extra_word") and start == end:
            return True, auto, None
        if audit.error_type == "missing_word" and start != end:
            return True, auto, None
        expected_draft_text = draft[start:end]
    if has_draft_text:
        if audit.draft_text != expected_draft_text:
            return True, auto, None
        if audit.error_type in ("substitution", "extra_word") and not audit.draft_text:
            return True, auto, None
        if audit.error_type == "missing_word" and audit.draft_text != "":
            return True, auto, None
    if audit.decision == "ACCEPT" and any(
        field is not None for field in (audit.error_span, audit.error_type, audit.proposed_fix, audit.draft_text)
    ):
        return True, auto, None
    if auto:
        if not audit.proposed_fix or not audit.proposed_fix.strip() or audit.error_span is None:
            return True, auto, None
        if audit.error_type != "substitution":
            return True, auto, None
    elif audit.proposed_fix is not None:
        return True, auto, None
    return True, auto, audit


def supported_fix(audit, row):
    if audit is None or audit.proposed_fix is None:
        return False
    proposed = [word.normalized for word in tokens(audit.proposed_fix)]
    reference = tokens(row["reference"])
    for span in row["label"]["edits"]:
        if span["kind"] != "substitution" or span["draft_span"] != audit.error_span:
            continue
        for index, token in enumerate(reference):
            if [token.start, token.end] == span["reference_span"] and proposed == [token.normalized]:
                return supports_context(tokens(row["evidence"]), reference, index)
    return False


def score_audits(scores, rows, positives, require_draft_text=False):
    risk = {}
    totals = Counter()
    for clip, row in rows.items():
        json_valid, auto, audit = parse_audit(
            scores[clip]["raw_output"], row["draft"], require_draft_text=require_draft_text
        )
        risk[clip] = audit.risk_score if audit is not None else -1.0
        totals["json_valid"] += json_valid
        totals["schema_valid"] += audit is not None
        totals["auto_fixes"] += auto
        totals["supported"] += auto and supported_fix(audit, row)
        actual = {tuple(edit["draft_span"]) for edit in row["label"]["edits"][:1]}
        predicted = {tuple(audit.error_span)} if audit is not None and audit.error_span is not None else set()
        totals["expected_spans"] += len(actual)
        totals["predicted_spans"] += len(predicted)
        totals["matched_spans"] += len(actual & predicted)
    unsupported = totals["auto_fixes"] - totals["supported"]
    return {
        **rank_metrics(risk, positives),
        "json_valid_count": totals["json_valid"],
        "json_valid_rate": ratio(totals["json_valid"], len(rows)),
        "schema_valid_count": totals["schema_valid"],
        "schema_valid_rate": ratio(totals["schema_valid"], len(rows)),
        "span_f1": ratio(2 * totals["matched_spans"], totals["expected_spans"] + totals["predicted_spans"]),
        "reference_spans": totals["expected_spans"],
        "predicted_spans": totals["predicted_spans"],
        "matched_spans": totals["matched_spans"],
        "auto_fix_count": totals["auto_fixes"],
        "corroborated_fixes": totals["supported"],
        "uncorroborated_fixes": unsupported,
        "uncorroborated_fix_rate": ratio(unsupported, totals["auto_fixes"]),
    }


def read_rows(path):
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.splitlines()], hashlib.sha256(raw).hexdigest()


def read_generation(shards, labels, labels_sha):
    by_clip = {}
    common = None
    for shard in shards:
        metadata = json.loads((shard / "generation.json").read_text())
        generated, _ = read_rows(shard / "outputs.jsonl")
        offset, limit = metadata.pop("offset"), metadata.pop("limit")
        resolve_audit_strict(metadata)
        if metadata["labels_sha256"] != labels_sha or (common is not None and metadata != common):
            raise ValueError(f"Generation metadata differs in {shard}.")
        common = metadata
        expected = labels[offset : offset + limit]
        if offset < 0 or limit < 1 or len(expected) != len(generated) or len(generated) != limit:
            raise ValueError(f"Incorrect output count in {shard}.")
        for result, source in zip(generated, expected, strict=True):
            clip = result["audio_id"]
            if clip != source["audio_id"] or result["audio_sha256"] != source["audio_sha256"] or clip in by_clip:
                raise ValueError(f"Generation outputs have a missing, duplicate or mismatched clip: {clip}.")
            by_clip[clip] = result
    if len(by_clip) != len(labels):
        raise ValueError("Generation must cover every development clip.")
    return by_clip, common


def run(manifest_path, labels_path, shards, split="dev"):
    labels, labels_sha = read_rows(labels_path)
    manifest, manifest_sha = read_rows(manifest_path)
    by_clip = {row["audio_id"]: row for row in labels}
    for source, row in zip(manifest, labels, strict=True):
        if (
            any(source[field] != row[field] for field in ("audio_id", "audio", "audio_sha256"))
            or source["raw_text"] != row["reference"]
            or not row["audio"].startswith(f"audio/{split}/")
        ):
            raise ValueError("Labels do not match the manifest split.")
    if len(by_clip) != len(labels) or not labels:
        raise ValueError("Expected unique labeled development clips.")
    generated, metadata = read_generation(shards, labels, labels_sha)
    positives = {clip for clip, row in by_clip.items() if row["label"]["wer"] > 0}
    confidence = {clip: -row["whisper_mean_token_logprob"] for clip, row in by_clip.items()}
    if not all(map(math.isfinite, confidence.values())):
        raise ValueError("Every development clip needs a finite Whisper confidence.")
    rng = random.Random(SEED)
    random_scores = {clip: rng.random() for clip in sorted(by_clip)}
    random_metrics = rank_metrics(random_scores, positives)
    confidence_metrics = rank_metrics(confidence, positives)
    whisper_caught = confidence_metrics["recall_at_10pct"]["caught"]
    transcribe_metrics = score_audits(
        generated, by_clip, positives, require_draft_text=resolve_audit_strict(metadata)
    )
    gate = "PASS" if whisper_caught > random_metrics["recall_at_10pct"]["caught"] else "REVIEW_REQUIRED"
    if "adapter_sha256" in metadata:
        sufficient_json = transcribe_metrics["json_valid_rate"] >= SFT_MINIMUM_JSON_VALID_RATE
        beats_whisper = transcribe_metrics["recall_at_10pct"]["caught"] > whisper_caught
        gate = "PASS" if sufficient_json and beats_whisper else "REVIEW_REQUIRED"
        auditor_results = {
            "tuned_transcribe": transcribe_metrics,
            "sft_gate": {
                "status": gate,
                "minimum_json_valid_rate": SFT_MINIMUM_JSON_VALID_RATE,
                "minimum_caught_at_10pct": whisper_caught + 1,
            },
        }
    else:
        auditor_results = {"untuned_transcribe": transcribe_metrics}
    return {
        "gate": gate,
        "clips": len(by_clip),
        "reference_disagreements": len(positives),
        "random_seed": SEED,
        "manifest_sha256": manifest_sha,
        "generation": metadata,
        "random": random_metrics,
        "whisper_confidence": confidence_metrics,
        **auditor_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.manifest, args.labels, args.shards), indent=2, allow_nan=False) + "\n"
    args.output.write_text(result)
    sys.stdout.write(result)
