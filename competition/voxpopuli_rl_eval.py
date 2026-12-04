"""Compare a verifier-trained adapter with the frozen development rankings."""

import argparse
import json
import sys
from pathlib import Path

from voxpopuli_baselines import parse_audit, read_generation, read_rows, resolve_audit_strict, run
from voxpopuli_test_score import compare_rankings


def evaluate(manifest, labels_path, shard):
    result = run(manifest, labels_path, [shard])
    labels, digest = read_rows(labels_path)
    outputs, metadata = read_generation([shard], labels, digest)
    require_draft_text = resolve_audit_strict(metadata)
    positives = {row["audio_id"] for row in labels if row["label"]["wer"] > 0}
    whisper = {row["audio_id"]: -row["whisper_mean_token_logprob"] for row in labels}
    risk = {}
    for row in labels:
        clip = row["audio_id"]
        _, _, audit = parse_audit(
            outputs[clip]["raw_output"], row["draft"], require_draft_text=require_draft_text
        )
        risk[clip] = audit.risk_score if audit is not None else -1.0
    _, hybrid, paired = compare_rankings(whisper, risk, positives)
    return {**result, "nemotron_with_whisper_tiebreak": hybrid, "paired_vs_whisper": paired}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("generation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = json.dumps(evaluate(args.manifest, args.labels, args.generation), indent=2, allow_nan=False) + "\n"
    args.output.write_text(text)
    sys.stdout.write(text)
