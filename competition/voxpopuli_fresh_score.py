"""Score natural fresh audits and development-fit decision calibration."""

import argparse
import json
import sys
from pathlib import Path

from voxpopuli_baselines import (
    apply_platt,
    calibration_metrics,
    fit_platt,
    rank_metrics,
    read_generation,
    read_rows,
    run,
)


def decision_scores(outputs):
    scores = {}
    for clip, row in outputs.items():
        if "decision_log_odds" not in row:
            raise ValueError("Natural calibration requires decision_log_odds in every generation.")
        scores[clip] = row["decision_log_odds"]
    return scores


def evaluate(fresh_corpus, fresh_generation, dev_corpus, dev_generation):
    fresh_labels_path = fresh_corpus / "phase2-fresh" / "0-1000" / "labels.jsonl"
    dev_labels_path = dev_corpus / "phase2-dev" / "0-1500" / "labels.jsonl"
    result = run(fresh_corpus / "fresh.jsonl", fresh_labels_path, [fresh_generation], split="fresh")
    fresh_labels, _ = read_rows(fresh_labels_path)
    dev_labels, dev_sha = read_rows(dev_labels_path)
    fresh_outputs, fresh_metadata = read_generation([fresh_generation], fresh_labels, result["generation"]["labels_sha256"])
    dev_outputs, dev_metadata = read_generation([dev_generation], dev_labels, dev_sha)
    for key in ("model", "revision", "prompt_sha256", "adapter_sha256", "adapter_config_sha256"):
        if fresh_metadata.get(key) != dev_metadata.get(key):
            raise ValueError(f"Development and fresh generation differ in {key}.")

    fresh_positives = {row["audio_id"] for row in fresh_labels if row["label"]["wer"] > 0}
    dev_positives = {row["audio_id"] for row in dev_labels if row["label"]["wer"] > 0}
    fresh_scores = decision_scores(fresh_outputs)
    parameters = fit_platt(decision_scores(dev_outputs), dev_positives)
    probabilities = apply_platt(fresh_scores, parameters)
    return {
        **result,
        "decision_log_odds": rank_metrics(fresh_scores, fresh_positives),
        "platt_calibration": {
            "parameters": parameters,
            "development_labels_sha256": dev_sha,
            "fresh": calibration_metrics(probabilities, fresh_positives),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh_corpus", type=Path)
    parser.add_argument("fresh_generation", type=Path)
    parser.add_argument("dev_corpus", type=Path)
    parser.add_argument("dev_generation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = json.dumps(
        evaluate(args.fresh_corpus, args.fresh_generation, args.dev_corpus, args.dev_generation),
        indent=2,
        allow_nan=False,
    ) + "\n"
    args.output.write_text(text)
    sys.stdout.write(text)
