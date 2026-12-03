"""Compare the two frozen review rankings on the VoxPopuli test split."""

import argparse
import json
import math
import sys
from pathlib import Path

from voxpopuli_baselines import BUDGETS, parse_audit, rank_metrics, ratio, read_generation, read_rows, score_audits

TEST_CLIPS = 1500
TEST_MANIFEST_SHA = "d337d5302f2ebde8187004dd8e608696eeacfcc59165c2218345fab115aa2ea2"
FROZEN_GENERATION = {
    "adapter_sha256": "b24729f63355fd3e16cd6c87e3c3c082efef4a2f9643a7595581ee8161e84a3f",
    "adapter_config_sha256": "138b4238a191e56882ea3f6843181a0b9c78affa3792f8637f0a27cc19d1f7f6",
    "prompt_sha256": "bce67fa0380910d360c2018874b1974606d4bb11f55d4c018e5a4752f77ae1fe",
}


def compare_rankings(whisper, nemotron, positives):
    pairs = {clip: (nemotron[clip], score) for clip, score in whisper.items()}
    levels = {pair: index for index, pair in enumerate(sorted(set(pairs.values())))}
    hybrid = {clip: levels[pair] for clip, pair in pairs.items()}
    whisper_order = sorted(whisper, key=lambda clip: (-whisper[clip], clip))
    hybrid_order = sorted(hybrid, key=lambda clip: (-hybrid[clip], clip))
    paired = {}
    for percent in BUDGETS:
        budget = len(whisper) * percent // 100
        whisper_caught = positives.intersection(whisper_order[:budget])
        hybrid_caught = positives.intersection(hybrid_order[:budget])
        difference = len(hybrid_caught) - len(whisper_caught)
        paired[f"at_{percent}pct"] = {
            "caught_only_by_hybrid": len(hybrid_caught - whisper_caught),
            "caught_only_by_whisper": len(whisper_caught - hybrid_caught),
            "caught_difference": difference,
            "recall_difference": ratio(difference, len(positives)),
        }
    return rank_metrics(whisper, positives), rank_metrics(hybrid, positives), paired


def run(manifest_path, labels_path, shards):
    manifest, manifest_sha = read_rows(manifest_path)
    labels, labels_sha = read_rows(labels_path)
    if manifest_sha != TEST_MANIFEST_SHA or len(manifest) != TEST_CLIPS or len(labels) != TEST_CLIPS:
        raise ValueError("Expected the frozen 1,500-clip VoxPopuli test manifest and labels.")
    rows = {row["audio_id"]: row for row in labels}
    if len(rows) != TEST_CLIPS:
        raise ValueError("Expected unique labeled test clips.")
    for source, row in zip(manifest, labels, strict=True):
        if (
            any(source[field] != row[field] for field in ("audio_id", "audio", "audio_sha256"))
            or source["raw_text"] != row["reference"]
            or not row["audio"].startswith("audio/test/")
        ):
            raise ValueError("Test labels do not match the ordered manifest.")

    generated, metadata = read_generation(shards, labels, labels_sha)
    if any(metadata.get(field) != expected for field, expected in FROZEN_GENERATION.items()):
        raise ValueError("Generation differs from the frozen checkpoint or prompt.")
    positives = {clip for clip, row in rows.items() if row["label"]["wer"] > 0}
    whisper = {clip: -row["whisper_mean_token_logprob"] for clip, row in rows.items()}
    if not all(map(math.isfinite, whisper.values())):
        raise ValueError("Every test clip needs a finite Whisper confidence.")
    nemotron = {}
    for clip, row in rows.items():
        _, _, audit = parse_audit(generated[clip]["raw_output"], row["draft"])
        nemotron[clip] = audit.risk_score if audit is not None else -1.0

    whisper_metrics, hybrid_metrics, paired = compare_rankings(whisper, nemotron, positives)
    diagnostics = score_audits(generated, rows, positives)
    for key in ("auroc", *(f"recall_at_{percent}pct" for percent in BUDGETS)):
        del diagnostics[key]
    return {
        "split": "test",
        "clips": TEST_CLIPS,
        "reference_disagreements": len(positives),
        "manifest_sha256": manifest_sha,
        "generation": metadata,
        "whisper_confidence": whisper_metrics,
        "nemotron_with_whisper_tiebreak": hybrid_metrics,
        "paired_differences": paired,
        "audit_diagnostics": diagnostics,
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
