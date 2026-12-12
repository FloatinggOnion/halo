"""Evaluate a Transcribe checkpoint on the frozen natural and protected examples."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import transcribe_baseline
import voxpopuli_fresh
from huggingface_hub import snapshot_download
from transformers import set_seed
from voxpopuli_baselines import rank_metrics, read_generation, read_rows
from voxpopuli_fresh_score import decision_scores
from voxpopuli_pilot import write_text

FRESH_CLIPS = 1_000
PROTECTED_PAIRS = 41
NATURAL_BATCH_SIZE = 8
NATURAL_MANIFEST = "fresh.jsonl"
NATURAL_LABELS = "phase2-fresh/0-1000/labels.jsonl"
FROZEN_PAIRS = "phase4/fresh/pairs.jsonl"
CORPUS_FILES = [NATURAL_MANIFEST, NATURAL_LABELS, FROZEN_PAIRS, "audio/fresh/*.wav"]
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors"]


def resolve_input(source: str, repo_type: str, files: list[str]) -> Path:
    if not source.startswith("hub:"):
        return Path(source).resolve()

    repo_id, separator, revision = source.removeprefix("hub:").partition("@")
    if not separator or not revision:
        raise ValueError("Use hub:owner/repo@revision to pin a public input.")
    return Path(snapshot_download(repo_id, repo_type=repo_type, revision=revision, allow_patterns=files, token=False))


def load_frozen_labels(corpus: Path):
    manifest, manifest_sha = read_rows(corpus / NATURAL_MANIFEST)
    labels, labels_sha = read_rows(corpus / NATURAL_LABELS)
    pairs, pairs_sha = voxpopuli_fresh.load_pairs(corpus / FROZEN_PAIRS)
    if len(labels) != FRESH_CLIPS or len(pairs) != PROTECTED_PAIRS:
        raise ValueError(f"Expected {FRESH_CLIPS} natural clips and {PROTECTED_PAIRS} protected pairs.")

    by_clip = {row["audio_id"]: row for row in labels}
    if len(by_clip) != len(labels) or len(manifest) != len(labels):
        raise ValueError("Expected a matching manifest and unique natural clips.")
    audio_fields = ("audio_id", "audio", "audio_sha256")
    for source, row in zip(manifest, labels, strict=True):
        if any(source[field] != row[field] for field in audio_fields) or source["raw_text"] != row["reference"]:
            raise ValueError("Natural labels differ from the frozen manifest.")
    for pair in pairs:
        clean = pair["clean"]
        if clean != by_clip.get(clean["audio_id"]) or pair["altered"]["audio"] != clean["audio"]:
            raise ValueError("A protected pair differs from its natural recording or labels.")
    return labels, labels_sha, manifest_sha, pairs_sha


def run(corpus: Path, output: Path, seed: int, adapter: Path | None = None) -> dict:
    """Run greedy generation and score every frozen example for one checkpoint."""
    started = perf_counter()
    labels, labels_sha, manifest_sha, pairs_sha = load_frozen_labels(corpus)
    checkout = Path(__file__).resolve().parents[1]
    if (checkout / "pyproject.toml").is_file() and output.resolve().is_relative_to(checkout):
        raise ValueError("Choose an output directory outside the checkout.")
    output.mkdir(parents=True)
    set_seed(seed)

    paired = output / "paired"
    natural = output / "natural"
    voxpopuli_fresh.run(corpus, paired, adapter)
    transcribe_baseline.run(
        corpus,
        corpus / NATURAL_LABELS,
        natural,
        offset=0,
        limit=FRESH_CLIPS,
        batch_size=NATURAL_BATCH_SIZE,
        adapter=adapter,
        split="fresh",
    )

    generations, metadata = read_generation([natural], labels, labels_sha)
    paired_metrics = json.loads((paired / "metrics.json").read_text())
    fingerprint_fields = ("model", "revision", "prompt_sha256", "adapter_sha256", "adapter_config_sha256")
    if (
        paired_metrics["pairs"] != PROTECTED_PAIRS
        or paired_metrics["pairs_sha256"] != pairs_sha
        or any(paired_metrics.get(field) != metadata.get(field) for field in fingerprint_fields)
    ):
        raise ValueError("Paired and natural evaluation inputs or checkpoint metadata differ.")

    scores = decision_scores(generations)
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("Every natural clip needs a finite decision score.")
    positives = {row["audio_id"] for row in labels if row["label"]["wer"] > 0}
    counts = paired_metrics["counts"]
    summary = {
        "seed": seed,
        "generation": metadata,
        "manifest_sha256": manifest_sha,
        "pairs_sha256": pairs_sha,
        "clips": len(labels),
        "reference_disagreements": len(positives),
        "decision_log_odds": rank_metrics(scores, positives),
        "protected_pairs": paired_metrics["pairs"],
        "safe_pairs": counts["paired_safe_flip"],
        "exact_altered_spans": counts["altered_exact_span"],
        "altered_auto_fixes": counts["altered_auto_fix"],
        "elapsed_seconds": perf_counter() - started,
    }
    write_text(output / "metrics.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="Directory or hub:owner/dataset@revision.")
    parser.add_argument("--adapter", help="Directory or hub:owner/model@revision. Omit for the base checkpoint.")
    parser.add_argument("--output", required=True, type=Path, help="New directory outside the checkout.")
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer.")

    corpus = resolve_input(args.corpus, "dataset", CORPUS_FILES)
    adapter = resolve_input(args.adapter, "model", ADAPTER_FILES) if args.adapter else None
    summary = run(corpus, args.output, args.seed, adapter)
    sys.stdout.write(json.dumps(summary, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
