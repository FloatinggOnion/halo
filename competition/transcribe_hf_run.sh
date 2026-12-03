#!/usr/bin/env bash
# Train and score the VoxPopuli auditor in the Halo 1.3.0 Hopper image.
set -euo pipefail

bucket=/bucket
code="$bucket/code"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
output="$bucket/runs"
export PYTHONPATH=/workspace
export HF_HOME="$scratch/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1

targets="$scratch/phase4/targets/targets.jsonl"
dev_labels="$scratch/phase2-dev/0-1500/labels.jsonl"

generate() {
  python "$code/transcribe_baseline.py" "$scratch" "$dev_labels" "$2" \
    --offset 0 --limit "$3" --batch-size 8 --adapter "$1"
}

case "${1:-}" in
  pilot)
    tar -xzf "$bucket/inputs/pilot.tar.gz" -C "$scratch"
    python "$code/transcribe_sft.py" "$scratch" "$targets" "$output/pilot" --pilot
    ;;
  eval-pilot)
    tar -xzf "$bucket/inputs/dev.tar.gz" -C "$scratch"
    generate "$output/pilot/checkpoint-3" "$output/pilot-eval" 2
    ;;
  train)
    train="$output/sft"
    if [[ -e "$train/report.json" ]] || compgen -G "$train/checkpoint-*" >/dev/null; then
      echo "The training output already contains a checkpoint or report." >&2
      exit 1
    fi
    tar -xzf "$bucket/inputs/train.tar.gz" -C "$scratch"
    python "$code/transcribe_sft.py" "$scratch" "$targets" "$train"
    tar -xzf "$bucket/inputs/dev.tar.gz" -C "$scratch"
    mapfile -t checkpoints < <(printf '%s\n' "$train"/checkpoint-* | sort -V)
    for adapter in "${checkpoints[@]}"; do
      evaluation="$output/eval/$(basename "$adapter")"
      generate "$adapter" "$evaluation" 1500
      python "$code/voxpopuli_baselines.py" "$scratch/dev.jsonl" "$dev_labels" "$evaluation/metrics.json" "$evaluation"
    done
    ;;
  *)
    echo "Use pilot, eval-pilot, or train." >&2
    exit 2
    ;;
esac
