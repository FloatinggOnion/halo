#!/usr/bin/env bash
# Compare verifier-guided training methods in the Halo 1.3.0 Hopper image.
set -euo pipefail

bucket=/bucket
code="$bucket/experiment-code-v2"
runs="$bucket/runs"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export PYTHONPATH=/workspace
export HF_HOME="$scratch/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1

method="${1:-}"
case "$method" in
  paired)
    tar -xzf "$bucket/inputs/test.tar.gz" -C "$scratch"
    labels="$runs/test/labels/labels.jsonl"
    python "$code/voxpopuli_paired.py" "$scratch" "$labels" "$runs/paired/base"
    python "$code/voxpopuli_paired.py" "$scratch" "$labels" "$runs/paired/sft" --adapter "$runs/sft/checkpoint-2253"
    ;;
  grpo|best-of-eight)
    seed="${2:-42}"
    groups="${3:-32}"
    suite="${4:-rl-v2}"
    output="$runs/$suite/$method/seed-$seed"
    if [[ -e "$output/report.json" ]]; then
      echo "This method already has a training report." >&2
      exit 1
    fi
    tar -xzf "$bucket/inputs/train.tar.gz" -C "$scratch"
    python "$code/transcribe_rl.py" "$scratch" "$scratch/phase4/targets/targets.jsonl" \
      "$runs/sft/checkpoint-2253" "$output" --method "$method" --groups "$groups" --seed "$seed"
    tar -xzf "$bucket/inputs/dev.tar.gz" -C "$scratch"
    labels="$scratch/phase2-dev/0-1500/labels.jsonl"
    python "$code/transcribe_baseline.py" "$scratch" "$labels" "$output/dev" \
      --offset 0 --limit 1500 --batch-size 8 --adapter "$output/adapter"
    python "$code/voxpopuli_rl_eval.py" "$scratch/dev.jsonl" "$labels" "$output/dev" "$output/dev/metrics.json"
    tar -xzf "$bucket/inputs/test.tar.gz" -C "$scratch"
    python "$code/voxpopuli_paired.py" "$scratch" "$runs/test/labels/labels.jsonl" \
      "$output/paired" --adapter "$output/adapter"
    ;;
  *)
    echo "Use paired, grpo, or best-of-eight." >&2
    exit 2
    ;;
esac
