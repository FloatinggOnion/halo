#!/usr/bin/env bash
# Train and evaluate expanded Transcribe adapters without replacing v1/v2 outputs.
set -euo pipefail

bucket=/bucket
code="$bucket/experiment-code-v3"
runs="$bucket/runs"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
export PYTHONPATH=/workspace
export HF_HOME="$scratch/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1

targets="$scratch/phase4/expanded/targets.jsonl"

usage() {
  echo "Use pilot <variant>, init <variant>, rft <variant> <seed> [groups=128], or fresh <variant> <seed>." >&2
  echo "Variants: q8, qkvo16, shared16, audio16." >&2
  exit 2
}

require_variant() {
  case "$1" in
    q8|qkvo16|shared16|audio16) ;;
    *) usage ;;
  esac
}

require_seed() {
  if [[ ! "$1" =~ ^[0-9]+$ ]]; then
    echo "The seed must be a nonnegative integer." >&2
    exit 2
  fi
}

prepare_training() {
  tar -xf "$bucket/inputs/train.tar.gz" -C "$scratch"
  mkdir -p "$(dirname "$targets")"
  cp "$bucket/inputs/expanded-targets.jsonl" "$targets"
}

method="${1:-}"
case "$method" in
  pilot)
    [[ $# -eq 2 ]] || usage
    variant="$2"
    require_variant "$variant"
    train="$runs/sft-v3-pilot/$variant"
    if [[ -e "$train" ]]; then
      echo "The v3 SFT pilot already exists: $train" >&2
      exit 1
    fi
    prepare_training
    python "$code/transcribe_sft.py" "$scratch" "$targets" "$train" --pilot --adapter-variant "$variant"
    ;;
  init)
    [[ $# -eq 2 ]] || usage
    variant="$2"
    require_variant "$variant"
    train="$runs/sft-v3/$variant"
    if [[ -e "$train" ]]; then
      echo "The v3 SFT output already exists: $train" >&2
      exit 1
    fi
    prepare_training
    python "$code/transcribe_sft.py" "$scratch" "$targets" "$train" --adapter-variant "$variant"
    ;;
  rft)
    [[ $# -eq 3 || $# -eq 4 ]] || usage
    variant="$2"
    seed="$3"
    groups="${4:-128}"
    require_variant "$variant"
    require_seed "$seed"
    if [[ ! "$groups" =~ ^[1-9][0-9]*$ ]]; then
      echo "The group count must be a positive integer." >&2
      exit 2
    fi
    mapfile -t checkpoints < <(printf '%s\n' "$runs/sft-v3/$variant"/checkpoint-* | sort -V)
    if [[ "${#checkpoints[@]}" -ne 4 ]]; then
      echo "Expected four half-epoch checkpoints for $variant, found ${#checkpoints[@]}." >&2
      exit 1
    fi
    initial="${checkpoints[2]}"
    output="$runs/rl-v3/$variant/seed-$seed"
    if [[ -e "$output" ]]; then
      echo "The v3 RFT output already exists: $output" >&2
      exit 1
    fi
    if [[ ! -f "$initial/adapter_model.safetensors" ]]; then
      echo "The initialization adapter is missing: $initial" >&2
      exit 1
    fi
    prepare_training
    python "$code/transcribe_rl.py" "$scratch" "$targets" "$initial" "$output" \
      --method best-of-eight --groups "$groups" --seed "$seed"

    tar -xf "$bucket/inputs/dev.tar.gz" -C "$scratch"
    labels="$scratch/phase2-dev/0-1500/labels.jsonl"
    python "$code/transcribe_baseline.py" "$scratch" "$labels" "$output/dev" \
      --offset 0 --limit 1500 --batch-size 8 --adapter "$output/adapter"
    python "$code/voxpopuli_rl_eval.py" "$scratch/dev.jsonl" "$labels" "$output/dev" "$output/dev/metrics.json"

    tar -xf "$bucket/inputs/test.tar.gz" -C "$scratch"
    python "$code/voxpopuli_paired.py" "$scratch" "$runs/test/labels/labels.jsonl" \
      "$output/paired" --adapter "$output/adapter"
    ;;
  fresh)
    [[ $# -eq 3 ]] || usage
    variant="$2"
    seed="$3"
    require_variant "$variant"
    require_seed "$seed"
    adapter="$runs/rl-v3/$variant/seed-$seed/adapter"
    output="$runs/fresh-v3/$variant/seed-$seed"
    if [[ -e "$output" ]]; then
      echo "The v3 fresh evaluation already exists: $output" >&2
      exit 1
    fi
    if [[ ! -f "$adapter/adapter_model.safetensors" ]]; then
      echo "The RFT adapter is missing: $adapter" >&2
      exit 1
    fi
    python "$code/voxpopuli_fresh.py" "$bucket/fresh-corpus" "$output/paired" --adapter "$adapter"
    python "$code/transcribe_baseline.py" "$bucket/fresh-corpus" \
      "$bucket/fresh-corpus/phase2-fresh/0-1000/labels.jsonl" "$output/natural" \
      --offset 0 --limit 1000 --batch-size 8 --split fresh --adapter "$adapter"
    tar -xf "$bucket/inputs/dev.tar.gz" -C "$scratch"
    python "$code/voxpopuli_fresh_score.py" "$bucket/fresh-corpus" "$output/natural" \
      "$scratch" "$runs/rl-v3/$variant/seed-$seed/dev" "$output/natural/metrics.json"
    ;;
  pref)
    [[ $# -eq 3 ]] || usage
    variant="$2"
    seed="$3"
    require_variant "$variant"
    require_seed "$seed"
    src="$runs/rl-v3/$variant/seed-$seed"
    output="$runs/pref-v3/$variant/seed-$seed"
    if [[ -e "$output" ]]; then
      echo "The preference output already exists: $output" >&2
      exit 1
    fi
    if [[ ! -f "$src/adapter/adapter_model.safetensors" ]]; then
      echo "The RFT adapter is missing: $src/adapter" >&2
      exit 1
    fi
    prepare_training
    python "$code/transcribe_pref.py" "$scratch" "$src/candidates.jsonl" "$scratch/train.jsonl" \
      "$src/adapter" "$output" --seed "$seed"
    tar -xf "$bucket/inputs/dev.tar.gz" -C "$scratch"
    labels="$scratch/phase2-dev/0-1500/labels.jsonl"
    python "$code/transcribe_baseline.py" "$scratch" "$labels" "$output/dev" \
      --offset 0 --limit 1500 --batch-size 8 --adapter "$output/adapter"
    python "$code/voxpopuli_rl_eval.py" "$scratch/dev.jsonl" "$labels" "$output/dev" "$output/dev/metrics.json"
    tar -xf "$bucket/inputs/test.tar.gz" -C "$scratch"
    python "$code/voxpopuli_paired.py" "$scratch" "$runs/test/labels/labels.jsonl" \
      "$output/paired" --adapter "$output/adapter"
    ;;
  preffresh)
    [[ $# -eq 3 ]] || usage
    variant="$2"
    seed="$3"
    require_variant "$variant"
    require_seed "$seed"
    adapter="$runs/pref-v3/$variant/seed-$seed/adapter"
    output="$runs/fresh-pref-v3/$variant/seed-$seed"
    if [[ -e "$output" ]]; then
      echo "The preference fresh evaluation already exists: $output" >&2
      exit 1
    fi
    if [[ ! -f "$adapter/adapter_model.safetensors" ]]; then
      echo "The preference adapter is missing: $adapter" >&2
      exit 1
    fi
    python "$code/voxpopuli_fresh.py" "$bucket/fresh-corpus" "$output/paired" --adapter "$adapter"
    python "$code/transcribe_baseline.py" "$bucket/fresh-corpus" \
      "$bucket/fresh-corpus/phase2-fresh/0-1000/labels.jsonl" "$output/natural" \
      --offset 0 --limit 1000 --batch-size 8 --split fresh --adapter "$adapter"
    tar -xf "$bucket/inputs/dev.tar.gz" -C "$scratch"
    python "$code/voxpopuli_fresh_score.py" "$bucket/fresh-corpus" "$output/natural" \
      "$scratch" "$runs/pref-v3/$variant/seed-$seed/dev" "$output/natural/metrics.json"
    ;;
  *)
    usage
    ;;
esac
