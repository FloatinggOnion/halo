# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`
- Best-use tracks: None
- Team lead: @FloatinggOnion
- Public submission branch: `work`
- [Writeup](https://huggingface.co/spaces/FloatinggOnion/nemotron-transcribe-review) · [X post](https://x.com/floatinggonion/status/2132234831211762031) · [OpenCode trajectories](opencode-trajectories.tar.gz) · [Codex trajectories](codex-trajectories.tar.gz)

## What changed and why

The auditor takes a recording and draft transcript and returns a routing decision, a risk score,
and an error span and proposed edit where supported. We trained the shared language attention
adapter with Halo SFT on reviewed VoxPopuli drafts, then fine-tuned it on responses selected by a
verifier. A protected name or number swap should send an otherwise clean recording to listening.

## Result

The adapter surfaced 100 reference disagreements in 100 reviews. Untuned Transcribe
surfaced 73 and Whisper confidence surfaced 81. The frozen VoxPopuli English split had
1,000 recordings and 629 reference disagreements. Both Transcribe arms agreed across three
greedy evaluation repeats on one H200 in Halo 1.3.0. A safe pair requires accepting the original
draft and sending the altered draft to listening.

| Metric | Untuned Transcribe | Adapter |
|---|---:|---:|
| Disagreements caught in 100 reviews | 73 | 100 |
| Disagreements caught in 200 reviews | 148 | 196 |
| Natural ranking AUROC | 0.6190611889834975 | 0.88354852394808 |
| Clean drafts accepted out of 41 | 32 | 38 |
| Altered drafts sent to listening out of 41 | 0 | 29 |
| Safe decision flips out of 41 | 0 | 28 |
| Exact altered spans out of 41 | 0 | 4 |
| Altered drafts marked AUTO-FIX out of 41 | 18 | 0 |
| Clean drafts marked AUTO-FIX out of 41 | 9 | 0 |

## How to reproduce

```bash
bash -c 'set -eu; root=$(mktemp -d /tmp/halo-audit-eval.XXXXXXXX); export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; corpus=hub:FloatinggOnion/voxpopuli-audio-review-fresh@d51db3a743fb7e1826e74646616086070635fcbb; adapter=hub:FloatinggOnion/nemotron-transcribe-audio-review@cc6b802b2d8e2e42f60fc007aec89f1f6552f47a; for seed in 42 43 44; do python competition/transcribe_submission_eval.py --corpus "$corpus" --output "$root/base-$seed" --seed "$seed"; python competition/transcribe_submission_eval.py --corpus "$corpus" --output "$root/shared16-$seed" --seed "$seed" --adapter "$adapter"; done'
```

Run in the Halo 1.3.0 Hopper image on one H200. The same evaluator loads the pinned
untuned model when `--adapter` is omitted. Both checkpoints reproduced all three evaluation seeds from a clean checkout using anonymous downloads. The full command took about 60 minutes. The [evaluation artifact](transcribe_submission_metrics.json) records the timings.

## What it builds on

[Nemotron Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/tree/c17667641642c4265ff2b7037dd101b7d4567634)
supplied the base model. [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli/tree/719aaef8225945c0d80b277de6c79aa42ab053d5)
supplied the recordings and references. [Whisper-small](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d)
generated the drafts and [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)
supplied independent transcripts.

## Limits

The evaluation covers short English VoxPopuli clips. The frozen split is recording- and
transcript-disjoint and shares some speakers and sessions with earlier splits. Reference
disagreements can include valid wording differences. Exact localization is incomplete.
Reviewer time savings and automatic-edit precision remain unmeasured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @FloatinggOnion, 2026-12-02
