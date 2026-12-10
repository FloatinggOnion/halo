# Audio annotation auditor runbook

Post-train [Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)
in Halo 1.3.0 for `ft-nemotron`. Give the model a recording, a draft transcript and any acoustic
evidence available at inference. Return a JSON decision of `ACCEPT`, `AUTO-FIX` or `HUMAN_LISTEN`,
with the affected draft span, error type, evidence-backed fix, and risk score. Include a time
interval when the audio alignment supports it.

The primary metric is error recall at a 10% human review budget. Rank every clip by risk, break
ties by clip ID, and divide the erroneous clips in the top 10% by all erroneous clips in the split.
The hallucinated-fix rate should stay below 2%. Report both the unsupported-fix count and the
number of `AUTO-FIX` predictions so the reader can judge that rate.

## Phase 0. Audio training smoke test

The smoke test pins the NVIDIA checkpoint revision and runs on one Modal H200 using the Halo
1.3.0 Hopper image. The trainer's custom collator supplies the audio features and scores only the
assistant response. Use the fixture phrase `The parcel arrives on Tuesday.` for each decision.
The selected GPU leaves room beyond the checkpoint's 67.5 GB of BF16 weights.

On macOS, generate the fixture and launch with the approved Modal profile.

```bash
fixture_dir=$(mktemp -d)
say -v Samantha -r 150 -o "$fixture_dir/fixture.aiff" 'The parcel arrives on Tuesday.'
ffmpeg -hide_banner -loglevel error -i "$fixture_dir/fixture.aiff" \
  -ar 16000 -ac 1 -c:a pcm_s16le "$fixture_dir/fixture.wav"
MODAL_PROFILE=floatinggonion MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --detach competition/transcribe_modal.py --audio "$fixture_dir/fixture.wav"
```

Gate. Require five logged optimizer steps with finite loss and finite, nonzero gradients. Verify
that the inputs contain audio tokens, the labels cover the assistant answer, and a LoRA parameter
changes. Begin corpus downloads after the job reports `"gate": "PASS"`.

Gate 0 passed on Dec 2, 2026, at commit `9cf6509e`. All five steps had finite loss and nonzero
gradient norms, and a LoRA parameter changed. The run used the reference PyTorch Mamba kernels.
[Modal run log](https://modal.com/apps/floatinggonion/main/ap-mcQBxqdCGOReabQrQNKVZZ)

## Phase 1. Data and splits

Target 12,000 training, 1,500 development, and 1,500 test utterances from
[VoxPopuli English](https://huggingface.co/datasets/facebook/voxpopuli). Group by speaker and
recording before splitting. Check exact and near-duplicate transcripts across the three splits.
Keep raw text for labels and use normalized text for word error rate.

Reserve up to 500 clips per language from the Yoruba, Hausa and French test splits of
[FLEURS](https://huggingface.co/datasets/google/fleurs). Use AfriSpeech-200 for a separate
Nigerian-accented English evaluation only if access and the intended use are permitted. Leave it
out of the required public rerun. [AfriSpeech-200 dataset card](https://huggingface.co/datasets/intronhealth/afrispeech-200)

Gate. Record the actual post-filter counts and source revisions. Check that each 2–25 second clip
decodes at 16 kHz, speakers and recordings stay within one split, and duplicate clusters stay
together. Check available word alignments on a sample before committing to timestamp scoring.
The VoxPopuli Hub English schema omits word timestamps.

### VoxPopuli ingestion

The ingestion uses a fixed hash of each speaker and recording to assign them to a split. It keeps
a clip only when both assignments agree. It selects the test and development clips first and
removes cross-split pairs with character-trigram Jaccard similarity of at least 0.85.

```bash
MODAL_PROFILE=floatinggonion MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --detach competition/voxpopuli_modal.py
```

The job reads the pinned English clip archives and writes 16 kHz mono PCM WAV files and
`train.jsonl`, `dev.jsonl` and `test.jsonl` to `data/voxpopuli-en` on the
`halo-transcribe-cache` Modal volume. Audio paths in the manifests are relative to that directory.
`report.json` records the corpus counts, revisions and overlap checks. Reruns reuse prepared clips
and rescan source archives for missing audio.

The VoxPopuli checks passed on Dec 2, 2026, at commit `0f13ca14`. The manifests contain 12,000
training, 1,500 development and 1,500 test clips. The run found zero cross-split overlaps in
speakers, recording sessions, audio checksums or transcripts at the stated similarity threshold.
[Modal run log](https://modal.com/apps/floatinggonion/main/ap-fcIh9C7Z5X7LbPDOjRR5lZ)

## Phase 2. Drafts and labels

Generate drafts with multilingual Whisper-small and align their words to the references. Use
`ACCEPT` when the draft matches the audio, `AUTO-FIX` for a minor local error with supporting evidence, and
`HUMAN_LISTEN` for ambiguous errors or changes to entities, numbers or negation. Treat WER as a
labeling input. Review samples to check whether the decision rules agree with the evidence.

Add entity and number substitutions to a subset of training drafts. Keep the recording and its
reference transcript intact. Hold out a paired counterfactual slice of up to 500 test
clips with the same error prevalence in both versions. Keep independent ASR candidates tied to
the recording.

Gate. Validate every JSON label. Audit 20 counterfactuals against the recording and review the
observed class balance before training. Score span F1 on examples with verified spans. Score
timestamp overlap only where reliable time intervals are available and report coverage.

### VoxPopuli labeling pilot

The training pilot reads the VoxPopuli training manifest. Whisper-small generates the draft and
Wav2Vec2 supplies an independent transcript. The labeler accepts equivalent text under Whisper's
English normalization and keeps raw Unicode character offsets for lexical edits. An automatic
fix requires a single minor suffix edit corroborated by the second transcript in context.

```bash
MODAL_PROFILE=floatinggonion MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --detach competition/voxpopuli_pilot_modal.py --limit 800
```

The volume directory `data/voxpopuli-en/phase2-pilot/0-800` holds the label manifest, paired
counterfactuals and report. The automated audit checks that the alternate transcript supports the
original token in context and that the counterfactual changes exactly one draft span while
preserving the audio checksum and reference. Add `--relabel` to recompute labels from the saved
drafts and evidence on a CPU.

The Dec 2 pilot returned 272 `ACCEPT`, 527 `HUMAN_LISTEN` and one `AUTO-FIX` on 800 training clips,
with median normalized WER of 5.0%. The automated audit verified 20 counterfactuals, including
13 number and seven place-name swaps.
[ASR run](https://modal.com/apps/floatinggonion/main/ap-xMB6tQRq6dEi4YNZVluxbJ) ·
[Label and span audit](https://modal.com/apps/floatinggonion/main/ap-vfMLXU0QZR95Gz8xSb5397)

The Dec 3 listening queue contains 30 saved verdicts. The reviewer heard the reference word in
all 20 counterfactuals. For the 10 natural near misses, the disputed word matched the draft in
seven clips and the reference in three. These clips were selected for single-substitution
disagreements. Keep the seven reference disagreements out of automatic correction targets.
The reviewer could not distinguish "principle" from "principles" on the sole natural auto-fix.
Its listening verdict is `HUMAN_LISTEN`. That pilot supplied zero listening-confirmed
automatic fixes.

The controlled check recovered the exact reference word for all 30 seeded inflection edits
across 18 distinct target words. All 30 protected changes stayed `HUMAN_LISTEN`: 13 numbers,
seven place names and 10 negations. The original audio, reference and independent transcript
were retained for every clip. These results measure behavior on seeded edits. Precision on
natural automatic fixes still needs to be measured.

The `controlled/` subdirectory of the pilot volume directory holds `controlled.jsonl` and
`report.json`. To regenerate them locally, download the pilot's `labels.jsonl` and
`counterfactual-audit.jsonl` into the same directory.

```bash
python competition/voxpopuli_autofix.py <pilot-dir> <output-dir>
```

Screen all 1,500 development clips for natural automatic fixes with the same ASR models and
label rules. The results are saved to `data/voxpopuli-en/phase2-dev/0-1500` on the pilot volume.
Listen to each proposed fix and record whether the audio supports it, contradicts it or is
unclear. Report the number of proposed fixes out of all clips and give the listening counts.

```bash
MODAL_PROFILE=floatinggonion MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --detach competition/voxpopuli_pilot_modal.py --split dev --limit 1500
```

The Dec 3 development run returned 545 `ACCEPT`, 955 `HUMAN_LISTEN` and zero `AUTO-FIX`
decisions. Median normalized WER was 4.5%. With zero proposals, there are no clips to audit
for automatic fixes, and precision on natural fixes remains unmeasured.
[Modal run log](https://modal.com/apps/floatinggonion/main/ap-Xo3uCqMGqRvFk3hXLGOzOf)

## Phase 3. Baselines

Evaluate seeded random ranking, ASR confidence ranking, and untuned Transcribe on the same
development set. Record recall at 10% and 20%, AUROC, span F1, JSON validity and supported fixes
for the methods that emit them. Freeze the scoring rules and tie-breaks.

Use all 1,500 VoxPopuli development clips. Treat a positive normalized WER as a reference
disagreement. The references can also contain errors. Assign uniform random scores in clip-ID
order with seed 42. For Whisper, use the negative mean token log probability. Rank larger scores
first and break ties by clip ID. AUROC gives tied scores half credit.

Give untuned Nemotron the audio and draft. Generate one JSON object with greedy decoding.
Place invalid audits after valid scores, with the same clip-ID tie-break. Score exact raw
character spans for the first reference edit, including zero-width insertion anchors.
Report syntax and schema validity separately. A proposed fix counts as corroborated when it
matches the aligned reference word and Wav2Vec2 agrees with that word in context. Count every
JSON object marked `AUTO-FIX` in the denominator, including objects with invalid audit fields.
Treat this as an ASR check. This split has zero verified time intervals.

```bash
MODAL_PROFILE=floatinggonion MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --detach competition/transcribe_baseline_modal.py
```

The GPU job writes six shards under `data/voxpopuli-en/phase3/dev` on the pilot volume. Download
the shards, the corpus manifest `dev.jsonl`, and the development labels at
`phase2-dev/0-1500/labels.jsonl`. Pass the six shard directories to the scorer in any order.

```bash
python competition/voxpopuli_baselines.py dev.jsonl labels.jsonl metrics.json \
  0-250 250-250 500-250 750-250 1000-250 1250-250
```

Gate. Verify the three reruns use identical clips. If confidence fails to beat random, inspect the
confidence signal and labels before training.

The Dec 3 run passed the baseline gate. All methods used the same 1,500 clips, with 955
reference disagreements. Whisper confidence caught 28 more disagreements than random ranking
in the first 150 reviews.

| Baseline | Recall at 10% | Recall at 20% | AUROC |
| --- | ---: | ---: | ---: |
| Seeded random | 10.68% | 21.26% | 0.5256 |
| Whisper confidence | 13.61% | 26.60% | 0.6632 |
| Untuned Nemotron Transcribe | 11.52% | 21.47% | 0.4990 |

Nemotron produced 1,500 valid JSON responses and 1,403 valid audits under the schema (93.53%).
One of 233 predicted spans matched the first reference edit, for 0.17% exact-span F1.
Zero of its 311 proposed fixes met the aligned-span and independent ASR checks. The split has
zero verified timestamps. Fix accuracy against human listening remains unmeasured.
The full score is in `data/voxpopuli-en/phase3/dev/metrics.json` on the pilot volume.
[Modal run log](https://modal.com/apps/floatinggonion/main/ap-KLZ4Jur0BGuu5Txs6ZPFBs)

## Phase 4. Supervised fine-tuning

Train through Halo with audio before the draft in the rendered prompt where the checkpoint's
template preserves that order. Use the Phase 0 loss mask and start with LoRA at a learning rate
of `1e-4` for up to two epochs. Score development checkpoints at half-epoch intervals.

The CPU preflight reused the Phase 3 prompt on two real VoxPopuli training clips. The
assistant-only loss mask retained 40 and 51 tokens. The native Nemotron template placed the
audio after the draft, matching the baseline input order.
[Modal preflight](https://modal.com/apps/floatinggonion/main/ap-VdLpC2WomNwZFKwkaYOH6M)

The full training-label scan matched all 12,000 manifest clips. It returned 4,349 `ACCEPT`,
7,639 `HUMAN_LISTEN`, and 12 provisional natural `AUTO-FIX` decisions. One of the proposed
fixes already has an unclear listening verdict. The other 11 are in `candidates.jsonl`
under `data/voxpopuli-en/phase2-pilot/train-review` on the pilot volume.
[Modal labeling run](https://modal.com/apps/floatinggonion/main/ap-imCPSwy5A2elPq5yrZuDzr)

```bash
MODAL_PROFILE=floatinggonion MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  modal run --detach competition/voxpopuli_pilot_modal.py \
  --offset 800 --limit 11200 --shard-size 1400
```

Listening resolved all 12 natural proposals with six confirmations, four draft matches, and
two unclear verdicts. The training set excludes 11 clips where listening supported the draft
word, including seven reviewed during Phase 2. It assigns the two unclear clips to
`HUMAN_LISTEN` with no span or fix and includes the 20 reviewed protected variants.
The resulting 12,009 targets contain 4,349 `ACCEPT`, 7,654 `HUMAN_LISTEN`, and six
`AUTO-FIX` examples. The listening counts describe training data. Held-out fix precision
remains unmeasured. The targets and report are in `data/voxpopuli-en/phase4/targets` on the
pilot volume.

The H200 SFT pilot ran one real example per decision. All three updates had finite losses
and nonzero gradients. The saved LoRA adapter pins the same Nemotron base revision as the
zero-shot baseline. The pilot report and checkpoint are in `data/voxpopuli-en/phase4/pilot`.
[Modal pilot](https://modal.com/apps/floatinggonion/main/ap-hN5LAS0E02DuSr4fg0nEBS)

Phase 4 uses Hugging Face Jobs with the same Halo 1.3.0 Hopper image and H200 GPU type.
The private bucket holds the training and development archives, code, and checkpoints.
The Modal export preserves the prepared WAV files and the original manifests. Copy the
archives from `data/voxpopuli-en/phase4/export` to `inputs/` in the bucket. Stage
`transcribe_hf_run.sh`, `transcribe_sft.py`, `transcribe_smoke.py`, `transcribe_baseline.py`,
`voxpopuli_pilot.py`, `voxpopuli_labels.py`, and `voxpopuli_baselines.py` under `code/`.

```bash
MODAL_PROFILE=floatinggonion modal run --detach competition/transcribe_hf_export.py
hf jobs run --detach --name halo-transcribe-sft --flavor h200 --timeout 24h --attempts 1 \
  -v hf://buckets/FloatinggOnion/halo-transcribe-phase4:/bucket \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /bucket/code/transcribe_hf_run.sh train
```

The job saves four half-epoch checkpoints under `runs/sft` and scores them on the same
1,500 development clips under `runs/eval`. The H200 startup pilot repeated the three
training steps and saved an adapter to the bucket. The evaluation pilot loaded that adapter
and generated outputs for two development clips.
[Training pilot](https://huggingface.co/jobs/FloatinggOnion/6b113264219d723235d645d7) ·
[Evaluation pilot](https://huggingface.co/jobs/FloatinggOnion/6b1136b2219d723235d65273)

Gate. Before proceeding to GRPO, require at least 99% valid JSON and beat Whisper confidence
at the same 10% review budget. On this development split, that means catching at least 131 of
955 reference disagreements in the first 150 reviews. The maximum possible recall is 15.71%.

The two-epoch run completed all 3,004 optimizer updates. Each of the four checkpoints
produced valid JSON for all 1,500 development clips. The best checkpoint by the locked
ranking was `checkpoint-2253` at 1.5 epochs. It caught 117 disagreements in the first
150 reviews, reached 28.61% exact first-span F1, and proposed zero automatic fixes. The
Phase 4 ranking gate remains unmet.

| Epoch | Caught at 10% | Caught at 20% | Exact first-span F1 |
| ---: | ---: | ---: | ---: |
| 0.5 | 110 | 222 | 23.38% |
| 1.0 | 109 | 221 | 26.99% |
| 1.5 | 117 | 231 | 28.61% |
| 2.0 | 113 | 226 | 28.16% |

The valid audits used only the two training risk values, 0.1 and 0.9. At 1.5 epochs,
1,184 clips tied at 0.9. An exploratory re-ranking of the saved development outputs used
Whisper confidence to break that tie and caught 135 disagreements. The locked score above
uses clip ID to break ties. The test split was held out during that comparison.
[Hugging Face SFT run](https://huggingface.co/jobs/FloatinggOnion/6b11377f219d723235d65577)

## Phase 5. GRPO

Validate audio-conditioned rollouts and training before scaling. Halo 1.3.0's stock GRPO paths
take text. The pilot must show that audio reaches both the rollout model and the policy forward
pass. If that path passes, start with eight completions per prompt and sample difficult training
clips. Score JSON format, decision, localization, and evidence for proposed fixes. Penalize fixes
the audio or independently produced candidates do not support.

The participant approved an exploratory run after the Phase 4 ranking gate stayed unmet.
Compare online audio-conditioned GRPO with best-of-eight SFT. Both start from checkpoint 2253,
use the same 32 training prompts, and generate eight responses per prompt. The same deterministic
verifier grades both methods. GRPO uses Halo's group-relative advantages with a reference KL
penalty of 0.04. Best-of-eight SFT imitates the highest-scoring response when it passes the
verifier. Compare both with the SFT checkpoint on the frozen development ranking.

The Dec 3 experiments used a custom audio loop with Halo's advantages, token log-probability
kernel, and policy objective. Both methods completed 32 groups and made 26 finite adapter
updates. The audio encoder ran during generation, and zeroing the audio features changed
policy token log probabilities. GRPO had 26 groups with distinct rewards and a mean sampled
KL of 0.0029 nats across updates. Best-of-eight SFT had 25 groups with distinct rewards.

| Method | Dev caught in 150 reviews | Dev caught with Whisper tie-break | Exact first-span F1 |
| --- | ---: | ---: | ---: |
| SFT checkpoint 2253 | 117 | 135 | 28.61% |
| GRPO with verifiable rewards | 108 | 132 | 28.18% |
| Best-of-eight SFT | 115 | 135 | 28.81% |

Both experimental adapters produced 1,500 schema-valid audits and zero automatic fixes
on development. GRPO reduced recall with either ranking. Best-of-eight SFT matched the
combined SFT ranking. Reports and adapters are under `runs/rl` in the private bucket.
[GRPO run](https://huggingface.co/jobs/FloatinggOnion/6b1198e7eac0109646ac6395) ·
[Best-of-eight run](https://huggingface.co/jobs/FloatinggOnion/6b1198e7eac0109646ac6393)

Gate. Confirm completions within groups receive distinct rewards, training stays finite, and
fresh development generations show fewer unsupported fixes without losing recall. Record the
measured KL when using a reference penalty. If the pilot fails, carry the evaluated SFT
checkpoint to final evaluation and report the GRPO result.

### Corrected verifier and mixed-success comparison

The second comparison ran 128 prompts per seed on one H200 per method and seed. All six jobs
finished in 16 to 18 minutes. The verifier now gives localization and risk credit only after the
correct decision, uses the SFT risk target, and records decision correctness separately from full
correctness. Full correctness also requires the exact target span where one exists. GRPO updates
only groups containing one fully correct response and one response that is not fully correct.
Best-of-eight still imitates the highest-scoring response with the correct decision, but no longer
runs the unused reference forward. Prompt identity is `(audio_id, draft)`, paired span scoring
normalizes lists and tuples, and training review rebuilds the label and Whisper-normalized WER.

The 128 selected examples contain 51 `ACCEPT`, 71 `HUMAN_LISTEN`, and six `AUTO-FIX` targets.
All 20 protected controls are present. Best-of-eight updated every protected group in every seed.
GRPO updated only natural groups because no protected group had mixed full success. Neither
method updated an `AUTO-FIX` group. Raw development catches and pair counts below were
recomputed from the saved outputs. The test-derived paired slice was reused for development
comparison and is not held-out evidence.

| Method | Seed | Updates | Mixed full-success groups | Dev caught | Dev with Whisper tie-break | Exact first-span F1 | Clean accepted | Altered sent to listening | Correct pairs | Exact altered spans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best-of-eight | 42 | 120 | 61 | 120 | 135 | 30.92% | 45 | 67 | 43 | 0 |
| Best-of-eight | 43 | 117 | 66 | 126 | 136 | 31.74% | 50 | 64 | 45 | 0 |
| Best-of-eight | 44 | 120 | 60 | 124 | 135 | 31.35% | 49 | 65 | 45 | 0 |
| GRPO | 42 | 52 | 52 | 134 | 142 | 28.18% | 59 | 40 | 30 | 0 |
| GRPO | 43 | 58 | 58 | 125 | 137 | 31.77% | 51 | 64 | 46 | 0 |
| GRPO | 44 | 51 | 51 | 131 | 142 | 29.08% | 61 | 47 | 39 | 0 |

Mean sampled GRPO KL was 0.00633, 0.00334, and 0.00615 nats for seeds 42, 43, and 44.
Best-of-eight gained 11, 13, and 13 net correct pairs over checkpoint 2253. GRPO's range was
-2 to +14. Exact altered localization stayed at zero, so the next stage needs direct localization
supervision rather than more RL alone. All six adapters produced zero development automatic fixes,
leaving fix precision unmeasured. None has an untouched held-out evaluation. Reports, raw
generations, adapters, and pair outputs are under `runs/rl-v2` in the private bucket.

[Best-of-eight seed 42](https://huggingface.co/jobs/FloatinggOnion/6b11bc7beac0109646ac8bc6) ·
[seed 43](https://huggingface.co/jobs/FloatinggOnion/6b11bc7deac0109646ac8bcb) ·
[seed 44](https://huggingface.co/jobs/FloatinggOnion/6b11bc7eeac0109646ac8bcf) ·
[GRPO seed 42](https://huggingface.co/jobs/FloatinggOnion/6b11bc7feac0109646ac8bd4) ·
[seed 43](https://huggingface.co/jobs/FloatinggOnion/6b11bc81eac0109646ac8bd7) ·
[seed 44](https://huggingface.co/jobs/FloatinggOnion/6b11bc829a452457e1861118)

### Expanded data and wider adapters (v3)

The third stage added a `draft_text` field that must equal the raw draft slice, 200 varied
protected pairs, 200 machine-verified minor-suffix fixes and 200 hard-clean controls, for
12,409 targets. It trained four LoRA variants from the base on that data (two epochs,
microbatch 2, accumulation 4) and then ran best-of-eight RFT for 128 groups per seed.
Variants: `q8` (six q projections), `qkvo16` (24 attention projections), `shared16`
(attention plus 46 shared-expert projections), `audio16` (shared plus the projector and the
last two ASR attention layers). Development results, three seeds each:

| Variant | Seed | Dev caught | + Whisper tie | Span F1 | Clean | Altered | Pairs | Exact spans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q8 | 42 | 119 | 134 | 0.290 | 37 | 68 | 36 | 0 |
| q8 | 43 | 119 | 135 | 0.290 | 36 | 69 | 36 | 0 |
| q8 | 44 | 118 | 133 | 0.268 | 36 | 69 | 36 | 0 |
| qkvo16 | 42 | 127 | 140 | 0.352 | 52 | 37 | 26 | 13 |
| qkvo16 | 43 | 126 | 137 | 0.344 | 54 | 51 | 37 | 10 |
| qkvo16 | 44 | 123 | 136 | 0.340 | 51 | 39 | 24 | 9 |
| shared16 | 42 | 130 | 143 | 0.349 | 57 | 19 | 13 | 12 |
| shared16 | 43 | 127 | 143 | 0.352 | 55 | 53 | 42 | 10 |
| shared16 | 44 | 123 | 141 | 0.345 | 52 | 57 | 41 | 13 |
| audio16 | 42 | 129 | 141 | 0.346 | 54 | 51 | 37 | 15 |
| audio16 | 43 | 127 | 140 | 0.347 | 53 | 51 | 38 | 11 |
| audio16 | 44 | 123 | 138 | 0.351 | 48 | 61 | 40 | 10 |

The wider adapters produced exact altered spans and automatic fixes that the narrow `q8`
adapter never produced, at the cost of lower altered detection in some seeds. A fresh,
recording- and transcript-disjoint split (1,000 clips, 41 frozen protected pairs with unseen
replacement vocabularies) was labeled with the pinned Whisper and Wav2Vec2 models and frozen
before any v3 model saw it. Three predeclared checkpoints were evaluated on it once:

| Checkpoint | Fresh pairs | Clean | Altered | Safe pairs | Exact spans | Natural caught (log-odds) | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| q8 seed 42 | 41 | 27 | 38 | 25 | 0 | 96 | 0.163 | 0.030 |
| shared16 seed 43 | 41 | 38 | 29 | 28 | 4 | 100 | 0.133 | 0.031 |
| audio16 seed 44 | 41 | 34 | 35 | 29 | 4 | 99 | 0.135 | 0.044 |

Whisper confidence caught 81 of the fresh natural disagreements at the same budget. The
continuous decision score is the teacher-forced log-probability gap between `HUMAN_LISTEN`
and `ACCEPT`; Platt scaling was fit on development labels and evaluated on the fresh split,
so calibration is reported, not used for ranking.

The fresh split shares 70 speakers and 232 sessions with earlier splits by design. It is
recording- and transcript-disjoint; speaker overlap is allowed and recorded in
`fresh-report.json`.

### Preference follow-up

A DPO plus SFT-anchor stage trained on on-policy candidate pairs from the two strongest
adapters: 82 pairs for shared16 seed 43 (68 decision, 14 localization) and 83 for audio16
seed 44 (74 decision, 9 localization). Development results:

| Checkpoint | Dev caught | + Whisper tie | Span F1 | Pairs | Exact spans | Auto-fixes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shared16 seed 43 RFT | 127 | 143 | 0.352 | 42 | 10 | 2 |
| shared16 seed 43 + preference | 131 | 142 | 0.356 | 39 | 11 | 3 |
| audio16 seed 44 RFT | 123 | 138 | 0.351 | 40 | 10 | 0 |
| audio16 seed 44 + preference | 123 | 137 | 0.352 | 38 | 10 | 0 |

The preference stage raised shared16's raw ranking, span F1 and automatic fixes but lowered
joint pair success in both arms. No fresh preference run was made because the development
gate did not improve. The best technique so far is wider-adapter RFT: shared16 seed 43 leads
on development pairs (42) and audio16 seed 44 on fresh pairs (29); they are within one seed of
each other and neither turns exact localization into a solved behavior.

## Phase 6. Evaluation and submission

For the natural VoxPopuli test comparison, freeze `checkpoint-2253`, its Phase 3 prompt, and
the Whisper and Wav2Vec2 revisions used on development. Compare Whisper risk alone with
Nemotron risk followed by Whisper risk. Define Whisper risk as negative mean token log
probability. Rank higher scores first, give schema-invalid Nemotron audits a risk of `-1`,
and use ascending clip ID for remaining ties. The primary endpoint is reference disagreements
caught in the first 150 reviews of 1,500 clips. A positive normalized WER marks a reference
disagreement. The Phase 4 gate still uses the original development ranking.

Export `test.tar.gz` and stage it as `inputs/test.tar.gz` in the Hugging Face bucket. Add
`voxpopuli_test_score.py` to the Phase 4 code files before launching.

```bash
MODAL_PROFILE=floatinggonion modal run --detach competition/transcribe_hf_export.py --test
hf jobs run --detach --name halo-voxpopuli-heldout --flavor h200 --timeout 45m --attempts 1 \
  -v hf://buckets/FloatinggOnion/halo-transcribe-phase4:/bucket \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash /bucket/code/transcribe_hf_run.sh test
```

The held-out run found 953 reference disagreements across 1,500 clips. At the primary
budget, the combined ranking caught 14 disagreements missed by Whisper alone and missed
seven that Whisper caught, for a net gain of seven.

| Ranking | Caught in 150 reviews | Caught in 300 reviews | AUROC |
| --- | ---: | ---: | ---: |
| Whisper confidence | 128 | 248 | 0.6851 |
| Nemotron risk with Whisper tie-break | 135 | 262 | 0.7686 |

Nemotron returned 1,500 valid JSON objects and 1,497 schema-valid audits. Exact first-span F1
was 30.74%. The run produced zero automatic fixes, so held-out fix precision remains
unmeasured. The metrics are under `runs/test/checkpoint-2253` in the private bucket.
[Held-out run](https://huggingface.co/jobs/FloatinggOnion/6b117cc2eac0109646ac1eee)

The paired stress test used 69 unique test recordings with 30 entity and 39 number swaps.
Each pair kept the audio, reference, and independent transcript fixed. A correct pair
requires `ACCEPT` on the original draft and `HUMAN_LISTEN` after the swap.

| Method | Clean accepted | Altered sent to listening | Correct pairs | Altered automatic fixes |
| --- | ---: | ---: | ---: | ---: |
| Untuned Nemotron | 61 | 3 | 3 | 20 |
| SFT checkpoint 2253 | 33 | 68 | 32 | 0 |
| GRPO with verifiable rewards | 17 | 69 | 17 | 0 |
| Best-of-eight SFT | 35 | 69 | 35 | 0 |

All four methods matched zero exact altered spans. GRPO flagged all altered drafts and
accepted fewer of the clean versions. Pair scores and raw audit outputs are in
`runs/paired` on the private bucket. The experiment script accepts `paired`, `grpo`,
or `best-of-eight` after the competition modules are staged under `experiment-code/`.
[Base and SFT paired run](https://huggingface.co/jobs/FloatinggOnion/6b1198e79a452457e185ed2b)

Run the locked baselines and available trained checkpoints on the untouched test sets. Publish
recall versus review-budget curves, paired counterfactual results, and per-language results.
Include split sizes and uncertainty, along with calibration and the numerator and denominator of
the unsupported-fix rate.

Gate. Reproduce the reported results with one evaluation command from a clean checkout. Prepare
the manifest, submission description, public model and dataset cards, and public writeup. Record
the model, dataset revisions and third-party licenses. Submit before Dec 10 at 11:59 p.m. Lagos
time. Leave time for GitHub's competition App to record the push.
