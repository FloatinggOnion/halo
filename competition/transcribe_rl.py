"""Run a single-GPU audio-conditioned verifier-guided training pilot."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transcribe_baseline import MAX_NEW_TOKENS, PROMPT
from transcribe_rewards import grade_reply, has_group_learning_signal, select_prompts
from transcribe_sft import load_targets
from transcribe_smoke import MODEL, REVISION, audit_messages, load_model
from transformers import AutoProcessor, set_seed
from transformers.utils import logging as transformers_logging
from voxpopuli_pilot import SAMPLE_RATE, read_audio

from halo.kernels.logprobs import selective_logprobs
from halo.trainers.grpo.objective.advantages import group_relative_advantages
from halo.trainers.grpo.objective.offline_loss import offline_token_objective

GROUP_SIZE = 8
MICROBATCH = 2
BETA = 0.04
LEARNING_RATE = 1e-5


@torch.no_grad()
def rollouts(processor, model, corpus, row):
    prompt = processor.apply_chat_template(
        audit_messages(row["draft"], PROMPT), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    waveform = read_audio(corpus, row)
    single = processor(text=[prompt], audio=[waveform], sampling_rate=SAMPLE_RATE, return_tensors="pt").to(
        model.device
    )
    if not (single.input_ids == processor.audio_token_id).any() or not single.input_features_mask.any():
        raise ValueError("The rollout is missing its audio features or audio tokens.")
    inputs = {name: tensor.repeat_interleave(GROUP_SIZE, dim=0) for name, tensor in single.items()}
    audio_calls = []
    tower = model.get_base_model().model.audio_tower
    hook = tower.register_forward_hook(lambda *_: audio_calls.append(True))
    try:
        ids = model.generate(
            **inputs,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            max_new_tokens=MAX_NEW_TOKENS,
            use_cache=True,
        )
    finally:
        hook.remove()
    if not audio_calls:
        raise RuntimeError("The speech encoder did not run during generation.")
    width = single.input_ids.shape[1]
    completion = ids[:, width:]
    eos_ids = torch.as_tensor(model.generation_config.eos_token_id, device=model.device).reshape(-1)
    eos = torch.isin(completion, eos_ids).to(torch.long)
    mask = eos.cumsum(dim=1) == eos
    inputs["input_ids"] = ids
    inputs["attention_mask"] = torch.cat((inputs["attention_mask"], mask), dim=1)
    texts = processor.batch_decode(completion, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return inputs, completion, mask, texts


def completion_logps(model, inputs, completion, mask):
    width = completion.shape[1]
    logits = model(**inputs, use_cache=False, logits_to_keep=width + 1).logits[:, :-1]
    return selective_logprobs(logits, completion, mask)


def mean_per_reply(values, mask):
    return (values * mask).sum(dim=1) / mask.sum(dim=1)


@torch.no_grad()
def measure_audio_effect(model, inputs, completion, mask):
    first = {name: tensor[:1] for name, tensor in inputs.items()}
    zeroed = {**first, "input_features": torch.zeros_like(first["input_features"])}
    original = completion_logps(model, first, completion[:1], mask[:1])
    changed = completion_logps(model, zeroed, completion[:1], mask[:1])
    gap = (original - changed).abs().max().item()
    if not math.isfinite(gap) or gap <= 0:
        raise RuntimeError("Changing audio features did not change the policy token log-probabilities.")
    return gap


def update_group(model, optimizer, trainable, inputs, tokens, mask, grades, method):
    rewards = [grade.reward for grade in grades]
    if not has_group_learning_signal(grades, method) or (method == "grpo" and len(set(rewards)) == 1):
        return None
    reward_tensor = torch.tensor(rewards, device=model.device)
    best = int(reward_tensor.argmax().item())
    advantages = (
        group_relative_advantages(reward_tensor, GROUP_SIZE, scale_rewards="group")
        if method == "grpo"
        else None
    )
    optimizer.zero_grad(set_to_none=True)
    measures = {"loss": 0.0, "mean_kl": 0.0}
    windows = (
        [slice(best, best + 1)]
        if method == "best-of-eight"
        else [slice(start, start + MICROBATCH) for start in range(0, GROUP_SIZE, MICROBATCH)]
    )
    for window in windows:
        batch = {name: tensor[window] for name, tensor in inputs.items()}
        completion, valid = tokens[window], mask[window]
        if method == "grpo":
            model.set_adapter("reference", inference_mode=True)
            with torch.no_grad():
                reference = completion_logps(model, batch, completion, valid)
            model.set_adapter("default")
        policy = completion_logps(model, batch, completion, valid)
        if method == "grpo":
            objective, values = offline_token_objective(
                policy,
                policy,
                advantages[window],
                policy_gradient_formulation="reinforce",
                beta=BETA,
                ref_logps=reference,
                ref_logps_unclamped=reference,
            )
            # Each fresh group gets one on-policy step, so no stale policy ratio is needed.
            loss = mean_per_reply(objective, valid).sum() / GROUP_SIZE
        else:
            loss = -mean_per_reply(policy, valid).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("The audio policy loss is non-finite.")
        loss.backward()
        measures["loss"] += loss.item()
        if method == "grpo":
            measures["mean_kl"] += mean_per_reply(values["kl"].detach(), valid).mean().item() / len(windows)
    grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item()
    if grad <= 0:
        raise RuntimeError("The audio policy received no adapter gradient.")
    optimizer.step()
    return {**measures, "grad_norm": grad}


def run(corpus, targets, adapter, output, method, groups, seed):
    transformers_logging.set_verbosity_warning()
    set_seed(seed)
    if json.loads((adapter / "adapter_config.json").read_text())["revision"] != REVISION:
        raise ValueError("The initialization adapter must pin the experiment's Nemotron revision.")
    rows = select_prompts(load_targets(corpus, targets), groups, seed=seed)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "left"
    model = PeftModel.from_pretrained(load_model(), str(adapter), is_trainable=True).eval()
    model.load_adapter(str(adapter), "reference", is_trainable=False)
    model.set_adapter("default")
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError("The policy adapter has no trainable parameters.")
    initial = [param.detach().clone() for param in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    records = []
    candidate_records = []
    audio_effect = None
    for index, row in enumerate(rows, 1):
        inputs, tokens, mask, replies = rollouts(processor, model, corpus, row)
        if audio_effect is None:
            audio_effect = measure_audio_effect(model, inputs, tokens, mask)
        grades = [grade_reply(reply, row) for reply in replies]
        update = update_group(model, optimizer, trainable, inputs, tokens, mask, grades, method)
        record = {
            "group": index,
            "clip": row["audio_id"],
            "source": row["source"],
            "target_decision": row["target"]["decision"],
            "rewards": [grade.reward for grade in grades],
            "decision_correct": [grade.decision_correct for grade in grades],
            "fully_correct": [grade.fully_correct for grade in grades],
            "update": update,
        }
        updates_before = sum(previous["update"] is not None for previous in records)
        records.append(record)
        for candidate_index, (reply, grade) in enumerate(zip(replies, grades, strict=True)):
            candidate_records.append(
                {
                    "method": method,
                    "seed": seed,
                    "group": index,
                    "candidate_index": candidate_index,
                    "updates_before_group": updates_before,
                    "audio_id": row["audio_id"],
                    "audio_sha256": row["audio_sha256"],
                    "draft": row["draft"],
                    "source": row["source"],
                    "target_decision": row["target"]["decision"],
                    "raw_output": reply,
                    "reward": grade.reward,
                    "decision_correct": grade.decision_correct,
                    "fully_correct": grade.fully_correct,
                }
            )
        sys.stdout.write(json.dumps(record, allow_nan=False) + "\n")
        sys.stdout.flush()

    different_rewards = sum(len(set(record["rewards"])) > 1 for record in records)
    updated_records = [record for record in records if record["update"] is not None]
    updated_groups = len(updated_records)
    mixed_success = sum(
        any(record["fully_correct"]) and not all(record["fully_correct"]) for record in records
    )
    if not different_rewards or not updated_groups:
        raise RuntimeError("The pilot produced no reward diversity or trainable updates.")
    if all(torch.equal(param.detach(), before) for param, before in zip(trainable, initial, strict=True)):
        raise RuntimeError("Training steps did not change the adapter weights.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "candidates.jsonl").write_text(
        "".join(json.dumps(record, allow_nan=False) + "\n" for record in candidate_records)
    )
    model.save_pretrained(output / "adapter", selected_adapters=["default"])
    with (adapter / "adapter_model.safetensors").open("rb") as weights:
        initialization = hashlib.file_digest(weights, "sha256").hexdigest()
    summary = {
        "method": method,
        "initial_adapter_sha256": initialization,
        "initial_adapter_config_sha256": hashlib.sha256((adapter / "adapter_config.json").read_bytes()).hexdigest(),
        "targets_sha256": hashlib.sha256(targets.read_bytes()).hexdigest(),
        "candidates": len(records) * GROUP_SIZE,
        "groups": len(records),
        "completions_per_group": GROUP_SIZE,
        "seed": seed,
        "learning_rate": LEARNING_RATE,
        "kl_coefficient": BETA if method == "grpo" else 0.0,
        "groups_with_distinct_rewards": different_rewards,
        "groups_with_mixed_full_success": mixed_success,
        "updated_groups": updated_groups,
        "selected_by_source": dict(Counter(row["source"] for row in rows)),
        "selected_by_decision": dict(Counter(row["target"]["decision"] for row in rows)),
        "updated_by_source": dict(Counter(record["source"] for record in updated_records)),
        "updated_by_decision": dict(Counter(record["target_decision"] for record in updated_records)),
        "rollout_audio_encoder_verified": True,
        "max_policy_logprob_change_with_zeroed_audio": audio_effect,
        "records": records,
    }
    (output / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("grpo", "best-of-eight"), required=True)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.corpus, args.targets, args.adapter, args.output, args.method, args.groups, args.seed)
