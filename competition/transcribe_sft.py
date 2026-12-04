"""Train a Transcribe adapter on reviewed VoxPopuli audit targets."""

import argparse
import json
import math
import sys
from functools import partial
from pathlib import Path

import torch
from datasets import Dataset
from transcribe_adapters import ADAPTER_VARIANTS, lora_config
from transcribe_baseline import PROMPT
from transcribe_smoke import MODEL, REVISION, AudioCollator, audit_messages, load_model
from transformers import AutoProcessor, TrainerCallback, set_seed
from trl import SFTConfig
from voxpopuli_baselines import confirmed_auto_fix, parse_audit, read_rows
from voxpopuli_pilot import read_audio

from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.trainers.sft import DistributedSFTTrainer


def load_targets(corpus, targets_path):
    manifest, _ = read_rows(corpus / "train.jsonl")
    train = {row["audio_id"]: row for row in manifest}
    rows, _ = read_rows(targets_path)
    require_draft_text = any("draft_text" in row["target"] for row in rows)
    seen = set()
    for row in rows:
        source = train.get(row["audio_id"])
        key = (row["audio_id"], row["draft"])
        if (
            source is None
            or any(source[field] != row[field] for field in ("audio", "audio_sha256"))
            or not row["audio"].startswith("audio/train/")
            or key in seen
        ):
            raise ValueError(f"Duplicate or mismatched training example: {row['audio_id']}.")
        seen.add(key)
        _, auto, audit = parse_audit(
            json.dumps(row["target"], allow_nan=False), row["draft"], require_draft_text=require_draft_text
        )
        if audit is None or (auto and not confirmed_auto_fix(row)):
            raise ValueError(f"Invalid audit or unconfirmed automatic fix: {row['audio_id']}.")
    if not rows:
        raise ValueError("The training targets must contain examples.")
    return rows


class HalfEpochCheckpoints(TrainerCallback):
    def __init__(self):
        self.next_epoch = 0.5

    def on_step_end(self, args, state, control, **kwargs):
        if state.epoch >= self.next_epoch:
            control.should_save = True
            self.next_epoch += 0.5
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and any(key in logs and not math.isfinite(logs[key]) for key in ("loss", "grad_norm")):
            raise RuntimeError(f"Non-finite training metrics at step {state.global_step}: {logs}.")


def run(corpus, targets_path, output, preflight, pilot=False, adapter_variant="q8"):
    rows = load_targets(corpus, targets_path)
    if pilot:
        rows = [
            next(row for row in rows if row["target"]["decision"] == decision)
            for decision in ("ACCEPT", "HUMAN_LISTEN", "AUTO-FIX")
        ]
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "right"
    collator = AudioCollator(processor, partial(read_audio, corpus), instruction=PROMPT)
    batch = collator(rows[:2])
    if preflight:
        messages = audit_messages(rows[0]["draft"], PROMPT)
        rendered = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        result = {
            "preflight": "PASS",
            "rows": len(rows),
            "supervised_tokens": (batch["labels"] != -100).sum(dim=1).tolist(),
            "audio_before_draft": rendered.index(str(processor.audio_token)) < rendered.index(PROMPT),
        }
        sys.stdout.write(json.dumps(result) + "\n")
        return

    set_seed(42)
    model = load_model()
    config = SFTConfig(
        output_dir=str(output),
        num_train_epochs=2,
        per_device_train_batch_size=1 if pilot else 2,
        gradient_accumulation_steps=1 if pilot else 4,
        max_steps=len(rows) if pilot else -1,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        bf16=True,
        loss_type="nll",
        packing=False,
        remove_unused_columns=False,
        logging_steps=1 if pilot else 10,
        logging_nan_inf_filter=False,
        save_strategy="steps" if pilot else "no",
        save_steps=len(rows) if pilot else 500,
        save_total_limit=4,
        report_to="none",
    )
    disable_trl_dataset_prep(config)
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(rows),
        processing_class=processor,
        peft_config=lora_config(adapter_variant, model.config),
        parallelism_config=ParallelismConfig(use_grouped_gemm=False),
        data_collator=collator,
        callbacks=[] if pilot else [HalfEpochCheckpoints()],
    )
    base = trainer.model.get_base_model()
    if base.model.audio_tower.dtype != torch.float32 or base.model.multi_modal_projector.weight.dtype != torch.float32:
        raise RuntimeError("PEFT changed the Transcribe audio tower or projector away from FP32.")
    trainer.train()
    steps = [item for item in trainer.state.log_history if "loss" in item]
    if pilot:
        if len(steps) != len(rows) or not all(
            math.isfinite(item["loss"]) and math.isfinite(item["grad_norm"]) and item["grad_norm"] > 0
            for item in steps
        ):
            raise RuntimeError(f"Invalid pilot training steps: {steps}.")
        adapter = output / f"checkpoint-{len(rows)}"
        if not (adapter / "adapter_model.safetensors").is_file():
            raise RuntimeError("The SFT pilot did not save PEFT adapter weights.")
        adapter_config = json.loads((adapter / "adapter_config.json").read_text())
        if adapter_config["revision"] != REVISION:
            raise RuntimeError("The saved adapter does not pin the expected base revision.")
        result = {"pilot": "PASS", "steps": steps, "adapter": str(adapter)}
    else:
        checkpoints = sorted(output.glob("checkpoint-*"), key=lambda path: int(path.name.rsplit("-", 1)[1]))
        if len(checkpoints) != 4 or not all((path / "adapter_model.safetensors").is_file() for path in checkpoints):
            raise RuntimeError(f"Expected four half-epoch adapter checkpoints, found {checkpoints}.")
        result = {
            "training": "COMPLETE",
            "examples": len(rows),
            "steps": trainer.state.global_step,
            "checkpoints": [path.name for path in checkpoints],
        }
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    parser.add_argument("--adapter-variant", choices=ADAPTER_VARIANTS, default="q8")
    args = parser.parse_args()
    run(args.corpus, args.targets, args.output, args.preflight, args.pilot, args.adapter_variant)
