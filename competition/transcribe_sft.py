"""Train a Transcribe adapter on reviewed VoxPopuli audit targets."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig
from transcribe_baseline import PROMPT
from transcribe_smoke import MODEL, REVISION, AudioCollator, audit_messages, load_model
from transformers import AutoProcessor, TrainerCallback, set_seed
from trl import SFTConfig
from voxpopuli_baselines import parse_audit, read_rows
from voxpopuli_pilot import read_audio

from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.trainers.sft import DistributedSFTTrainer


def load_targets(corpus, targets_path):
    manifest, _ = read_rows(corpus / "train.jsonl")
    train = {row["audio_id"]: row for row in manifest}
    rows, _ = read_rows(targets_path)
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
        _, auto, audit = parse_audit(json.dumps(row["target"], allow_nan=False), row["draft"])
        if audit is None or (auto and row.get("listening_verdict") != "reference"):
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


def run(corpus, targets_path, output, preflight):
    rows = load_targets(corpus, targets_path)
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
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        bf16=True,
        loss_type="nll",
        packing=False,
        remove_unused_columns=False,
        logging_steps=10,
        save_strategy="no",
        save_total_limit=4,
        report_to="none",
    )
    disable_trl_dataset_prep(config)
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(rows),
        processing_class=processor,
        peft_config=LoraConfig(r=8, lora_alpha=16, target_modules=r".*language_model.*\.q_proj", revision=REVISION),
        parallelism_config=ParallelismConfig(use_grouped_gemm=False),
        data_collator=collator,
        callbacks=[HalfEpochCheckpoints()],
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("targets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(args.corpus, args.targets, args.output, args.preflight)
