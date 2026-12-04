"""Verify audio-conditioned SFT on the released Transcribe checkpoint."""

import argparse
import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForMultimodalLM, AutoProcessor, set_seed
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.finalization import finalize_loaded_model
from halo.trainers.sft import DistributedSFTTrainer

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
REVISION = "c17667641642c4265ff2b7037dd101b7d4567634"
STEPS = 5
SAMPLE_RATE = 16_000
SMOKE_PROMPT = (
    "Audit the draft against the recording. Return one JSON object with "
    "decision, error_span, error_type, proposed_fix, draft_text and risk_score. "
    "Give zero-based end-exclusive offsets and set draft_text to the exact substring they select, "
    "an empty string for a missing word, or null without a span. Draft: "
)


def fixture_rows():
    return Dataset.from_list(
        [
            {
                "draft": "The parcel arrives on Tuesday.",
                "target": {
                    "decision": "ACCEPT",
                    "error_span": None,
                    "error_type": None,
                    "proposed_fix": None,
                    "draft_text": None,
                    "risk_score": 0.1,
                },
            },
            {
                "draft": "The parcel arrive on Tuesday.",
                "target": {
                    "decision": "AUTO-FIX",
                    "error_span": [11, 17],
                    "error_type": "substitution",
                    "proposed_fix": "arrives",
                    "draft_text": "arrive",
                    "risk_score": 0.9,
                },
            },
            {
                "draft": "The parcel arrives on Thursday.",
                "target": {
                    "decision": "HUMAN_LISTEN",
                    "error_span": [21, 29],
                    "error_type": "substitution",
                    "proposed_fix": None,
                    "draft_text": "Thursday",
                    "risk_score": 0.9,
                },
            },
        ]
    )


class AudioCollator:
    def __init__(self, processor, read_audio, instruction=SMOKE_PROMPT):
        self.processor = processor
        self.read_audio = read_audio
        self.instruction = instruction

    def __call__(self, rows):
        prompts = []
        examples = []
        for row in rows:
            messages = audit_messages(row["draft"], self.instruction)
            target = json.dumps(row["target"])
            assistant = {"role": "assistant", "content": target}
            prompts.append(
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
            examples.append(
                self.processor.apply_chat_template([*messages, assistant], tokenize=False, enable_thinking=False)
            )

        audio = [self.read_audio(row) for row in rows]
        batch = self.processor(
            text=examples, audio=audio, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt"
        )
        prefix = self.processor(
            text=prompts, audio=audio, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt"
        )
        labels = batch["input_ids"].clone()
        labels[~batch["attention_mask"].bool()] = -100
        labels[batch["input_ids"] == self.processor.audio_token_id] = -100
        for index, length in enumerate(prefix["attention_mask"].sum(dim=1).tolist()):
            if not torch.equal(batch["input_ids"][index, :length], prefix["input_ids"][index, :length]):
                raise ValueError("The rendered prompt must be a token prefix of the completed example.")
            if not (labels[index, length:] != -100).any():
                raise ValueError("The assistant answer has no supervised tokens.")
            labels[index, :length] = -100
        if not (batch["input_ids"] == self.processor.audio_token_id).any(dim=1).all():
            raise ValueError("A training example is missing audio tokens.")
        batch["labels"] = labels
        return dict(batch)


def audit_messages(draft, instruction):
    return [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": instruction + draft}]}]


def read_audio(path):
    with wave.open(str(path), "rb") as recording:
        if (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("The fixture must be a 16 kHz mono 16-bit PCM WAV.")
        audio = np.frombuffer(recording.readframes(recording.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if not np.any(audio):
        raise ValueError("The fixture must contain a spoken clip.")
    return audio


def load_model():
    # The default Halo loader recasts the audio tower and projection, which Transcribe keeps in FP32.
    model = from_pretrained_verified(
        AutoModelForMultimodalLM,
        MODEL,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
        attn_implementation="sdpa",
        revision=REVISION,
    )
    finalize_loaded_model(model)
    if (
        model.model.audio_tower.dtype != torch.float32
        or model.model.multi_modal_projector.weight.dtype != torch.float32
    ):
        raise RuntimeError("Transcribe requires FP32 weights in the audio tower and projector.")
    return model


def train(audio_path, output_dir):
    set_seed(42)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "right"
    audio = read_audio(audio_path)
    collator = AudioCollator(processor, lambda row: audio)
    dataset = fixture_rows()
    collator([dataset[0]])
    model = load_model()
    config = SFTConfig(
        output_dir=output_dir,
        max_steps=STEPS,
        per_device_train_batch_size=1,
        learning_rate=1e-4,
        bf16=True,
        loss_type="nll",
        packing=False,
        remove_unused_columns=False,
        logging_steps=1,
        logging_nan_inf_filter=False,
        save_strategy="no",
        report_to="none",
    )
    disable_trl_dataset_prep(config)
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=LoraConfig(r=8, lora_alpha=16, target_modules=r".*language_model.*\.q_proj"),
        data_collator=collator,
        parallelism_config=ParallelismConfig(use_grouped_gemm=False),
    )
    adapters = [
        (parameter, parameter.detach().clone())
        for name, parameter in trainer.model.named_parameters()
        if parameter.requires_grad and "lora_B" in name
    ]
    if not adapters:
        raise RuntimeError("Transcribe has no trainable LoRA parameters for the smoke test.")

    trainer.train()
    steps = [entry for entry in trainer.state.log_history if "loss" in entry]
    if trainer.state.global_step != STEPS or len(steps) != STEPS:
        raise RuntimeError(f"Expected {STEPS} logged optimizer steps, got {steps}.")
    if not all(
        math.isfinite(step["loss"]) and math.isfinite(step["grad_norm"]) and step["grad_norm"] > 0 for step in steps
    ):
        raise RuntimeError(f"Training logged non-finite loss or invalid gradients: {steps}.")
    if not any(not torch.equal(parameter.detach(), initial) for parameter, initial in adapters):
        raise RuntimeError("No LoRA parameter changed during the smoke test.")
    result = {"gate": "PASS", "model_revision": REVISION, "gpu": torch.cuda.get_device_name(), "steps": steps}
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output_dir")
    args = parser.parse_args()
    train(args.audio, args.output_dir)
