"""Balanced audio preference training (DPO + SFT anchor) on saved on-policy candidates."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transcribe_baseline import PROMPT
from transcribe_rl import completion_logps, mean_per_reply
from transcribe_smoke import MODEL, REVISION, audit_messages, load_model
from transformers import AutoProcessor, set_seed
from transformers.utils import logging as transformers_logging
from voxpopuli_pilot import SAMPLE_RATE, read_audio

BETA = 0.1
SFT_WEIGHT = 0.5
LEARNING_RATE = 5e-6
ACCUM = 8


def build_pairs(candidates):
    groups = defaultdict(list)
    for row in candidates:
        groups[(row["audio_id"], row["draft"])].append(row)
    pairs = []
    for (audio_id, draft), rows in groups.items():
        correct = [r for r in rows if r["decision_correct"]]
        wrong = [r for r in rows if not r["decision_correct"]]
        full = [r for r in rows if r["fully_correct"]]
        partial = [r for r in correct if not r["fully_correct"]]
        base = {
            "audio_id": audio_id,
            "audio_sha256": rows[0]["audio_sha256"],
            "draft": draft,
            "target_decision": rows[0]["target_decision"],
        }
        if correct and wrong:
            pairs.append({**base, "kind": "decision", "chosen": (full or correct)[0]["raw_output"], "rejected": wrong[0]["raw_output"]})
        if full and partial:
            pairs.append({**base, "kind": "localization", "chosen": full[0]["raw_output"], "rejected": partial[0]["raw_output"]})
    return pairs


def build_example(processor, corpus, row, text, device):
    messages = audit_messages(row["draft"], PROMPT)
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = processor.apply_chat_template([*messages, {"role": "assistant", "content": text}], tokenize=False, enable_thinking=False)
    audio = read_audio(corpus, row)
    batch = processor(text=[full], audio=[audio], sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt").to(device)
    prefix = processor(text=[prompt], audio=[audio], sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
    length = int(prefix.attention_mask.sum())
    completion = batch.input_ids[:, length:]
    mask = torch.ones_like(completion)
    return dict(batch), completion, mask


def seq_logp(model, inputs, completion, mask):
    return mean_per_reply(completion_logps(model, inputs, completion, mask), mask)[0]


def run(corpus, candidates_path, manifest, adapter, output, seed, epochs):
    transformers_logging.set_verbosity_warning()
    set_seed(seed)
    candidates = [json.loads(line) for line in candidates_path.read_text().splitlines()]
    pairs = build_pairs(candidates)
    if not pairs:
        raise RuntimeError("No preference pairs could be built from the candidates.")
    train = {row["audio_id"]: row for row in map(json.loads, manifest.read_text().splitlines())}
    for pair in pairs:
        pair["audio"] = train[pair["audio_id"]]["audio"]
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "right"
    model = PeftModel.from_pretrained(load_model(), str(adapter), is_trainable=True).eval()
    model.load_adapter(str(adapter), "reference", is_trainable=False)
    model.set_adapter("default")
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    steps = 0
    for epoch in range(epochs):
        order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        optimizer.zero_grad(set_to_none=True)
        for index, position in enumerate(order, 1):
            pair = pairs[position]
            ic, cc, mc = build_example(processor, corpus, pair, pair["chosen"], model.device)
            ir, cr, mr = build_example(processor, corpus, pair, pair["rejected"], model.device)
            model.set_adapter("reference", inference_mode=True)
            with torch.no_grad():
                rc = seq_logp(model, ic, cc, mc)
                rr = seq_logp(model, ir, cr, mr)
            model.set_adapter("default")
            pc = seq_logp(model, ic, cc, mc)
            pr = seq_logp(model, ir, cr, mr)
            margin = (pc - rc) - (pr - rr)
            loss = (-F.logsigmoid(BETA * margin) + SFT_WEIGHT * -pc) / ACCUM
            loss.backward()
            if index % ACCUM == 0 or index == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
        sys.stdout.write(json.dumps({"epoch": epoch, "pairs": len(pairs), "steps": steps}) + "\n")
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output / "adapter", selected_adapters=["default"])
    summary = {"pairs": len(pairs), "steps": steps, "seed": seed, "beta": BETA, "sft_weight": SFT_WEIGHT,
               "by_kind": {k: sum(p["kind"] == k for p in pairs) for k in ("decision", "localization")}}
    (output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    run(args.corpus, args.candidates, args.manifest, args.adapter, args.output, args.seed, args.epochs)
