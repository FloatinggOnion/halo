"""Run the zero-shot Transcribe baseline in the Halo 1.3.0 Hopper image."""

import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("halo-transcribe-baseline")
volume = modal.Volume.from_name("halo-transcribe-cache", version=2)
source = Path(__file__).parent
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
)
for filename in ("transcribe_baseline.py", "transcribe_smoke.py", "voxpopuli_pilot.py", "voxpopuli_labels.py"):
    image = image.add_local_file(source / filename, f"/root/{filename}")


@app.function(image=image, gpu="H200", cpu=4, memory=98304, volumes={"/mnt/halo": volume}, timeout=3600)
def generate(offset, limit, batch_size):
    corpus = "/mnt/halo/data/voxpopuli-en"
    subprocess.run(
        [
            sys.executable,
            "/root/transcribe_baseline.py",
            corpus,
            f"{corpus}/phase2-dev/0-1500/labels.jsonl",
            f"{corpus}/phase3/dev/{offset}-{limit}",
            "--offset",
            str(offset),
            "--limit",
            str(limit),
            "--batch-size",
            str(batch_size),
        ],
        check=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(offset: int = 0, limit: int = 1500, batch_size: int = 8, shard_size: int = 250):
    if offset < 0 or min(limit, batch_size, shard_size) < 1:
        raise ValueError("Expected nonnegative offset and positive limit, batch size and shard size.")
    slices = [
        (start, min(shard_size, offset + limit - start), batch_size)
        for start in range(offset, offset + limit, shard_size)
    ]
    list(generate.starmap(slices))
