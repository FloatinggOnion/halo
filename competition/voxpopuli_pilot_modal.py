"""Run the VoxPopuli labeling pilot on a single Modal H100."""

import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("halo-voxpopuli-label-pilot")
volume = modal.Volume.from_name("halo-transcribe-cache", version=2)
source = Path(__file__).parent
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    .add_local_file(source / "voxpopuli_pilot.py", "/root/voxpopuli_pilot.py")
    .add_local_file(source / "voxpopuli_labels.py", "/root/voxpopuli_labels.py")
)


def run_pilot(offset, limit, relabel, split):
    corpus = "/mnt/halo/data/voxpopuli-en"
    output = {"train": "phase2-pilot", "dev": "phase2-dev", "fresh": "phase2-fresh"}[split]
    flags = ["--relabel"] if relabel else []
    subprocess.run(
        [
            sys.executable,
            "/root/voxpopuli_pilot.py",
            corpus,
            f"{corpus}/{output}/{offset}-{limit}",
            "--split",
            split,
            "--offset",
            str(offset),
            "--limit",
            str(limit),
            *flags,
        ],
        check=True,
    )
    volume.commit()


@app.function(image=image, gpu="H100", cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=1200)
def transcribe(offset, limit, split="train"):
    run_pilot(offset, limit, False, split)


@app.function(image=image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=300)
def review(offset, limit, split="train"):
    run_pilot(offset, limit, True, split)


@app.local_entrypoint()
def main(offset: int = 0, limit: int = 200, relabel: bool = False, split: str = "train", shard_size: int = 0):
    if offset < 0 or limit < 1 or shard_size < 0:
        raise ValueError("Expected a nonnegative offset and shard size and a positive limit.")
    task = review if relabel else transcribe
    if shard_size == 0:
        task.remote(offset, limit, split)
        return
    end = offset + limit
    list(task.starmap((start, min(shard_size, end - start), split) for start in range(offset, end, shard_size)))
