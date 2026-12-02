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


def run_pilot(offset, limit, relabel):
    corpus = "/mnt/halo/data/voxpopuli-en"
    flags = ["--relabel"] if relabel else []
    subprocess.run(
        [
            sys.executable,
            "/root/voxpopuli_pilot.py",
            corpus,
            f"{corpus}/phase2-pilot/{offset}-{limit}",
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
def transcribe(offset, limit):
    run_pilot(offset, limit, False)


@app.function(image=image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=300)
def review(offset, limit):
    run_pilot(offset, limit, True)


@app.local_entrypoint()
def main(offset: int = 0, limit: int = 200, relabel: bool = False):
    task = review if relabel else transcribe
    task.remote(offset, limit)
