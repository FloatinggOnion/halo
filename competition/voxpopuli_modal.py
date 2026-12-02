"""Build and validate VoxPopuli English on Modal CPU workers."""

import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("halo-voxpopuli-data")
volume = modal.Volume.from_name("halo-transcribe-cache", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .add_local_file(Path(__file__).with_name("voxpopuli.py"), "/root/voxpopuli.py")
)


@app.function(image=image, cpu=8, memory=16384, volumes={"/mnt/halo": volume}, timeout=5400)
def prepare():
    try:
        subprocess.run(
            [sys.executable, "/root/voxpopuli.py", "--output", "/mnt/halo/data/voxpopuli-en"],
            check=True,
        )
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    prepare.remote()
