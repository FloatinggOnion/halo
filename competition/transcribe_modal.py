"""Run the Transcribe SFT smoke test in the Halo 1.3.0 Hopper image."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

app = modal.App("halo-transcribe-smoke")
cache = modal.Volume.from_name("halo-transcribe-cache", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    .add_local_file(Path(__file__).with_name("transcribe_smoke.py"), "/root/transcribe_smoke.py")
)


@app.function(image=image, gpu="H200", cpu=4, memory=98304, volumes={"/mnt/halo": cache}, timeout=2400)
def smoke(audio):
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv"], check=True)
    if shutil.disk_usage("/mnt/halo").free < 75 * 1024**3:
        raise RuntimeError("The Transcribe cache volume needs at least 75 GiB of available space.")
    with TemporaryDirectory() as scratch:
        audio_path = Path(scratch) / "fixture.wav"
        audio_path.write_bytes(audio)
        return subprocess.run(
            [sys.executable, "/root/transcribe_smoke.py", str(audio_path), scratch], check=False
        ).returncode


@app.local_entrypoint()
def main(audio: str):
    rc = smoke.remote(Path(audio).read_bytes())
    if rc:
        raise SystemExit(rc)
