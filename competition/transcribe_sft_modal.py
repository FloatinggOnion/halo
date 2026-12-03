"""Check the Transcribe SFT collator on a Modal CPU."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
from transcribe_baseline_modal import image as baseline_image
from transcribe_baseline_modal import volume

app = modal.App("halo-transcribe-sft")
source = Path(__file__).parent
image = baseline_image
for filename in ("transcribe_baseline_modal.py", "transcribe_sft.py", "voxpopuli_baselines.py"):
    image = image.add_local_file(source / filename, f"/root/{filename}")


@app.function(image=image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=300)
def preflight(targets):
    with TemporaryDirectory() as scratch:
        target_path = Path(scratch) / "targets.jsonl"
        target_path.write_bytes(targets)
        subprocess.run(
            [
                sys.executable,
                "/root/transcribe_sft.py",
                "/mnt/halo/data/voxpopuli-en",
                str(target_path),
                scratch,
                "--preflight",
            ],
            check=True,
        )


@app.local_entrypoint()
def main(targets: str):
    preflight.remote(Path(targets).read_bytes())
