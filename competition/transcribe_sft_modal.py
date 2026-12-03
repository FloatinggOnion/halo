"""Check the Transcribe SFT collator and train a small adapter on Modal."""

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


@app.function(image=image, gpu="H200", cpu=4, memory=98304, volumes={"/mnt/halo": volume}, timeout=1200)
def pilot_sft():
    corpus = "/mnt/halo/data/voxpopuli-en"
    subprocess.run(
        [
            sys.executable,
            "/root/transcribe_sft.py",
            corpus,
            f"{corpus}/phase4/targets/targets.jsonl",
            f"{corpus}/phase4/pilot",
            "--pilot",
        ],
        check=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(targets: str = "", pilot: bool = False):
    if pilot and not targets:
        pilot_sft.remote()
    elif targets and not pilot:
        preflight.remote(Path(targets).read_bytes())
    else:
        raise ValueError("Provide --targets for preflight or use --pilot for the SFT pilot.")
