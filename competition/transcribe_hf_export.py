"""Export the prepared VoxPopuli inputs from Modal."""

import json
import sys
import tarfile
from pathlib import Path

import modal

app = modal.App("halo-voxpopuli-export")
volume = modal.Volume.from_name("halo-transcribe-cache", version=2)


@app.function(cpu=4, memory=4096, volumes={"/mnt/halo": volume}, timeout=1800)
def pack(split):
    corpus = Path("/mnt/halo/data/voxpopuli-en")
    manifest = f"{split}.jsonl"
    auxiliary = {
        "train": ("phase4/targets/targets.jsonl",),
        "dev": ("phase2-dev/0-1500/labels.jsonl",),
        "test": (),
        "fresh": ("phase2-fresh/0-1000/labels.jsonl", "phase4/fresh/pairs.jsonl"),
    }[split]
    export = corpus / "phase4" / "export"
    export.mkdir(parents=True, exist_ok=True)
    destination = export / f"{split}.tar.gz"
    if destination.is_file():
        return str(destination)
    rows = [json.loads(line) for line in (corpus / manifest).read_text().splitlines()]
    clips = [Path(row["audio"]) for row in rows]
    if any(clip.parent != Path("audio") / split or clip.suffix != ".wav" for clip in clips):
        raise ValueError("Unexpected sound file in the VoxPopuli manifest.")
    pending = destination.with_suffix(".tmp")
    with tarfile.open(pending, "w:gz", compresslevel=1) as archive:
        for name in (manifest, *auxiliary, *clips):
            archive.add(corpus / name, arcname=str(name), recursive=False)
    pending.replace(destination)
    volume.commit()
    return str(destination)


@app.local_entrypoint()
def main(test: bool = False, fresh: bool = False):
    if test and fresh:
        raise ValueError("Choose only one of test and fresh.")
    splits = ("fresh",) if fresh else (("test",) if test else ("train", "dev"))
    for path in pack.map(splits):
        sys.stdout.write(path + "\n")
