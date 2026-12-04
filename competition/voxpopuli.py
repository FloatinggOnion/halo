"""Build the speaker-disjoint VoxPopuli English corpus for the auditor."""

import argparse
import ast
import csv
import functools
import gzip
import hashlib
import http.client
import io
import json
import os
import re
import sys
import tarfile
import time
import unicodedata
import urllib.error
import urllib.request
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ANNOTATIONS = "https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_en.tsv.gz"
ANNOTATIONS_SHA = "0f8b33b51066cfc1f869e3d6ecadd95c1530824ca2d106366c8e525ff05a15d9"
ARCHIVE_REVISION = "719aaef8225945c0d80b277de6c79aa42ab053d5"
REPOSITORY = "https://huggingface.co/datasets/facebook/voxpopuli"
SAMPLE_RATE = 16_000
MIN_SAMPLES = 2 * SAMPLE_RATE
MAX_SAMPLES = 25 * SAMPLE_RATE
TARGETS = {"test": 1_500, "dev": 1_500, "train": 12_000}


@dataclass(frozen=True)
class Clip:
    audio_id: str
    source_split: str
    speaker_id: str
    session_id: str
    raw_text: str
    normalized_text: str


def rank(domain, value):
    digest = hashlib.blake2b(f"42:{domain}:{value}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "big")


@functools.cache
def split_for(domain, value):
    bucket = rank(domain, value) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "dev"
    return "test"


def comparable_text(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def trigrams(text):
    return frozenset(text[i : i + 3] for i in range(len(text) - 2)) or frozenset((text,))


class TranscriptIndex:
    """Find exact and character-trigram Jaccard overlaps at 0.85 or above."""

    def __init__(self, texts):
        self.texts = set(texts)
        self.grams = [trigrams(text) for text in sorted(self.texts)]
        self.frequency = Counter(gram for grams in self.grams for gram in grams)
        self.postings = defaultdict(list)
        for index, grams in enumerate(self.grams):
            for gram in self.prefix(grams):
                self.postings[gram].append(index)

    def prefix(self, grams):
        # Any matching pair must share a feature in both prefixes under the same ordering.
        required_overlap = (85 * len(grams) + 99) // 100
        return sorted(grams, key=lambda gram: (self.frequency[gram], gram))[: len(grams) - required_overlap + 1]

    def contains_match(self, text):
        if text in self.texts:
            return True
        grams = trigrams(text)
        candidates = {index for gram in self.prefix(grams) for index in self.postings.get(gram, ())}
        for index in candidates:
            other = self.grams[index]
            intersection = len(grams & other)
            if 100 * intersection >= 85 * (len(grams) + len(other) - intersection):
                return True
        return False


def download_metadata():
    with urllib.request.urlopen(ANNOTATIONS, timeout=90) as response:
        blob = response.read()
    if hashlib.sha256(blob).hexdigest() != ANNOTATIONS_SHA:
        raise ValueError("The source VoxPopuli annotations differ from the pinned release.")
    return blob


def select_clips(blob, targets, reserve, *, source_splits=None, excluded=(), identity_exclusion=True):
    excluded_values = {key: set() for key in ("audio_id", "speaker_id", "session_id")}
    excluded_texts = set()
    for row in excluded:
        values = row if isinstance(row, dict) else asdict(row)
        for key, past in excluded_values.items():
            past.add(values[key])
        text = comparable_text(values["normalized_text"])
        if text:
            excluded_texts.add(text)
    excluded_index = TranscriptIndex(excluded_texts)
    sources = targets if source_splits is None else source_splits

    pools = defaultdict(list)
    with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(blob)), encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="|"):
            source_split, speaker, session = row["split"], row["speaker_id"].strip(), row["session_id"].strip()
            raw_text, normalized = row["original_text"].strip(), row["normed_text"].strip()
            if source_split not in sources or speaker.casefold() in {"", "none", "nan", "unknown"}:
                continue
            if not session or not raw_text or not normalized:
                continue
            split = split_for("speaker", speaker)
            if split != split_for("session", session):
                continue
            duration = sum(end - start for start, end in ast.literal_eval(row["vad"]))
            if not 2 <= duration <= 25:
                continue
            audio_id = f"{session}-{row['id_']}"
            if not re.fullmatch(r"[A-Za-z0-9_.:-]+", audio_id):
                raise ValueError(f"Invalid clip ID in the source annotations: {audio_id!r}")
            if audio_id in excluded_values["audio_id"] or (
                identity_exclusion
                and (speaker in excluded_values["speaker_id"] or session in excluded_values["session_id"])
            ):
                continue
            clip = Clip(audio_id, source_split, speaker, session, raw_text, normalized)
            pools[split].append(clip)

    selected = {}
    held_back = set()
    for split, target in targets.items():
        index = TranscriptIndex(held_back)
        chosen = []
        seen = set()
        size = target + reserve
        for clip in sorted(pools[split], key=lambda clip: (rank("clip", clip.audio_id), clip.audio_id)):
            text = comparable_text(clip.normalized_text)
            if not text or text in seen or excluded_index.contains_match(text) or index.contains_match(text):
                continue
            chosen.append(clip)
            seen.add(text)
            if len(chosen) == size:
                break
        if len(chosen) < size:
            raise ValueError(f"Need {size} {split} candidates, found {len(chosen)}.")
        selected[split] = chosen
        held_back.update(seen)
    return selected


def validate_splits(rows):
    seen = {key: set() for key in ("audio_id", "speaker_id", "session_id", "audio_sha256")}
    texts = set()
    for split, clips in rows.items():
        index = TranscriptIndex(texts)
        for key, past in seen.items():
            values = {clip[key] for clip in clips if key in clip}
            if past & values:
                raise ValueError(f"The {split} split shares {key} values with another split.")
            past.update(values)
        current = {comparable_text(clip["normalized_text"]) for clip in clips}
        if any(index.contains_match(text) for text in current):
            raise ValueError(f"The {split} split shares exact or near-duplicate transcripts with another split.")
        texts.update(current)


def archive_paths():
    api = f"https://huggingface.co/api/datasets/facebook/voxpopuli/tree/{ARCHIVE_REVISION}/data/en?recursive=true"
    with urllib.request.urlopen(api, timeout=90) as response:
        entries = json.load(response)
    paths = [entry["path"] for entry in entries if entry["path"].endswith(".tar.gz")]
    counts = Counter(Path(path).parent.name for path in paths)
    if counts != {"train": 37, "dev": 1, "test": 1}:
        raise ValueError(f"Unexpected archive layout at pinned revision: {counts}.")
    return sorted(paths)


def save_clip(data, path):
    rate, samples = wavfile.read(io.BytesIO(data))
    if rate != SAMPLE_RATE or samples.ndim != 1 or not MIN_SAMPLES <= len(samples) <= MAX_SAMPLES:
        raise ValueError("The source clip must be mono, 16 kHz and 2–25 seconds.")
    if not np.isfinite(samples).all():
        raise ValueError("The source clip contains non-finite samples.")
    if samples.dtype.kind == "f":
        samples = np.rint(np.clip(samples, -1, 1 - 1 / 32768) * 32768)
    elif samples.dtype != np.int16:
        raise ValueError(f"Unsupported source PCM dtype: {samples.dtype}.")
    pending = path.with_suffix(".tmp")
    with wave.open(str(pending), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(samples.astype("<i2", copy=False).tobytes())
    os.replace(pending, path)


def fetch_archive(path, wanted, staging):
    source_split = Path(path).parent.name
    url = f"{REPOSITORY}/resolve/{ARCHIVE_REVISION}/{path}"
    for attempt in range(3):
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                tarfile.open(fileobj=response, mode="r|gz", bufsize=1024 * 1024) as archive,
            ):
                for member in archive:
                    audio_id = Path(member.name).stem
                    if not member.isfile() or audio_id not in wanted[source_split]:
                        continue
                    output = staging / f"{audio_id}.wav"
                    if not output.exists():
                        try:
                            save_clip(archive.extractfile(member).read(), output)
                        except (ValueError, EOFError) as exc:
                            sys.stderr.write(f"Skipped {audio_id}: {exc}\n")
            sys.stdout.write(f"Scanned {path}\n")
            sys.stdout.flush()
            return
        except (OSError, http.client.IncompleteRead, tarfile.TarError, EOFError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def decoded_audio(path):
    with wave.open(str(path), "rb") as stream:
        frames = stream.getnframes()
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"Unexpected audio format in {path.name}.")
        if not MIN_SAMPLES <= frames <= MAX_SAMPLES:
            raise ValueError(f"Decoded duration is out of range in {path.name}.")
        data = stream.readframes(frames)
    if len(data) != 2 * frames:
        raise ValueError(f"Truncated PCM in {path.name}.")
    return frames / SAMPLE_RATE, hashlib.sha256(data).hexdigest()


def write_text(path, content):
    pending = path.with_suffix(".tmp")
    pending.write_text(content, encoding="utf-8")
    os.replace(pending, path)


def _materialize(output, workers, selected, targets, staging_name):
    output.mkdir(parents=True, exist_ok=True)
    staging = output / staging_name
    staging.mkdir(exist_ok=True)
    validate_splits({split: [asdict(clip) for clip in clips] for split, clips in selected.items()})
    wanted = defaultdict(set)
    for split, clips in selected.items():
        for clip in clips:
            name = f"{clip.audio_id}.wav"
            if not (staging / name).exists() and not (output / "audio" / split / name).exists():
                wanted[clip.source_split].add(clip.audio_id)
    sys.stdout.write(
        f"Selected {sum(map(len, selected.values()))} candidates. Need {sum(map(len, wanted.values()))} clips.\n"
    )
    sys.stdout.flush()

    paths = [path for path in archive_paths() if wanted[Path(path).parent.name]]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(lambda path: fetch_archive(path, wanted, staging), paths))

    collected = defaultdict(list)
    audio_hashes = set()
    for split, clips in selected.items():
        destination = output / "audio" / split
        destination.mkdir(parents=True, exist_ok=True)
        for clip in clips:
            name = f"{clip.audio_id}.wav"
            path = destination / name
            source = path if path.exists() else staging / name
            if not source.exists():
                continue
            duration, audio_hash = decoded_audio(source)
            if audio_hash in audio_hashes:
                continue
            if source != path:
                os.replace(source, path)
            row = asdict(clip)
            row.update(audio=path.relative_to(output).as_posix(), duration_seconds=duration, audio_sha256=audio_hash)
            collected[split].append(row)
            audio_hashes.add(audio_hash)
            if len(collected[split]) == targets[split]:
                break
        if len(collected[split]) != targets[split]:
            raise ValueError(f"Needed {targets[split]} {split} clips, validated {len(collected[split])}.")
    validate_splits(collected)
    for split, rows in collected.items():
        write_text(output / f"{split}.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return collected


def prepare(output, workers):
    selected = select_clips(download_metadata(), TARGETS, reserve=100)
    collected = _materialize(output, workers, selected, TARGETS, ".staging")
    report = {
        "gate": "PASS",
        "dataset": "voxpopuli-en",
        "counts": {split: len(rows) for split, rows in collected.items()},
        "sample_rate": SAMPLE_RATE,
        "speaker_overlap": 0,
        "session_overlap": 0,
        "exact_or_near_duplicate_transcript_overlap": 0,
        "audio_checksum_overlap": 0,
        "transcript_similarity": "character trigram Jaccard >= 0.85",
        "word_timestamps_available": False,
        "archive_revision": ARCHIVE_REVISION,
        "annotations_sha256": ANNOTATIONS_SHA,
    }
    write_text(output / "report.json", json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report) + "\n")


def prepare_fresh(output, workers, existing=None, limit=1_000):
    if limit < 1:
        raise ValueError("The fresh split limit must be positive.")
    candidates = [output] if existing is None else ([existing] if isinstance(existing, Path) else existing)
    manifest_paths = {}
    for candidate in candidates:
        paths = [candidate / f"{split}.jsonl" for split in TARGETS] if candidate.is_dir() else [candidate]
        for path in paths:
            split = path.stem
            if split not in TARGETS or split in manifest_paths:
                raise ValueError("Existing inputs must name the train, dev and test manifests exactly once.")
            manifest_paths[split] = path
    if manifest_paths.keys() != TARGETS.keys():
        raise ValueError("Existing inputs must include the train, dev and test manifests.")

    excluded = []
    manifest_hashes = {}
    for split in TARGETS:
        raw = manifest_paths[split].read_bytes()
        manifest_hashes[split] = hashlib.sha256(raw).hexdigest()
        excluded.extend(json.loads(line) for line in raw.splitlines())
    selected = select_clips(
        download_metadata(),
        {"test": limit},
        reserve=100,
        source_splits=("train", "dev", "test"),
        excluded=excluded,
        identity_exclusion=False,
    )
    collected = _materialize(output, workers, {"fresh": selected["test"]}, {"fresh": limit}, ".staging-fresh")
    if {row["audio_sha256"] for row in collected["fresh"]} & {row["audio_sha256"] for row in excluded}:
        raise ValueError("The fresh split shares audio checksums with an existing split.")
    fresh_speakers = {row["speaker_id"] for row in collected["fresh"]}
    fresh_sessions = {row["session_id"] for row in collected["fresh"]}
    speaker_overlap = len(fresh_speakers & {row["speaker_id"] for row in excluded})
    session_overlap = len(fresh_sessions & {row["session_id"] for row in excluded})
    report = {
        "gate": "PASS",
        "dataset": "voxpopuli-en",
        "counts": {split: len(rows) for split, rows in collected.items()},
        "sample_rate": SAMPLE_RATE,
        "source_splits": ["train", "dev", "test"],
        "hash_pool": "test",
        "reserve": 100,
        "existing_manifest_sha256": manifest_hashes,
        "split_independence": "recording and transcript; speakers and sessions may overlap",
        "audio_id_overlap": 0,
        "speaker_overlap": speaker_overlap,
        "session_overlap": session_overlap,
        "exact_or_near_duplicate_transcript_overlap": 0,
        "audio_checksum_overlap": 0,
        "transcript_similarity": "character trigram Jaccard >= 0.85",
        "word_timestamps_available": False,
        "archive_revision": ARCHIVE_REVISION,
        "annotations_sha256": ANNOTATIONS_SHA,
    }
    write_text(output / "fresh-report.json", json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--existing", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=1_000)
    arguments = parser.parse_args()
    if not arguments.fresh and (arguments.existing is not None or arguments.limit != 1_000):
        parser.error("--existing and --limit require --fresh")
    if arguments.fresh:
        prepare_fresh(arguments.output, arguments.workers, arguments.existing, arguments.limit)
    else:
        prepare(arguments.output, arguments.workers)
