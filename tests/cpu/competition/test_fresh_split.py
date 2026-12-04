"""Selection and exclusion tests for the fresh VoxPopuli split."""

import csv
import gzip
import io

import pytest

from tests.common.repo import load_script_module

voxpopuli = load_script_module("competition/voxpopuli.py", register=True)


def _identity(hash_split, name):
    for index in range(1_000):
        speaker = f"{name}-speaker-{index}"
        session = f"{name}-session-{index}"
        if voxpopuli.split_for("speaker", speaker) == hash_split == voxpopuli.split_for("session", session):
            return speaker, session
    raise AssertionError(f"No test identity found for {name}.")


def _row(source_split, hash_split, name, text):
    speaker, session = _identity(hash_split, name)
    return {
        "split": source_split,
        "speaker_id": speaker,
        "session_id": session,
        "original_text": text,
        "normed_text": text,
        "vad": "[[0, 3]]",
        "id_": "clip",
    }


def _blob(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(
        stream,
        fieldnames=("split", "speaker_id", "session_id", "original_text", "normed_text", "vad", "id_"),
        delimiter="|",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(stream.getvalue().encode())


def _audio_id(row):
    return f"{row['session_id']}-{row['id_']}"


def _manifest_row(row, **overrides):
    values = {
        "audio_id": _audio_id(row),
        "speaker_id": row["speaker_id"],
        "session_id": row["session_id"],
        "normalized_text": row["normed_text"],
    }
    values.update(overrides)
    return values


def test_default_source_filter_matches_legacy_targets():
    rows = [
        _row("train", "test", "train-source", "A train source transcript."),
        _row("dev", "test", "dev-source", "A development source transcript."),
        _row("test", "test", "test-source", "A test source transcript."),
        _row("test", "train", "wrong-pool", "A transcript from another hash pool."),
    ]

    legacy = voxpopuli.select_clips(_blob(rows), {"test": 1}, reserve=0)
    explicit = voxpopuli.select_clips(_blob(rows), {"test": 1}, reserve=0, source_splits=None, excluded=())
    all_sources = voxpopuli.select_clips(
        _blob(rows), {"test": 3}, reserve=0, source_splits=("train", "dev", "test")
    )

    assert [clip.audio_id for clip in legacy["test"]] == [_audio_id(rows[2])]
    assert legacy == explicit
    assert {clip.audio_id for clip in all_sources["test"]} == {_audio_id(row) for row in rows[:3]}


def test_exclusion_covers_clip_speaker_session_and_transcript_matches():
    original = "The committee discussed the detailed annual budget proposal for several hours yesterday."
    near = "The committee discussed the detailed annual budget proposals for several hours yesterday."
    assert voxpopuli.TranscriptIndex([voxpopuli.comparable_text(original)]).contains_match(
        voxpopuli.comparable_text(near)
    )
    rows = [
        _row("train", "test", "same-audio", "A unique transcript for the excluded audio."),
        _row("dev", "test", "same-speaker", "Another unique transcript for the excluded speaker."),
        _row("test", "test", "same-session", "A third unique transcript for the excluded session."),
        _row("train", "test", "same-text", original),
        _row("dev", "test", "near-text", near),
        _row("test", "test", "survivor", "An unrelated account of mountains, rivers, and changing weather."),
    ]
    excluded = [
        _manifest_row(rows[0]),
        _manifest_row(rows[1], audio_id="different-audio"),
        _manifest_row(rows[2], audio_id="another-audio", speaker_id="different-speaker"),
        _manifest_row(rows[3], audio_id="exact-source", speaker_id="exact-speaker", session_id="exact-session"),
        _manifest_row(rows[3], audio_id="near-source", speaker_id="near-speaker", session_id="near-session"),
    ]

    selected = voxpopuli.select_clips(
        _blob(rows),
        {"test": 1},
        reserve=0,
        source_splits=("train", "dev", "test"),
        excluded=excluded,
    )

    assert [clip.audio_id for clip in selected["test"]] == [_audio_id(rows[-1])]


def test_recording_fresh_mode_allows_speaker_overlap_but_not_audio_or_text_overlap():
    rows = [
        _row("train", "test", "used-audio", "The existing recording has a completely unique sentence."),
        _row("dev", "test", "new-audio", "Another recording has a different and independently useful sentence."),
    ]
    excluded = [_manifest_row(rows[0])]

    selected = voxpopuli.select_clips(
        _blob(rows),
        {"test": 1},
        reserve=0,
        source_splits=("train", "dev", "test"),
        excluded=excluded,
        identity_exclusion=False,
    )

    assert [clip.audio_id for clip in selected["test"]] == [_audio_id(rows[1])]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
