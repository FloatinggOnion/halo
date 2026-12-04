"""Regression tests for legacy and exact-substring audit schemas."""

import json

import pytest

from tests.common.repo import load_script_module

load_script_module("competition/voxpopuli_labels.py", register=True)
baselines = load_script_module("competition/voxpopuli_baselines.py", register=True)
rewards = load_script_module("competition/transcribe_rewards.py", register=True)
load_script_module("competition/voxpopuli_pilot.py", register=True)
review = load_script_module("competition/voxpopuli_training_review.py", register=True)

_OMIT = object()


def _audit(decision, span=None, error_type=None, proposed_fix=None, risk=0.9, draft_text=_OMIT):
    value = {
        "decision": decision,
        "error_span": span,
        "error_type": error_type,
        "proposed_fix": proposed_fix,
        "risk_score": risk,
    }
    if draft_text is not _OMIT:
        value["draft_text"] = draft_text
    return json.dumps(value)


def _source_row():
    return {
        "audio_id": "clip",
        "audio": "audio/train/clip.wav",
        "audio_sha256": "sha",
        "draft": "my cat",
        "label": {
            "decision": "AUTO-FIX",
            "edits": [
                {
                    "kind": "substitution",
                    "draft_span": [3, 6],
                    "reference_span": [3, 7],
                    "draft_text": "ignored stored text",
                    "reference_text": "cats",
                }
            ],
            "proposed_fix": "cats",
            "wer": 0.5,
        },
    }


def test_legacy_output_is_accepted_but_strict_output_requires_draft_text():
    raw = _audit("ACCEPT", risk=0.1)

    assert baselines.parse_audit(raw, "my cat")[2] is not None
    assert baselines.parse_audit(raw, "my cat", require_draft_text=True)[2] is None


def test_accept_with_null_error_fields_is_valid_strict_schema():
    raw = _audit("ACCEPT", risk=0.1, draft_text=None)

    _, auto, audit = baselines.parse_audit(raw, "my cat", require_draft_text=True)

    assert not auto
    assert audit is not None
    assert audit.draft_text is None


def test_draft_text_must_equal_the_raw_draft_slice_even_in_legacy_mode():
    raw = _audit("HUMAN_LISTEN", [3, 6], "substitution", draft_text="dog")

    assert baselines.parse_audit(raw, "my cat")[2] is None
    assert baselines.parse_audit(raw, "my cat", require_draft_text=True)[2] is None


def test_missing_word_uses_an_empty_draft_text():
    raw = _audit("HUMAN_LISTEN", [3, 3], "missing_word", draft_text="")

    _, _, audit = baselines.parse_audit(raw, "my cat", require_draft_text=True)

    assert audit is not None
    assert audit.draft_text == ""


@pytest.mark.parametrize(
    ("span", "error_type", "draft_text"),
    [
        ([3, 6], "substitution", ""),
        ([3, 6], "extra_word", ""),
        ([3, 3], "missing_word", None),
        (None, "unclear", "cat"),
    ],
)
def test_invalid_draft_text_shapes_are_rejected(span, error_type, draft_text):
    raw = _audit("HUMAN_LISTEN", span, error_type, draft_text=draft_text)

    assert baselines.parse_audit(raw, "my cat", require_draft_text=True)[2] is None


def test_generation_schema_defaults_to_legacy_and_rejects_unknown_versions():
    assert not baselines.resolve_audit_strict({})
    assert not baselines.resolve_audit_strict({"audit_schema": 1})
    assert baselines.resolve_audit_strict({"audit_schema": 2})
    with pytest.raises(ValueError, match="Unknown audit schema"):
        baselines.resolve_audit_strict({"audit_schema": 3})


def test_training_target_derives_draft_text_and_preserves_synthetic_confirmation():
    row = {**_source_row(), "fix_verification": "independent_asr_context"}

    target = review.training_target(row)

    assert target["target"]["draft_text"] == "cat"
    assert target["listening_verdict"] is None
    assert target["fix_verification"] == "independent_asr_context"
    assert baselines.confirmed_auto_fix(target)


def test_synthetic_fix_confirmation_is_distinct_from_listening():
    listened = review.training_target(_source_row(), "reference")
    synthetic = {
        **listened,
        "listening_verdict": None,
        "fix_verification": "independent_asr_context",
    }
    rejected = {**listened, "listening_verdict": "draft"}
    raw = _audit("AUTO-FIX", [3, 6], "substitution", "cats", draft_text="cat")

    assert rewards.grade_reply(raw, synthetic).fully_correct
    assert rewards.grade_reply(raw, rejected).reward == -1.5
    assert baselines.confirmed_auto_fix({"listening_verdict": "reference"})
    assert not baselines.confirmed_auto_fix({"listening_verdict": "draft"})


def test_unconfirmed_synthetic_auto_fix_cannot_create_a_training_target():
    with pytest.raises(ValueError, match="unconfirmed training target"):
        review.training_target(_source_row())


def test_new_target_rejects_a_legacy_rollout_without_draft_text():
    row = review.training_target(_source_row(), "reference")
    legacy = _audit("AUTO-FIX", [3, 6], "substitution", "cats")

    assert rewards.grade_reply(legacy, row).reward == -2.0


def test_old_listened_row_keeps_legacy_rollout_scoring():
    generated = review.training_target(_source_row(), "reference")
    target = {key: value for key, value in generated["target"].items() if key != "draft_text"}
    row = {**generated, "target": target}
    legacy = _audit("AUTO-FIX", [3, 6], "substitution", "cats")

    assert rewards.grade_reply(legacy, row).fully_correct


def test_platt_calibration_uses_binary_outcomes_and_preserves_score_order():
    scores = {"a": -2.0, "b": -1.0, "c": 1.0, "d": 2.0}
    parameters = baselines.fit_platt(scores, {"c", "d"})
    probabilities = baselines.apply_platt(scores, parameters)

    assert parameters["slope"] > 0
    assert list(probabilities) == list(scores)
    assert [probabilities[key] for key in scores] == sorted(probabilities.values())
    perfect = baselines.calibration_metrics({"a": 0.0, "b": 1.0}, {"b"})
    assert perfect["brier_score"] == 0.0
    assert perfect["expected_calibration_error"] == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
