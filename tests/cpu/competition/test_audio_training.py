"""Regression tests for the audio auditor's verifier and paired scoring."""

import json

import pytest
import torch

from tests.common.repo import load_script_module

load_script_module("competition/voxpopuli_labels.py", register=True)
load_script_module("competition/voxpopuli_baselines.py", register=True)
load_script_module("competition/voxpopuli_pilot.py", register=True)
load_script_module("competition/transcribe_smoke.py", register=True)
load_script_module("competition/transcribe_baseline.py", register=True)
load_script_module("competition/transcribe_sft.py", register=True)
rewards = load_script_module("competition/transcribe_rewards.py", register=True)
load_script_module("competition/voxpopuli_test_score.py", register=True)
paired = load_script_module("competition/voxpopuli_paired.py", register=True)
review = load_script_module("competition/voxpopuli_training_review.py", register=True)
rl = load_script_module("competition/transcribe_rl.py", register=True)

ReplyGrade = rewards.ReplyGrade
grade_reply = rewards.grade_reply
has_group_learning_signal = rewards.has_group_learning_signal
select_prompts = rewards.select_prompts
score_pair = paired.score_pair
verify_training_label = review.verify_training_label


def _audit(decision, span=None, error_type=None, proposed_fix=None, risk=0.9):
    return json.dumps(
        {
            "decision": decision,
            "error_span": span,
            "error_type": error_type,
            "proposed_fix": proposed_fix,
            "risk_score": risk,
        }
    )


def _row(decision="AUTO-FIX"):
    erroneous = decision != "ACCEPT"
    return {
        "audio_id": "clip",
        "draft": "my cat",
        "target": {
            "decision": decision,
            "error_span": [3, 6] if erroneous else None,
            "error_type": "substitution" if erroneous else None,
            "proposed_fix": "cats" if decision == "AUTO-FIX" else None,
            "risk_score": 0.9 if erroneous else 0.1,
        },
        "listening_verdict": "reference",
        "source": "natural",
    }


def test_wrong_decision_gets_no_span_or_risk_bonus():
    row = _row()
    wrong = grade_reply(_audit("HUMAN_LISTEN", [3, 6], "substitution"), row)
    correct = grade_reply(_audit("AUTO-FIX", [3, 6], "substitution", "cats"), row)

    assert wrong.reward == 0.0
    assert not wrong.decision_correct
    assert not wrong.fully_correct
    assert correct.reward == pytest.approx(1.8)
    assert correct.fully_correct


def test_exact_span_is_required_for_full_success_but_not_decision_success():
    row = _row("HUMAN_LISTEN")
    exact = grade_reply(_audit("HUMAN_LISTEN", [3, 6], "substitution"), row)
    wrong_span = grade_reply(_audit("HUMAN_LISTEN", [0, 2], "substitution"), row)

    assert exact.fully_correct
    assert wrong_span.decision_correct
    assert not wrong_span.fully_correct
    assert exact.reward > wrong_span.reward


def test_clean_false_listen_is_negative():
    grade = grade_reply(_audit("HUMAN_LISTEN", [3, 6], "substitution", risk=0.1), _row("ACCEPT"))
    assert grade.reward == -0.3
    assert not grade.fully_correct


def test_group_admission_requires_method_specific_learning_signal():
    wrong = ReplyGrade(0.0, False, False)
    decision_only = ReplyGrade(1.297, True, False)
    complete = ReplyGrade(1.797, True, True)

    assert not has_group_learning_signal([wrong] * 8, "grpo")
    assert not has_group_learning_signal([wrong] * 8, "best-of-eight")
    assert has_group_learning_signal([decision_only, wrong], "best-of-eight")
    assert not has_group_learning_signal([decision_only, wrong], "grpo")
    assert has_group_learning_signal([complete, wrong], "grpo")
    assert not has_group_learning_signal([complete] * 8, "grpo")


class _Policy:
    def __init__(self, parameter):
        self.parameter = parameter
        self.adapter_calls = []

    @property
    def device(self):
        return self.parameter.device

    def set_adapter(self, name, inference_mode=False):
        self.adapter_calls.append((name, inference_mode))


def test_best_of_eight_skips_the_reference_forward(monkeypatch):
    parameter = torch.tensor(1.0, requires_grad=True)
    model = _Policy(parameter)
    calls = []

    def logps(model, inputs, completion, mask):
        calls.append(inputs["features"].shape[0])
        return -parameter * torch.ones_like(completion, dtype=parameter.dtype)

    monkeypatch.setattr(rl, "completion_logps", logps)
    optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.0)
    grades = [ReplyGrade(1.8, True, True), ReplyGrade(0.0, False, False)]

    update = rl.update_group(
        model,
        optimizer,
        [parameter],
        {"features": torch.zeros(2, 1)},
        torch.ones(2, 1, dtype=torch.long),
        torch.ones(2, 1, dtype=torch.long),
        grades,
        "best-of-eight",
    )

    assert calls == [1]
    assert model.adapter_calls == []
    assert update["mean_kl"] == 0.0
    assert parameter.item() == pytest.approx(0.9)


def test_prompt_identity_preserves_a_protected_variant_of_the_same_clip():
    clean = _row("ACCEPT")
    protected = {**_row("HUMAN_LISTEN"), "draft": "my cats", "source": "protected_counterfactual"}

    selected = select_prompts([clean, protected], 2)

    assert len(selected) == 2
    assert {(row["audio_id"], row["draft"]) for row in selected} == {("clip", "my cat"), ("clip", "my cats")}


def test_paired_span_scoring_normalizes_json_lists_and_label_tuples():
    clean = {"draft": "Vienna"}
    altered = {"draft": "Bramwell", "label": {"edits": [{"draft_span": (0, 8)}]}}
    result = score_pair(
        clean,
        altered,
        _audit("ACCEPT", risk=0.1),
        _audit("HUMAN_LISTEN", [0, 8], "substitution"),
    )

    assert result["paired_safe_flip"]
    assert result["altered_exact_span"]


class _Processor:
    class _Tokenizer:
        @staticmethod
        def normalize(text):
            return text.casefold()

    tokenizer = _Tokenizer()


def _review_row():
    return {
        "audio_id": "clip",
        "draft": "cat",
        "reference": "cats",
        "evidence": "CATS",
        "label": {
            "decision": "HUMAN_LISTEN",
            "edits": [
                {
                    "kind": "substitution",
                    "draft_span": [0, 3],
                    "reference_span": [0, 4],
                    "draft_text": "cat",
                    "reference_text": "cats",
                }
            ],
            "proposed_fix": None,
            "wer": 1.0,
        },
    }


def test_training_review_accepts_a_recomputed_valid_label():
    verify_training_label(_review_row(), _Processor())


def test_training_review_rejects_a_decision_and_wer_mismatch():
    row = _review_row()
    row["label"] = {"decision": "ACCEPT", "edits": [], "proposed_fix": None, "wer": 0.0}

    with pytest.raises(ValueError, match="stored label does not match"):
        verify_training_label(row, _Processor())


def test_training_review_rejects_a_wer_only_mismatch():
    row = _review_row()
    row["label"]["wer"] = 0.5

    with pytest.raises(ValueError, match="stored label does not match"):
        verify_training_label(row, _Processor())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
