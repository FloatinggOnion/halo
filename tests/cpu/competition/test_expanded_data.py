"""Regression tests for deterministic expanded VoxPopuli training data."""

from collections import Counter
from copy import deepcopy

import pytest

from tests.common.repo import load_script_module

labels = load_script_module("competition/voxpopuli_labels.py", register=True)
autofix = load_script_module("competition/voxpopuli_autofix.py", register=True)
baselines = load_script_module("competition/voxpopuli_baselines.py", register=True)
pilot = load_script_module("competition/voxpopuli_pilot.py", register=True)
review = load_script_module("competition/voxpopuli_training_review.py", register=True)
expanded = load_script_module("competition/voxpopuli_expanded.py", register=True)


def _clean_row(audio_id, text, evidence=None):
    return {
        "audio_id": audio_id,
        "audio": f"audio/train/{audio_id}.wav",
        "audio_sha256": f"sha-{audio_id}",
        "draft": text,
        "reference": text,
        "evidence": text if evidence is None else evidence,
        "label": labels.label_draft(text, text, text if evidence is None else evidence).model_dump(mode="json"),
    }


def test_train_and_fresh_pools_are_disjoint_and_do_not_reuse_legacy_values():
    train = expanded.TRAIN_REPLACEMENTS
    fresh = expanded.FRESH_REPLACEMENTS
    assert train.keys() == fresh.keys() == {"entity", "number"}
    for kind in ("entity", "number"):
        assert len(set(train[kind])) == len(train[kind])
        assert len(set(fresh[kind])) == len(fresh[kind])
        assert set(train[kind]).isdisjoint(fresh[kind])
    assert {name.casefold() for name in train["entity"]}.isdisjoint(labels.PLACE_NAMES)
    assert {name.casefold() for name in fresh["entity"]}.isdisjoint(labels.PLACE_NAMES)
    assert "Bramwell" not in (*train["entity"], *fresh["entity"])
    assert {"417.8", "618.4"}.isdisjoint(fresh["number"])
    assert {"417.8", "618.4"}.isdisjoint(train["number"])


def test_varied_number_preserves_currency_per_mille_and_exact_json_spans():
    row = _clean_row("number", "The fee was €417.8‰ for members")

    variant = expanded.varied_counterfactual(row, "number", ("417.8", "999.25"), "test")
    repeat = expanded.varied_counterfactual(row, "number", ("417.8", "999.25"), "test")

    assert variant == repeat
    assert variant["draft"] == "The fee was €999.25‰ for members"
    start = row["draft"].index("€417.8‰")
    assert variant["original_span"] == (start, start + len("€417.8‰"))
    assert variant["label"]["decision"] == "HUMAN_LISTEN"
    assert variant["label"]["proposed_fix"] is None
    assert len(variant["label"]["edits"]) == 1
    edit = variant["label"]["edits"][0]
    assert edit["kind"] == "substitution"
    assert edit["draft_span"] == [start, start + len("€999.25‰")]
    assert edit["reference_span"] == [start, start + len("€417.8‰")]
    assert edit["draft_text"] == "€999.25‰"
    assert edit["reference_text"] == "€417.8‰"


def test_varied_entity_occurrence_is_deterministic_and_requires_clean_alignment():
    row = _clean_row("entity", "France meets Europe")

    second = expanded.varied_counterfactual(row, "entity", ("Aldenfell",), "test", occurrence=1)

    assert second["draft"] == "France meets Aldenfell"
    assert expanded.varied_counterfactual(row, "entity", ("Aldenfell",), "test", occurrence=2) is None
    misaligned = {**row, "draft": "France met Europe"}
    assert expanded.varied_counterfactual(misaligned, "entity", ("Aldenfell",), "test") is None
    not_clean = {**row, "label": {**row["label"], "decision": "HUMAN_LISTEN"}}
    assert expanded.varied_counterfactual(not_clean, "entity", ("Aldenfell",), "test") is None


def test_suffix_counterfactual_is_an_independently_verified_single_autofix():
    row = _clean_row("suffix", "These members support the proposal today")

    variant = expanded.suffix_counterfactual(row)
    custom = expanded.suffix_counterfactual(row, replacements={"support": "supported"})

    assert variant["draft"] == "These member support the proposal today"
    assert variant["fix_verification"] == "independent_asr_context"
    assert variant["label"]["decision"] == "AUTO-FIX"
    assert variant["label"]["proposed_fix"] == "members"
    assert len(variant["label"]["edits"]) == 1
    edit = variant["label"]["edits"][0]
    assert edit["kind"] == "substitution"
    assert edit["draft_span"] == [6, 12]
    assert edit["reference_span"] == [6, 13]
    assert edit["draft_text"] == "member"
    assert edit["reference_text"] == "members"
    assert custom["draft"] == "These members supported the proposal today"
    assert custom["label"]["proposed_fix"] == "support"
    unsupported = _clean_row("unsupported", "These members support the proposal today", "unrelated words")
    assert expanded.suffix_counterfactual(unsupported) is None


def _expanded_fixture():
    rows = [
        _clean_row("a-existing", "France met 12 delegates"),
        _clean_row("b-entity", "France welcomes visitors"),
        _clean_row("c-suffix", "These members support the proposal today"),
        _clean_row("d-hard", "A plain sentence remains completely unchanged"),
    ]
    existing = [review.training_target(row) for row in rows]
    old_variant = expanded.varied_counterfactual(rows[0], "entity", ("Oldbridge",), "existing")
    existing.append({**review.training_target(old_variant, "reference"), "source": "protected_counterfactual"})
    return rows, existing


def test_expanded_targets_preserve_identities_and_report_exact_provenance(monkeypatch):
    rows, existing = _expanded_fixture()
    original_rows = deepcopy(rows)
    original_targets = deepcopy(existing)

    def legacy_must_not_run(*args):
        raise AssertionError("legacy counterfactual must not be invoked")

    monkeypatch.setattr(labels, "counterfactual", legacy_must_not_run)
    targets, provenance = expanded.build_expanded_targets(rows, existing, 1, 1, 1)
    repeated, repeated_provenance = expanded.build_expanded_targets(rows, existing, 1, 1, 1)

    assert rows == original_rows
    assert existing == original_targets
    assert targets == repeated
    assert provenance == repeated_provenance
    identities = [(row["audio_id"], row["draft"]) for row in targets]
    assert len(identities) == len(set(identities)) == len(existing) + 2
    by_identity = dict(zip(identities, targets, strict=True))
    for old in existing:
        current = by_identity[(old["audio_id"], old["draft"])]
        assert current["target"]["draft_text"] is not None or current["target"]["error_span"] is None
        current_legacy = {**current, "target": {key: value for key, value in current["target"].items() if key != "draft_text"}}
        old_legacy = {**old, "target": {key: value for key, value in old["target"].items() if key != "draft_text"}}
        if old["source"] == "natural" and current["source"] != "natural":
            assert {**current_legacy, "source": "natural"} == old_legacy
        else:
            assert current_legacy == old_legacy

    protected = next(row for row in targets if row["source"] == "protected_counterfactual" and row["audio_id"] == "b-entity")
    suffix = next(row for row in targets if row["source"] == "verified_suffix_counterfactual")
    assert protected["target"]["decision"] == "HUMAN_LISTEN"
    assert protected["target"]["error_span"] == [0, len(protected["draft"].split()[0])]
    assert protected["target"]["error_type"] == "substitution"
    assert protected["target"]["proposed_fix"] is None
    assert suffix["target"]["decision"] == "AUTO-FIX"
    assert suffix["target"]["proposed_fix"] == "members"
    assert suffix["target"]["error_span"] == [6, 12]
    assert suffix["fix_verification"] == "independent_asr_context"
    assert suffix["listening_verdict"] is None
    assert provenance == {
        "protected_clean": ["b-entity"],
        "suffix_clean": ["c-suffix"],
        "hard_clean": ["d-hard"],
        "protected_counterfactual": [
            {"audio_id": "b-entity", "kind": "entity", "draft": protected["draft"]}
        ],
        "verified_suffix_counterfactual": [
            {
                "audio_id": "c-suffix",
                "draft": "These member support the proposal today",
                "fix_verification": "independent_asr_context",
            }
        ],
        "existing_protected_clips": ["a-existing"],
    }
    assert sum(row["audio_id"] == "a-existing" for row in targets) == 2


def test_fresh_pairs_are_frozen_unique_and_balanced_without_legacy_counterfactual(monkeypatch):
    rows = [
        _clean_row("a-entity", "France is ready"),
        _clean_row("b-number", "The total was 12"),
        _clean_row("c-entity", "Germany is ready"),
        _clean_row("d-number", "The total was 13"),
    ]

    def legacy_must_not_run(*args):
        raise AssertionError("legacy counterfactual must not be invoked")

    monkeypatch.setattr(labels, "counterfactual", legacy_must_not_run)
    pairs = expanded.build_fresh_pairs(rows, limit=4)

    assert pairs == expanded.build_fresh_pairs(list(reversed(rows)), limit=4)
    assert [pair["pair_id"] for pair in pairs] == [f"fresh-{index:04d}" for index in range(4)]
    assert Counter(pair["kind"] for pair in pairs) == {"entity": 2, "number": 2}
    assert len({pair["clean"]["audio_id"] for pair in pairs}) == 4
    for pair in pairs:
        assert set(pair) == {"pair_id", "kind", "clean", "altered"}
        assert pair["altered"]["original_draft"] == pair["clean"]["draft"]
        replacement = pair["altered"]["label"]["edits"][0]["draft_text"]
        assert replacement in expanded.FRESH_REPLACEMENTS[pair["kind"]]
        assert replacement not in {"Bramwell", "417.8", "618.4"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
