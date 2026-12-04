"""Build deterministic expanded training controls and fresh counterfactual pairs."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from voxpopuli_autofix import INFLECTION_REPLACEMENTS
from voxpopuli_baselines import read_rows
from voxpopuli_labels import (
    PLACE_NAMES,
    label_draft,
    minor_suffix_edit,
    number_token,
    supports_context,
    tokens,
    verify_label,
)
from voxpopuli_training_review import training_target

TRAIN_REPLACEMENTS = {
    "entity": ("Aldenfell", "Briarholm", "Cinderport", "Dunvarrow", "Elmridge", "Fennwick"),
    "number": ("231.6", "365.7", "582.9", "754.2", "846.3", "908.1"),
}
FRESH_REPLACEMENTS = {
    "entity": ("Glimmerfen", "Hallowick", "Ivernook", "Jorvallen", "Kestrelby", "Lumenhay"),
    "number": ("129.4", "273.9", "486.2", "735.6", "852.1", "964.7"),
}
FIX_VERIFICATION = "independent_asr_context"


def _validate_occurrence(occurrence):
    if not isinstance(occurrence, int) or occurrence < 0:
        raise ValueError("Counterfactual occurrence must be a non-negative integer.")


def _clean_alignment(row):
    if row["label"]["decision"] != "ACCEPT":
        return None
    draft = tokens(row["draft"])
    reference = tokens(row["reference"])
    if [token.normalized for token in draft] != [token.normalized for token in reference]:
        return None
    return draft, reference, tokens(row["evidence"])


def _build_variant(row, token, replacement, kind, fix_verification=None):
    draft = row["draft"]
    modified = draft[: token.start] + replacement + draft[token.end :]
    label = label_draft(modified, row["reference"], row["evidence"])
    verify_label(label, modified, row["reference"])
    variant = {
        **row,
        "draft": modified,
        "original_draft": draft,
        "original_span": (token.start, token.end),
        "counterfactual_kind": kind,
        "whisper_mean_token_logprob": None,
        "whisper_normalized_text_match": None,
        "normalization_equivalent_raw_edits": None,
        "label": label.model_dump(mode="json"),
    }
    if fix_verification is not None:
        variant["fix_verification"] = fix_verification
    return variant, label


def _require_single_edit(label, token, reference, decision):
    if (
        label.decision != decision
        or len(label.edits) != 1
        or label.edits[0].kind != "substitution"
        or label.edits[0].draft_span[0] != token.start
        or label.edits[0].reference_span != (reference.start, reference.end)
    ):
        raise ValueError(f"The counterfactual did not produce exactly one {decision} substitution.")


def varied_counterfactual(row, kind, replacements, namespace, occurrence=0):
    """Replace one eligible name or number using a stable namespace-specific pool choice."""
    _validate_occurrence(occurrence)
    if kind not in ("entity", "number"):
        raise ValueError(f"Unsupported counterfactual kind: {kind}")
    if not namespace:
        raise ValueError("A counterfactual replacement namespace is required.")
    choices = tuple(replacements)
    if not choices:
        raise ValueError("A counterfactual replacement pool cannot be empty.")
    aligned = _clean_alignment(row)
    if aligned is None:
        return None
    draft, reference, evidence = aligned
    eligible = []
    for index, token in enumerate(draft):
        original = reference[index]
        if kind == "entity":
            if original.normalized not in PLACE_NAMES or not original.raw.istitle():
                continue
        elif not number_token(original):
            continue
        if supports_context(evidence, reference, index):
            eligible.append((token, original))
    if occurrence >= len(eligible):
        return None
    token, original = eligible[occurrence]
    candidates = []
    for choice in choices:
        candidate = choice
        if kind == "number":
            currency = re.search(r"[$€£]", original.raw)
            if currency:
                candidate = currency[0] + candidate
            if original.normalized.endswith(("%", "‰")):
                candidate += original.normalized[-1]
        if [word.normalized for word in tokens(candidate)] != [original.normalized]:
            candidates.append(candidate)
    if not candidates:
        return None
    material = "\0".join((namespace, row["audio_id"], kind, str(occurrence))).encode()
    replacement = candidates[int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % len(candidates)]
    variant, label = _build_variant(row, token, replacement, kind)
    _require_single_edit(label, token, original, "HUMAN_LISTEN")
    if label.edits[0].draft_span != (token.start, token.start + len(replacement)):
        raise ValueError("The varied counterfactual has an incorrect draft span.")
    return variant


def suffix_counterfactual(row, replacements=None, occurrence=0):
    """Create one independently corroborated minor-suffix error from a clean row."""
    _validate_occurrence(occurrence)
    replacement_map = INFLECTION_REPLACEMENTS if replacements is None else replacements
    aligned = _clean_alignment(row)
    if aligned is None:
        return None
    draft, reference, evidence = aligned
    if len(reference) < 4:
        return None
    eligible = []
    for index, token in enumerate(draft):
        original = reference[index]
        if token.raw not in replacement_map or token.raw != original.raw:
            continue
        replacement = replacement_map[token.raw]
        changed = tokens(replacement)
        if (
            len(changed) == 1
            and minor_suffix_edit(changed[0], original)
            and supports_context(evidence, reference, index)
        ):
            eligible.append((token, original, replacement))
    if occurrence >= len(eligible):
        return None
    token, original, replacement = eligible[occurrence]
    variant, label = _build_variant(row, token, replacement, "suffix", FIX_VERIFICATION)
    _require_single_edit(label, token, original, "AUTO-FIX")
    if (
        label.proposed_fix != original.raw
        or label.edits[0].draft_span != (token.start, token.start + len(replacement))
    ):
        raise ValueError("The suffix counterfactual must propose its exact reference word.")
    return variant


def _sorted_labels(labels):
    rows = list(labels.values()) if isinstance(labels, dict) else list(labels)
    rows.sort(key=lambda row: (row["audio_id"], row["draft"]))
    identities = [(row["audio_id"], row["draft"]) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Expanded data generation requires unique label identities.")
    return rows


def _validate_limit(limit, name):
    if not isinstance(limit, int) or limit < 0:
        raise ValueError(f"{name} must be a non-negative integer.")


def _kind_order(counts):
    return tuple(sorted(("entity", "number"), key=lambda kind: (counts[kind], kind)))


def _protected_variant(row, pools, namespace, counts):
    for kind in _kind_order(counts):
        variant = varied_counterfactual(row, kind, pools[kind], namespace)
        if variant is not None:
            return kind, variant
    return None


def build_expanded_targets(
    labels, existing_targets, protected_limit=200, suffix_limit=200, hard_clean_limit=200
):
    """Preserve existing targets, pair selected clean rows, and return generation provenance."""
    for limit, name in (
        (protected_limit, "protected_limit"),
        (suffix_limit, "suffix_limit"),
        (hard_clean_limit, "hard_clean_limit"),
    ):
        _validate_limit(limit, name)
    targets = []
    for existing in existing_targets:
        target = dict(existing)
        audit = dict(target["target"])
        if "draft_text" not in audit:
            span = audit["error_span"]
            audit["draft_text"] = target["draft"][slice(*span)] if span is not None else None
        target["target"] = audit
        targets.append(target)
    identities = [(target["audio_id"], target["draft"]) for target in targets]
    if len(identities) != len(set(identities)):
        raise ValueError("Existing training targets contain a duplicate audio_id and draft.")
    positions = {identity: index for index, identity in enumerate(identities)}
    seen = set(identities)
    natural_clean = {
        identity
        for identity, target in zip(identities, existing_targets, strict=True)
        if target.get("source") == "natural" and target["target"]["decision"] == "ACCEPT"
    }
    existing_protected = sorted(
        {
            target["audio_id"]
            for target in existing_targets
            if target.get("source") in ("protected_clean", "protected_counterfactual")
        }
    )
    reserved = set(existing_protected)
    provenance = {
        "protected_clean": [],
        "suffix_clean": [],
        "hard_clean": [],
        "protected_counterfactual": [],
        "verified_suffix_counterfactual": [],
        "existing_protected_clips": existing_protected,
    }
    rows = _sorted_labels(labels)

    protected_counts = {"entity": 0, "number": 0}
    for row in rows:
        if len(provenance["protected_clean"]) == protected_limit:
            break
        identity = (row["audio_id"], row["draft"])
        if row["audio_id"] in reserved or identity not in natural_clean:
            continue
        selected = _protected_variant(row, TRAIN_REPLACEMENTS, "train", protected_counts)
        if selected is None:
            continue
        kind, variant = selected
        altered_identity = (variant["audio_id"], variant["draft"])
        if altered_identity in seen:
            continue
        targets[positions[identity]]["source"] = "protected_clean"
        target = {**training_target(variant), "source": "protected_counterfactual"}
        targets.append(target)
        seen.add(altered_identity)
        reserved.add(row["audio_id"])
        protected_counts[kind] += 1
        provenance["protected_clean"].append(row["audio_id"])
        provenance["protected_counterfactual"].append(
            {"audio_id": row["audio_id"], "kind": kind, "draft": variant["draft"]}
        )

    for row in rows:
        if len(provenance["suffix_clean"]) == suffix_limit:
            break
        identity = (row["audio_id"], row["draft"])
        if row["audio_id"] in reserved or identity not in natural_clean:
            continue
        variant = suffix_counterfactual(row)
        if variant is None or (variant["audio_id"], variant["draft"]) in seen:
            continue
        target = training_target(variant)
        if target.get("fix_verification") != FIX_VERIFICATION or target.get("listening_verdict") is not None:
            raise ValueError("A synthetic automatic fix must retain machine-only verification metadata.")
        target["source"] = "verified_suffix_counterfactual"
        targets[positions[identity]]["source"] = "suffix_clean"
        targets.append(target)
        seen.add((variant["audio_id"], variant["draft"]))
        reserved.add(row["audio_id"])
        provenance["suffix_clean"].append(row["audio_id"])
        provenance["verified_suffix_counterfactual"].append(
            {
                "audio_id": row["audio_id"],
                "draft": variant["draft"],
                "fix_verification": FIX_VERIFICATION,
            }
        )

    for row in rows:
        if len(provenance["hard_clean"]) == hard_clean_limit:
            break
        identity = (row["audio_id"], row["draft"])
        if row["audio_id"] in reserved or identity not in natural_clean:
            continue
        targets[positions[identity]]["source"] = "hard_clean"
        reserved.add(row["audio_id"])
        provenance["hard_clean"].append(row["audio_id"])

    return targets, provenance


def build_fresh_pairs(labels, limit=200):
    """Build one frozen fresh-pool pair per clip, balancing entity and number kinds."""
    _validate_limit(limit, "limit")
    pairs = []
    counts = {"entity": 0, "number": 0}
    used_clips = set()
    for row in _sorted_labels(labels):
        if len(pairs) == limit:
            break
        if row["audio_id"] in used_clips:
            continue
        selected = _protected_variant(row, FRESH_REPLACEMENTS, "fresh", counts)
        if selected is None:
            continue
        kind, altered = selected
        used_clips.add(row["audio_id"])
        pairs.append(
            {
                "pair_id": f"fresh-{len(pairs):04d}",
                "kind": kind,
                "clean": row,
                "altered": altered,
            }
        )
        counts[kind] += 1
    return pairs


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    expanded = commands.add_parser("expanded-targets")
    expanded.add_argument("labels", type=Path)
    expanded.add_argument("existing_targets", type=Path)
    expanded.add_argument("output", type=Path)
    expanded.add_argument("--protected-limit", type=int, default=200)
    expanded.add_argument("--suffix-limit", type=int, default=200)
    expanded.add_argument("--hard-clean-limit", type=int, default=200)
    fresh = commands.add_parser("fresh-pairs")
    fresh.add_argument("labels", type=Path)
    fresh.add_argument("output", type=Path)
    fresh.add_argument("--limit", type=int, default=200)
    args = parser.parse_args(argv)

    labels, _ = read_rows(args.labels)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "expanded-targets":
        existing, _ = read_rows(args.existing_targets)
        targets, provenance = build_expanded_targets(
            labels, existing, args.protected_limit, args.suffix_limit, args.hard_clean_limit
        )
        _write_jsonl(args.output / "targets.jsonl", targets)
        (args.output / "provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        report = {"targets": len(targets), "provenance": provenance}
    else:
        pairs = build_fresh_pairs(labels, args.limit)
        _write_jsonl(args.output / "pairs.jsonl", pairs)
        report = {
            "pairs": len(pairs),
            "kinds": {
                kind: sum(pair["kind"] == kind for pair in pairs) for kind in ("entity", "number")
            },
        }
    sys.stdout.write(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
