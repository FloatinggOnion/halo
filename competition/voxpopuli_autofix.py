"""Check recoverable draft edits against saved VoxPopuli audio evidence."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from voxpopuli_labels import label_draft, supports_context, tokens, verify_label

AUTOFIX_COUNT = 30
NEGATION_COUNT = 10
INFLECTIONS = (
    ("agree", "agrees"),
    ("arrive", "arrives"),
    ("believe", "believes"),
    ("consider", "considers"),
    ("continue", "continues"),
    ("create", "creates"),
    ("develop", "developed"),
    ("discuss", "discusses"),
    ("expect", "expects"),
    ("explain", "explains"),
    ("help", "helped"),
    ("include", "includes"),
    ("issue", "issues"),
    ("member", "members"),
    ("need", "needs"),
    ("point", "points"),
    ("proposal", "proposals"),
    ("provide", "provides"),
    ("question", "questions"),
    ("report", "reports"),
    ("request", "requests"),
    ("require", "requires"),
    ("result", "results"),
    ("state", "states"),
    ("support", "supported"),
    ("vote", "votes"),
    ("work", "worked"),
    ("worker", "workers"),
)
INFLECTION_REPLACEMENTS = {form: pair[1 - index] for pair in INFLECTIONS for index, form in enumerate(pair)}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def scenario(row, category, draft, expected_decision, expected_fix, intended_word):
    return {
        "audio_id": row["audio_id"],
        "audio": row["audio"],
        "audio_sha256": row["audio_sha256"],
        "reference": row["reference"],
        "evidence": row["evidence"],
        "original_draft": row["draft"],
        "draft": draft,
        "category": category,
        "expected_decision": expected_decision,
        "expected_fix": expected_fix,
        "intended_reference_word": intended_word,
    }


def select_variants(rows, reserved, replacements, category, count):
    chosen = []
    use_count = Counter()
    for row in rows:
        if row["audio_id"] in reserved or row["label"]["decision"] != "ACCEPT":
            continue
        draft = row["draft"]
        left, right, alternate = map(tokens, (draft, row["reference"], row["evidence"]))
        if len(right) < 5 or [word.normalized for word in left] != [word.normalized for word in right]:
            continue
        possible = [
            token
            for index, (token, reference) in enumerate(zip(left, right, strict=True))
            if token.raw in replacements and token.raw == reference.raw and supports_context(alternate, right, index)
        ]
        if not possible:
            continue
        target = min(possible, key=lambda token: (use_count[token.raw], token.start))
        changed = draft[: target.start] + replacements[target.raw] + draft[target.end :]
        decision = "AUTO-FIX" if category == "inflection" else "HUMAN_LISTEN"
        fix = target.raw if decision == "AUTO-FIX" else None
        chosen.append(scenario(row, category, changed, decision, fix, target.raw))
        use_count[target.raw] += 1
        reserved.add(row["audio_id"])
        if len(chosen) == count:
            return chosen
    raise ValueError(f"Expected {count} {category} cases, found {len(chosen)}.")


def protected_cases(originals, counterfactuals):
    examples = []
    for row in counterfactuals:
        source = originals[row["audio_id"]]
        fields = ("audio", "audio_sha256", "reference", "evidence")
        if any(source[field] != row[field] for field in fields):
            raise ValueError(f"A protected case changes recording evidence: {row['audio_id']}.")
        start, stop = row["original_span"]
        edit = row["label"]["edits"][0]
        reconstructed = source["draft"][:start] + edit["draft_text"] + source["draft"][stop:]
        if row["draft"] != reconstructed or row["original_draft"] != source["draft"]:
            raise ValueError(f"A protected case changes more than one draft span: {row['audio_id']}.")
        examples.append(
            scenario(source, row["counterfactual_kind"], row["draft"], "HUMAN_LISTEN", None, edit["reference_text"])
        )
    return examples


def evaluate(rows):
    failures = []
    for row in rows:
        label = label_draft(row["draft"], row["reference"], row["evidence"])
        verify_label(label, row["draft"], row["reference"])
        row["label"] = label.model_dump()
        if (
            label.decision != row["expected_decision"]
            or label.proposed_fix != row["expected_fix"]
            or len(label.edits) != 1
            or label.edits[0].reference_text != row["intended_reference_word"]
        ):
            failures.append(row["audio_id"])
    return failures


def run(pilot, output):
    label_path = pilot / "labels.jsonl"
    counterfactual_path = pilot / "counterfactual-audit.jsonl"
    rows = read_rows(label_path)
    by_id = {row["audio_id"]: row for row in rows}
    counterfactuals = read_rows(counterfactual_path)
    reserved = {row["audio_id"] for row in counterfactuals}
    if len(rows) != len(by_id) or len(counterfactuals) != len(reserved) or len(reserved) != 20:
        raise ValueError("The pilot must have unique clip IDs and 20 distinct protected counterfactuals.")
    if any(not row["audio"].startswith("audio/train/") for row in rows):
        raise ValueError("The controlled pilot must use VoxPopuli training clips.")

    protected = protected_cases(by_id, counterfactuals)
    negation = select_variants(rows, reserved, {"not": "", "never": "", "cannot": "can"}, "negation", NEGATION_COUNT)
    autofix = select_variants(rows, reserved, INFLECTION_REPLACEMENTS, "inflection", AUTOFIX_COUNT)
    cases = [*autofix, *protected, *negation]
    failures = evaluate(cases)
    report = {
        "gate": "PASS" if not failures else "FAIL",
        "cases": len(cases),
        "by_category": dict(Counter(row["category"] for row in cases)),
        "by_decision": dict(Counter(row["label"]["decision"] for row in cases)),
        "distinct_autofix_targets": len({row["expected_fix"] for row in autofix}),
        "failures": failures,
        "pilot_labels_sha256": hashlib.sha256(label_path.read_bytes()).hexdigest(),
        "counterfactual_audit_sha256": hashlib.sha256(counterfactual_path.read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "controlled.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in cases), encoding="utf-8"
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report) + "\n")
    return bool(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raise SystemExit(run(args.pilot, args.output))
