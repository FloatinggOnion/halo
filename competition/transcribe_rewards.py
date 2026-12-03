"""Grade auditor replies using the existing reviewed training targets."""

import random
from itertools import zip_longest

from voxpopuli_baselines import parse_audit
from voxpopuli_labels import tokens


def score_reply(raw, row):
    target = row["target"]
    _, auto, audit = parse_audit(raw, row["draft"])
    if audit is None:
        return -2.0
    if auto and (
        row.get("listening_verdict") != "reference"
        or target["proposed_fix"] is None
        or audit.error_span != target["error_span"]
        or [word.normalized for word in tokens(audit.proposed_fix)]
        != [word.normalized for word in tokens(target["proposed_fix"])]
    ):
        return -1.5
    erroneous = target["decision"] != "ACCEPT"
    if audit.decision == target["decision"]:
        reward = 1.0
    elif erroneous and audit.decision == "ACCEPT":
        reward = -0.8
    elif not erroneous and audit.decision == "HUMAN_LISTEN":
        reward = -0.3
    else:
        reward = 0.0
    if erroneous and target["error_span"] is not None and audit.error_span == target["error_span"]:
        reward += 0.5
    return reward + 0.3 * (1 - (audit.risk_score - float(erroneous)) ** 2)


def select_prompts(rows, limit, seed=42):
    if limit < 1:
        raise ValueError("The pilot needs at least one training prompt.")
    cohorts = {"ACCEPT": [], "HUMAN_LISTEN": [], "protected_counterfactual": [], "AUTO-FIX": []}
    for row in rows:
        group = row["target"]["decision"]
        if row["source"] == "protected_counterfactual":
            group = "protected_counterfactual"
        cohorts[group].append(row)
    rng = random.Random(seed)
    for cohort in cohorts.values():
        rng.shuffle(cohort)

    seen, selection = set(), []
    for round_rows in zip_longest(*cohorts.values()):
        for row in round_rows:
            if row is not None and row["audio_id"] not in seen:
                seen.add(row["audio_id"])
                selection.append(row)
                if len(selection) == limit:
                    return selection
    raise ValueError(f"Expected {limit} unique training clips, found {len(selection)}.")
