"""Grade auditor replies using the existing reviewed training targets."""

import random
from dataclasses import dataclass
from itertools import zip_longest

from voxpopuli_baselines import confirmed_auto_fix, parse_audit
from voxpopuli_labels import tokens


@dataclass(frozen=True)
class ReplyGrade:
    reward: float
    decision_correct: bool
    fully_correct: bool


def grade_reply(raw, row):
    target = row["target"]
    # Schema-v2 targets make their rollouts strict; reviewed legacy targets keep their original scoring.
    _, auto, audit = parse_audit(raw, row["draft"], require_draft_text="draft_text" in target)
    if audit is None:
        return ReplyGrade(-2.0, False, False)
    if auto and (
        not confirmed_auto_fix(row)
        or target["proposed_fix"] is None
        or audit.error_span != target["error_span"]
        or [word.normalized for word in tokens(audit.proposed_fix)]
        != [word.normalized for word in tokens(target["proposed_fix"])]
    ):
        return ReplyGrade(-1.5, False, False)
    erroneous = target["decision"] != "ACCEPT"
    if audit.decision != target["decision"]:
        if erroneous and audit.decision == "ACCEPT":
            reward = -0.8
        elif not erroneous and audit.decision == "HUMAN_LISTEN":
            reward = -0.3
        else:
            reward = 0.0
        return ReplyGrade(reward, False, False)

    exact_span = target["error_span"] is None or audit.error_span == target["error_span"]
    reward = 1.0 + (0.5 if target["error_span"] is not None and exact_span else 0.0)
    reward += 0.3 * (1 - (audit.risk_score - target["risk_score"]) ** 2)
    return ReplyGrade(reward, True, exact_span)


def has_group_learning_signal(grades, method):
    if method == "best-of-eight":
        return any(grade.decision_correct for grade in grades)
    if method == "grpo":
        complete = [grade.fully_correct for grade in grades]
        return any(complete) and not all(complete)
    raise ValueError(f"Unsupported training method: {method}.")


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
            if row is None:
                continue
            key = (row["audio_id"], row["draft"])
            if key not in seen:
                seen.add(key)
                selection.append(row)
                if len(selection) == limit:
                    return selection
    raise ValueError(f"Expected {limit} unique training examples, found {len(selection)}.")
