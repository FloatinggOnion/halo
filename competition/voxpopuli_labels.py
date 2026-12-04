"""Align audit drafts to raw references and label supported edits."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

TOKEN = re.compile(r"[+−-]?[$€£]?\d+(?:[.,]\d+)*(?:[ \t]*[%‰]|st|nd|rd|th)?|[^\W_]+(?:['’][^\W_]+)*", re.IGNORECASE)
NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million "
    "billion first second third fourth fifth sixth seventh eighth ninth tenth".split()
)
NEGATION = frozenset(("no", "not", "never", "neither", "nor", "none", "nothing", "without", "cannot"))
PLACE_NAMES = frozenset(
    "austria belgium brussels bulgaria croatia cyprus denmark estonia europe finland france germany greece "
    "hungary ireland italy latvia lithuania london luxembourg malta netherlands poland portugal romania "
    "russia scotland slovakia slovenia spain strasbourg sweden turkey ukraine wales".split()
)


@dataclass(frozen=True)
class Token:
    raw: str
    normalized: str
    start: int
    end: int


class Edit(BaseModel):
    kind: Literal["substitution", "missing_word", "extra_word"]
    draft_span: tuple[int, int]
    reference_span: tuple[int, int]
    draft_text: str
    reference_text: str


class Label(BaseModel):
    decision: Literal["ACCEPT", "AUTO-FIX", "HUMAN_LISTEN"]
    edits: list[Edit]
    proposed_fix: str | None
    wer: float = Field(ge=0)


def tokens(text):
    return [
        Token(
            match[0],
            "".join(unicodedata.normalize("NFKC", match[0]).casefold().replace("’", "'").replace("−", "-").split()),
            *match.span(),
        )
        for match in TOKEN.finditer(text)
    ]


def align(draft, reference):
    """Return minimum-cost lexical edits with stable tie breaks."""
    left = [token.normalized for token in draft]
    right = [token.normalized for token in reference]
    distance = [list(range(len(right) + 1))]
    for i, a in enumerate(left, 1):
        costs = [i]
        previous = distance[-1]
        for j, b in enumerate(right, 1):
            costs.append(min(previous[j] + 1, costs[-1] + 1, previous[j - 1] + (a != b)))
        distance.append(costs)

    edits = []
    i, j = len(left), len(right)
    while i or j:
        score = distance[i][j]
        if i and j and score == distance[i - 1][j - 1] + (left[i - 1] != right[j - 1]):
            if left[i - 1] != right[j - 1]:
                edits.append(("substitution", i - 1, i, j - 1, j))
            i, j = i - 1, j - 1
        elif j and score == distance[i][j - 1] + 1:
            edits.append(("missing_word", i, i, j - 1, j))
            j -= 1
        else:
            edits.append(("extra_word", i - 1, i, j, j))
            i -= 1
    return list(reversed(edits))


def span(word_tokens, first, stop, text):
    start = word_tokens[first].start if first < len(word_tokens) else len(text)
    return start, word_tokens[stop - 1].end if first < stop else start


def number_token(token):
    return token.normalized in NUMBER_WORDS or any(char.isnumeric() for char in token.normalized)


def protected(token):
    value = token.normalized
    return number_token(token) or value in NEGATION or value.endswith("n't") or not token.raw.islower()


def minor_suffix_edit(draft, reference):
    if protected(draft) or protected(reference) or not (draft.normalized.isalpha() and reference.normalized.isalpha()):
        return False
    shorter, longer = sorted((draft.normalized, reference.normalized), key=len)
    return len(shorter) >= 3 and any(longer == shorter + suffix for suffix in ("s", "es", "ed", "ing"))


def supports_context(candidate, reference, position):
    """Require the revised word and both available immediate neighbors."""
    start = max(0, position - 1)
    target = [token.normalized for token in reference[start : position + 2]]
    evidence = [token.normalized for token in candidate]
    if len(target) < 2:
        return False
    return sum(evidence[index : index + len(target)] == target for index in range(len(evidence))) == 1


def normalized_wer(draft, reference):
    draft_tokens = tokens(draft)
    reference_tokens = tokens(reference)
    if not reference_tokens:
        return None
    return len(align(draft_tokens, reference_tokens)) / len(reference_tokens)


def label_draft(draft_text, reference_text, evidence_text, *, standard_wer=None):
    draft = tokens(draft_text)
    reference = tokens(reference_text)
    if not reference:
        raise ValueError("The reference contains no lexical tokens.")
    if standard_wer == 0:
        return Label(decision="ACCEPT", edits=[], proposed_fix=None, wer=0)
    aligned = align(draft, reference)
    wer = len(aligned) / len(reference) if standard_wer is None else standard_wer
    edits = []
    for kind, first, stop, ref_first, ref_stop in aligned:
        draft_span = span(draft, first, stop, draft_text)
        reference_span = span(reference, ref_first, ref_stop, reference_text)
        edits.append(
            Edit(
                kind=kind,
                draft_span=draft_span,
                reference_span=reference_span,
                draft_text=draft_text[slice(*draft_span)],
                reference_text=reference_text[slice(*reference_span)],
            )
        )
    decision = "HUMAN_LISTEN"
    proposed_fix = None
    if not edits and wer == 0:
        decision = "ACCEPT"
    elif len(edits) == 1 and edits[0].kind == "substitution" and wer <= 0.25:
        _, first, _, ref_first, _ = aligned[0]
        if minor_suffix_edit(draft[first], reference[ref_first]) and supports_context(
            tokens(evidence_text), reference, ref_first
        ):
            decision = "AUTO-FIX"
            proposed_fix = edits[0].reference_text
    return Label(decision=decision, edits=edits, proposed_fix=proposed_fix, wer=wer)


def verify_label(label, draft, reference, *, standard_wer=None):
    if (
        (label.decision == "ACCEPT" and (label.edits or label.wer != 0))
        or (label.decision == "AUTO-FIX") != (label.proposed_fix is not None)
        or (label.decision == "AUTO-FIX" and len(label.edits) != 1)
    ):
        raise ValueError("Triage decision and edits disagree.")
    if standard_wer == 0:
        if label.decision != "ACCEPT" or label.wer != 0:
            raise ValueError("A normalization-equivalent draft must be accepted.")
        return
    rebuilt = []
    cursor = 0
    for edit in label.edits:
        start, stop = edit.draft_span
        ref_start, ref_stop = edit.reference_span
        if not (cursor <= start <= stop <= len(draft) and 0 <= ref_start <= ref_stop <= len(reference)):
            raise ValueError("An edit span is out of range or overlaps another edit.")
        if draft[start:stop] != edit.draft_text or reference[ref_start:ref_stop] != edit.reference_text:
            raise ValueError("An edit span does not point to the stored text.")
        rebuilt.extend(token.normalized for token in tokens(draft[cursor:start]))
        rebuilt.extend(token.normalized for token in tokens(edit.reference_text))
        cursor = stop
    rebuilt.extend(token.normalized for token in tokens(draft[cursor:]))
    if rebuilt != [token.normalized for token in tokens(reference)]:
        raise ValueError("The edits do not reconstruct the normalized reference.")


def counterfactual(row, kind):
    if row["label"]["decision"] != "ACCEPT":
        return None
    reference = tokens(row["reference"])
    evidence = tokens(row["evidence"])
    draft = row["draft"]
    draft_tokens = tokens(draft)
    if [token.normalized for token in draft_tokens] != [token.normalized for token in reference]:
        return None
    for i, token in enumerate(draft_tokens):
        original = reference[i]
        if kind == "number":
            if not number_token(original):
                continue
            replacement = "618.4" if "417.8" in original.normalized else "417.8"
            currency = re.search(r"[$€£]", original.raw)
            if currency:
                replacement = currency[0] + replacement
            if original.normalized.endswith(("%", "‰")):
                replacement += original.normalized[-1]
        elif kind == "entity":
            if original.normalized not in PLACE_NAMES or not original.raw.istitle():
                continue
            replacement = "Bramwell"
        else:
            raise ValueError(f"Unsupported counterfactual kind: {kind}")
        if not supports_context(evidence, reference, i):
            continue
        modified = draft[: token.start] + replacement + draft[token.end :]
        label = label_draft(modified, row["reference"], row["evidence"])
        verify_label(label, modified, row["reference"])
        if (
            label.decision != "HUMAN_LISTEN"
            or len(label.edits) != 1
            or label.edits[0].draft_span != (token.start, token.start + len(replacement))
        ):
            raise ValueError("The counterfactual did not produce the required single protected edit.")
        return {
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
    return None
