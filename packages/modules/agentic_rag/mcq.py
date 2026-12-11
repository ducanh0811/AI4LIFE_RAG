"""MCQ option parsing, normalization, and choice extraction helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping

_OPTION_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*|__)?(?:\(?([A-E])\)?[\.\)\:]|\(([A-E])\))(?:\*\*|__)?\s+(.+?)\s*$"
)
_EXPLICIT_CHOICE_RE = re.compile(
    r"(?:đáp\s*án(?:\s*đúng)?|chọn|lựa\s*chọn|answer|option)\s*[:：\-]?\s*(?:\*\*|__)?\(?([A-E])\)?(?:\*\*|__)?(?:\b|[\.\)\:\s]|$)",
    re.IGNORECASE,
)
_LEADING_CHOICE_RE = re.compile(r"^\s*(?:\*\*|__)?\(?([A-E])\)?(?:\*\*|__)?(?:[\.\)\:]|\s|$)")


def normalize_options(options: Mapping[str, str] | None) -> dict[str, str] | None:
    """Normalize an explicit options mapping to uppercase A-E keys with non-empty text."""
    if not options:
        return None
    cleaned: dict[str, str] = {}
    for raw_key, raw_val in options.items():
        key = str(raw_key).strip().upper()
        val = str(raw_val).strip()
        if len(key) == 1 and key in "ABCDE" and val:
            cleaned[key] = val
    return cleaned if len(cleaned) >= 2 else None


def parse_mcq_message(message: str) -> tuple[str, dict[str, str] | None]:
    """Split an inline MCQ message into `(clean_question, options)` without leaking options to retrieval.

    Recognizes blocks of at least 2 sequential option lines (`A.`, `B.`, `C.`, `D.`, optional `E.`)
    formatted as `A. ...`, `A) ...`, `(A) ...`, or `A: ...`. If no valid MCQ block is present,
    returns `(message.strip(), None)`.
    """
    text = message.strip()
    if not text:
        return "", None

    lines = text.splitlines()
    first_opt_idx: int | None = None
    parsed_order: list[tuple[str, list[str]]] = []

    for idx, line in enumerate(lines):
        match = _OPTION_LINE_RE.match(line)
        if match:
            letter = (match.group(1) or match.group(2) or "").upper()
            body = match.group(3).strip()
            if first_opt_idx is None:
                if letter != "A":
                    continue
                first_opt_idx = idx
                parsed_order.append((letter, [body]))
            else:
                # Require distinct letters in expected sequence (A, B, C, ...)
                expected_ord = ord("A") + len(parsed_order)
                if ord(letter) == expected_ord:
                    parsed_order.append((letter, [body]))
                else:
                    # Not a clean contiguous MCQ option list — abort detection safely
                    return text, None
        elif first_opt_idx is not None:
            stripped = line.strip()
            if stripped:
                # Continuation line of the previous option
                parsed_order[-1][1].append(stripped)

    if first_opt_idx is None or len(parsed_order) < 2:
        return text, None

    question_part = "\n".join(lines[:first_opt_idx]).strip()
    if not question_part:
        return text, None

    options = {letter: " ".join(parts).strip() for letter, parts in parsed_order}
    return question_part, options


def resolve_mcq_input(
    message: str,
    explicit_options: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, str] | None]:
    """Resolve retrieval query and normalized MCQ options from either explicit field or inline text."""
    normalized = normalize_options(explicit_options)
    clean_question, inline_options = parse_mcq_message(message)
    if normalized is not None:
        return clean_question or message.strip(), normalized
    return clean_question, inline_options


_UNANSWERABLE_RE = re.compile(
    r"(không\s+(?:có\s+thông\s+tin|đề\s+cập|trình\s+bày|nêu|chứa)|không\s+tìm\s+thấy\s+thông\s+tin)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]+")


def is_unanswerable_option(text: str) -> bool:
    return bool(_UNANSWERABLE_RE.search(text))


def extract_selected_option(
    selected_option: str | None,
    answer: str | None,
    options: Mapping[str, str] | None,
) -> str | None:
    """Validate or extract a single MCQ option letter from model output."""
    if not options:
        return None
    valid = {k.upper(): v for k, v in options.items()}
    if selected_option:
        cand = selected_option.strip().upper().rstrip(".)]:")
        if cand.startswith("(") and len(cand) >= 2:
            cand = cand[1]
        if cand in valid:
            return cand
    if answer:
        m = _EXPLICIT_CHOICE_RE.search(answer)
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
        m2 = _LEADING_CHOICE_RE.match(answer)
        if m2 and m2.group(1).upper() in valid:
            return m2.group(1).upper()
        # Fallback 1: unanswerable answer -> match the "không đề cập / không có thông tin" option
        if is_unanswerable_option(answer):
            unans_matches = [k for k, v in valid.items() if is_unanswerable_option(v)]
            if len(unans_matches) == 1:
                return unans_matches[0]
        # Fallback 2: strong token overlap when model wrote the option text without its letter
        ans_tokens = {t.casefold() for t in _WORD_RE.findall(answer) if len(t) >= 2}
        if ans_tokens:
            scored: list[tuple[float, str]] = []
            for k, v in valid.items():
                opt_tokens = {t.casefold() for t in _WORD_RE.findall(v) if len(t) >= 2}
                if not opt_tokens:
                    continue
                overlap = len(ans_tokens & opt_tokens) / max(len(ans_tokens | opt_tokens), 1)
                scored.append((overlap, k))
            scored.sort(reverse=True)
            if scored and scored[0][0] >= 0.35 and (
                len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.08
            ):
                return scored[0][1]
    return None
