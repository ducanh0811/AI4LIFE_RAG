"""MCQ option parsing, normalization, and choice extraction helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from decimal import Decimal, ROUND_HALF_UP, localcontext

from .calculator import CalculationResult

_OPTION_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*|__)?(?:\(?([A-E])\)?[\.\)\:]|\(([A-E])\))(?:\*\*|__)?\s+(.+?)\s*$"
)
_EXPLICIT_CHOICE_RE = re.compile(
    r"(?:(?:đáp\s*án|phương\s*án|lựa\s*chọn)(?:\s+(?:đúng|chính\s+xác))?(?:\s+là)?|"
    r"chọn(?:\s+(?:phương\s*án|đáp\s*án|câu))?(?:\s+(?:đúng|chính\s+xác))?(?:\s+là)?|"
    r"(?:answer|option)(?:\s+is)?)"
    r"\s*[:：\-]?\s*(?:\*\*|__)?\(?(?:(?-i:([A-E]))(?=$|[\.\)\:\s,;!?])|([a-e])(?=$|[\.\)\:,;!?]))\)?(?:\*\*|__)?",
    re.IGNORECASE,
)
_LEADING_CHOICE_RE = re.compile(r"^\s*(?:\*\*|__)?\(?([A-E])\)?(?:\*\*|__)?(?:[\.\)\:]|\s|$)")

_NUMBER = r"[+-]?(?:[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]{1,24})?|[0-9]{1,60}(?:[.,][0-9]{1,24})?)"
_AMBIGUOUS_DOT_THOUSANDS_RE = re.compile(r"^[+-]?[0-9]{1,3}\.[0-9]{3}$")
_UNAMBIGUOUS_VN_THOUSANDS_RE = re.compile(r"^[+-]?[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]{1,24})?$")
_RATIO_QUESTION_RE = re.compile(
    r"\bt[ỷỉ]\s+số\s+giữa\s+thời gian lan truyền\b[^.!?]*\(TS\)\s+và\s+chu kỳ\b[^.!?]*\(TB\)\s+bằng bao nhiêu\b",
    re.IGNORECASE,
)
_RATIO_OPTION_RE = re.compile(
    rf"({_NUMBER})\s*\(nghĩa là TS\s*=\s*({_NUMBER})\s*[μµ]s\s+và\s+TB\s*=\s*({_NUMBER})\s*[μµ]s\)",
    re.IGNORECASE,
)
_EXACT_REQUIRED_RE = re.compile(r"\b(?:không\s+làm tròn|giá trị chính xác|kết quả chính xác)\b", re.IGNORECASE)
_PRECISION_RE = re.compile(
    r"\blàm tròn\s+(?:đến|tới)\s+(\d{1,2}|một|hai|ba|bốn|năm|sáu)\s+chữ số\s+thập phân\b",
    re.IGNORECASE,
)
_APPROXIMATE_RE = re.compile(
    r"\b(?:(?:xấp xỉ|gần đúng)\s+(?:bằng\s+)?bao nhiêu|(?:chọn|giá trị)\s+gần nhất|kết quả\s+xấp xỉ)\b",
    re.IGNORECASE,
)


def _as_decimal(value: str) -> Decimal:
    cleaned = value.strip()
    if _UNAMBIGUOUS_VN_THOUSANDS_RE.fullmatch(cleaned) and (cleaned.count(".") >= 2 or "," in cleaned):
        return Decimal(cleaned.replace(".", "").replace(",", "."))
    return Decimal(cleaned.replace(",", "."))


def _matches_rounded(value: Decimal, option: Decimal, places: int | None = None) -> bool:
    scale = option.as_tuple().exponent if places is None else -places
    with localcontext() as context:
        context.prec = 310 + max(0, -scale)  # Allow the integer digits of any finite calculator float.
        return value.quantize(Decimal(1).scaleb(scale), rounding=ROUND_HALF_UP) == option


def match_numeric_option(question: str, options: Mapping[str, str], calculation: CalculationResult) -> str | None:
    """Choose a unique numeric option when the calculation and option formats are unambiguous."""
    values = calculation.values
    ratio_options = {key: _RATIO_OPTION_RE.fullmatch(text) for key, text in options.items()}
    propagation_ratio = bool(_RATIO_QUESTION_RE.search(question) and all(ratio_options.values()))
    if propagation_ratio:
        result_by_name = {label.casefold(): value for label, value in values if label is not None}
        ts, tb = (result_by_name.get(name) for name in ("ts", "tb"))
        if type(ts) not in (int, float) or type(tb) not in (int, float) or ts <= 0 or tb <= 0:
            return None
        primary = {key: _as_decimal(match[1]) for key, match in ratio_options.items() if match}
    elif (len(values) == 1 or calculation.explicit_final) and all(
        re.fullmatch(_NUMBER, text.strip()) for text in options.values()
    ):
        if any(_AMBIGUOUS_DOT_THOUSANDS_RE.fullmatch(text.strip()) for text in options.values()):
            return None
        primary = {key: _as_decimal(text) for key, text in options.items()}
        if len(values) > 1 and any(
            Decimal(str(val)) in primary.values()
            for _, val in values[:-1]
            if type(val) in (int, float) and math.isfinite(val)
        ):
            return None
    else:
        return None

    result = values[-1][1]
    if type(result) not in (int, float):
        return None
    if propagation_ratio and not math.isclose(result, ts / tb, rel_tol=1e-12):
        return None
    value = Decimal(str(result))
    exact_required = bool(_EXACT_REQUIRED_RE.search(question))
    matches = [key for key, number in primary.items() if number == value]
    if not matches and not exact_required:
        precision = _PRECISION_RE.search(question)
        if precision:
            digits = precision[1].lower()
            places = int(digits) if digits.isdecimal() else ("một", "hai", "ba", "bốn", "năm", "sáu").index(digits) + 1
            matches = [key for key, number in primary.items() if _matches_rounded(value, number, places)]
        elif propagation_ratio or _APPROXIMATE_RE.search(question):
            matches = [key for key, number in primary.items() if _matches_rounded(value, number)]
    if len(matches) != 1:
        return None

    selected = matches[0]
    if propagation_ratio:
        option = ratio_options[selected]
        assert option is not None
        microseconds = Decimal(1_000_000)
        for seconds, option_text in ((ts, option[2]), (tb, option[3])):
            time_us = Decimal(str(seconds)) * microseconds
            option_us = _as_decimal(option_text)
            if time_us != option_us and (exact_required or not _matches_rounded(time_us, option_us)):
                return None
    return selected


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
    saw_blank_after_option = False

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
                saw_blank_after_option = False
            else:
                # Require distinct letters in expected sequence (A, B, C, ...)
                expected_ord = ord("A") + len(parsed_order)
                if ord(letter) == expected_ord:
                    parsed_order.append((letter, [body]))
                    saw_blank_after_option = False
                else:
                    # Not a clean contiguous MCQ option list — abort detection safely
                    return text, None
        elif first_opt_idx is not None:
            stripped = line.strip()
            if not stripped:
                saw_blank_after_option = True
            elif saw_blank_after_option:
                # Non-option text after a blank line (e.g. "Chọn một đáp án.") ends the option block.
                break
            else:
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


def normalize_choice_letter(choice: str) -> str:
    """Normalize a single option letter such as 'a.', '(B)', or ' C) ' to uppercase 'A'..'E'."""
    cand = choice.strip().upper().rstrip(".)]:")
    if cand.startswith("(") and len(cand) >= 2:
        cand = cand[1:].strip().rstrip(".)]:")
    return cand


def _normalize_option_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).rstrip(".;:,!?").casefold()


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
        cand = normalize_choice_letter(selected_option)
        if cand in valid:
            return cand
    if answer:
        m = _EXPLICIT_CHOICE_RE.search(answer)
        if m:
            matched_letter = (m.group(1) or m.group(2) or "").upper()
            if matched_letter in valid:
                return matched_letter
        m2 = _LEADING_CHOICE_RE.match(answer)
        if m2 and m2.group(1).upper() in valid:
            return m2.group(1).upper()
        # Exact normalized text match before fuzzy overlap (handles short/numeric options like "1,5 Mbit/s", "4 dây").
        ans_norm = _normalize_option_text(answer)
        if ans_norm:
            exact_matches = [k for k, v in valid.items() if _normalize_option_text(v) == ans_norm]
            if len(exact_matches) == 1:
                return exact_matches[0]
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
