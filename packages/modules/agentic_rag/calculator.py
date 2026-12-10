"""Safe AST-based calculator tool and selective calculation gate for Agentic RAG."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Mapping
from typing import Any

MAX_EXPRESSION_LENGTH = 400
MAX_AST_NODES = 120
MAX_STATEMENTS = 10
MAX_STRING_LITERAL_LENGTH = 64
MAX_BIT_SHIFT = 128
MAX_POWER_EXPONENT = 1000
MAX_FORMAT_WIDTH = 64

_SAFE_FORMAT_SPEC = re.compile(r"^[0#+\- ]?\d{0,2}(\.\d{1,2})?[bBoOxXdDfFeEgG%]?$")
_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
_ASSIGN_STMT = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]{0,31})\s*=(?!=)\s*(.+)$")
_LABEL_STMT = re.compile(r"^\s*([^:=;]{1,32})\s*:\s*(.+)$")

# Minimal, 100%-certain formula/conversion patterns (zero table/spec false positives).
# All other arithmetic questions are caught dynamically by `reason_has_mental_math()`
# on the model's own reasoning output + few-shot prompting.
_CALCULATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Explicit Shannon / Nyquist channel-capacity formula
    re.compile(
        r"\b(giới hạn\s+shannon|định lý\s+shannon|thuyết\s+shannon|định lý\s+nyquist|thuyết\s+nyquist)\b",
        re.IGNORECASE,
    ),
    # Explicit CRC polynomial / remainder bit calculation (must include bit string or remainder)
    re.compile(
        r"\b(phần dư\s+crc|crc\b.{0,45}\b[01]{3,}|đa thức\s+phát.{0,45}\b[01]{3,})\b",
        re.IGNORECASE,
    ),
    # Explicit base conversion or two's complement
    re.compile(
        r"\b(hex|thập lục phân|hệ\s*(16|2|nhị phân)|bù hai|chuyển\s+đổi.{0,20}\b(hex|nhị phân|thập phân))\b",
        re.IGNORECASE,
    ),
)

_NUMBER_OR_HEX_RE = re.compile(r"\b(?:0x[0-9a-fA-F]+|[01]{4,}|\d+(?:[.,]\d+)?)\b")

# Post-answer mental-math detector: catches inline arithmetic in the model's `reason`
# (while ignoring ranges like "15-20", voltages "+3V", and unit ratios like "1dB/100m").
_MENTAL_MATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Explicit multiplication, division sign, or power between numbers (e.g. "64 * 8", "1024 ÷ 16", "10**3")
    re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:[*×÷]|\*\*)\s*\d+(?:[.,]\d+)?\b"),
    # Slash division between numbers that is NOT a unit rate like "1dB/100m", "6V/ms", "100/1000Mbps"
    re.compile(
        r"(?<![A-Za-zÀ-ỹ])\b\d+(?:[.,]\d+)?\s*/\s*\d+(?:[.,]\d+)?(?!(?:\s*(?:m\b|km\b|cm\b|mm\b|s\b|ms\b|µs\b|us\b|ns\b|Mbps|Mbit|kbit|Gbps|Hz|kHz|MHz|V\b|mA\b|dB\b)))",
        re.IGNORECASE,
    ),
    # Any arithmetic equation with `=` or `≈` (e.g. "32 - 16 = 16", "6 + 8 = 14", "256 - 26 = 230")
    re.compile(r"\b\d+(?:[.,]\d+)?\s*[+\-*/×÷]\s*\d+(?:[.,]\d+)?\s*[=≈]\s*[+-]?\d+(?:[.,]\d+)?\b"),
    # Math function calls written in prose reasoning (e.g. "log2(16)", "sqrt(2)")
    re.compile(r"\b(?:log2|log10|sqrt|pow)\s*\(", re.IGNORECASE),
)

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}

_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


class CalculationError(ValueError):
    """Raised when a calculator expression is unsafe, malformed, or out of bounds."""


def needs_calculation(
    question: str,
    options: Mapping[str, str] | None = None,
) -> bool:
    """Return True only for 100%-certain formula/conversion questions (Shannon, Nyquist, CRC bits, hex/base conversion)."""
    text = (question or "").strip()
    if not text:
        return False
    return any(pattern.search(text) is not None for pattern in _CALCULATION_PATTERNS)


def reason_has_mental_math(reason: str | None, answer: str | None = None) -> bool:
    """Detect inline mental-math expressions in the model's `reason` (post-answer verification)."""
    text = (reason or "").strip()
    if not text:
        return False
    return any(pattern.search(text) is not None for pattern in _MENTAL_MATH_PATTERNS)


def _safe_int(*args: Any) -> int:
    if not 1 <= len(args) <= 2:
        raise CalculationError("int() expects 1 or 2 arguments")
    if len(args) == 2:
        base = args[1]
        if type(base) is not int or not (base == 0 or 2 <= base <= 36):
            raise CalculationError("int() base must be 0 or between 2 and 36")
        if not isinstance(args[0], str):
            raise CalculationError("int() with base requires a string first argument")
        raw = args[0].strip()
        if base in (2, 8, 16):
            raw = raw.replace(" ", "").replace("_", "")
        return int(raw, base)
    value = args[0]
    if isinstance(value, bool):
        raise CalculationError("boolean arguments are not allowed")
    return int(value)


def _safe_float(value: Any) -> float:
    if isinstance(value, bool):
        raise CalculationError("boolean arguments are not allowed")
    return float(value)


def _safe_round(*args: Any) -> int | float:
    if not 1 <= len(args) <= 2:
        raise CalculationError("round() expects 1 or 2 arguments")
    if len(args) == 2 and (type(args[1]) is not int or abs(args[1]) > 12):
        raise CalculationError("round() ndigits must be an integer between -12 and 12")
    return round(*args)


def _safe_pow(*args: Any) -> int | float:
    if len(args) != 2:
        raise CalculationError("pow() expects 2 arguments")
    return _checked_pow(args[0], args[1])


def _safe_format(value: Any, spec: Any = "") -> str:
    if not isinstance(spec, str) or len(spec) > 16 or not _SAFE_FORMAT_SPEC.fullmatch(spec):
        raise CalculationError("unsupported format specification")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculationError("format() requires a numeric value")
    rendered = format(value, spec)
    if len(rendered) > MAX_FORMAT_WIDTH:
        raise CalculationError("formatted output exceeds length limit")
    return rendered


def _safe_base_str(func: Any, value: Any) -> str:
    if type(value) is not int:
        raise CalculationError(f"{func.__name__}() requires an integer argument")
    if abs(value) > (1 << 128):
        raise CalculationError("integer exceeds bit-width limit")
    return func(value)


def _safe_from_bin(bits: Any) -> int:
    if not isinstance(bits, str):
        raise CalculationError("from_bin() requires a bit string")
    return _safe_int(bits, 2)


def _safe_to_hex(value: Any) -> str:
    if type(value) is not int:
        raise CalculationError("to_hex() requires an integer argument")
    if abs(value) > (1 << 128):
        raise CalculationError("integer exceeds bit-width limit")
    return format(value, "X")


def _safe_crc_mod2(data_bits: Any, poly_bits: Any) -> str:
    """Compute binary CRC modulo-2 division: returns remainder and transmitted bitstring."""
    if not isinstance(data_bits, str) or not isinstance(poly_bits, str):
        raise CalculationError("crc_mod2() requires two bit strings, e.g. crc_mod2('100100', '1011')")
    data = data_bits.strip().replace(" ", "").replace("_", "")
    poly = poly_bits.strip().replace(" ", "").replace("_", "")
    if not data or not poly or any(c not in "01" for c in data) or any(c not in "01" for c in poly):
        raise CalculationError("crc_mod2() arguments must contain only 0 and 1")
    if len(data) > 64 or not (2 <= len(poly) <= 33) or poly[0] != "1":
        raise CalculationError("crc_mod2() poly must start with '1' (len 2..33) and data len <= 64")
    k = len(poly) - 1
    work = [int(c) for c in data] + [0] * k
    div = [int(c) for c in poly]
    for i in range(len(data)):
        if work[i] == 1:
            for j in range(len(div)):
                work[i + j] ^= div[j]
    remainder = "".join(str(b) for b in work[-k:])
    transmitted = data + remainder
    return f"remainder={remainder}, transmitted={transmitted}"


def _safe_print(*args: Any) -> Any:
    if len(args) == 1:
        return args[0]
    return " ".join(_format_result(arg) for arg in args)


_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": _safe_round,
    "min": min,
    "max": max,
    "pow": _safe_pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "radians": math.radians,
    "degrees": math.degrees,
    "int": _safe_int,
    "float": _safe_float,
    "bin": lambda x: _safe_base_str(bin, x),
    "hex": lambda x: _safe_base_str(hex, x),
    "oct": lambda x: _safe_base_str(oct, x),
    "format": _safe_format,
    "from_bin": _safe_from_bin,
    "to_hex": _safe_to_hex,
    "crc_mod2": _safe_crc_mod2,
    "print": _safe_print,
}

_RESERVED_NAMES = set(_CONSTANTS) | set(_FUNCTIONS)


def _checked_pow(left: Any, right: Any) -> int | float:
    if isinstance(left, bool) or isinstance(right, bool):
        raise CalculationError("boolean operands are not allowed")
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        raise CalculationError("power operands must be numeric")
    if abs(right) > MAX_POWER_EXPONENT:
        raise CalculationError("exponent exceeds safety limit")
    if abs(right) > 10 and abs(left) > 1e12:
        raise CalculationError("power result would exceed safety limit")
    result = left**right
    if isinstance(result, complex):
        raise CalculationError("complex results are not supported")
    return result


def _normalize_expression(expression: str) -> str:
    cleaned = expression.strip()
    if cleaned.startswith("`") and cleaned.endswith("`") and len(cleaned) >= 2:
        cleaned = cleaned[1:-1].strip()
    return (
        cleaned.replace("\u00d7", "*")
        .replace("\u00f7", "/")
        .replace("\u2212", "-")
        .replace("\u2013", "-")
    )


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool):
            raise CalculationError("boolean constants are not allowed")
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            if len(value) > MAX_STRING_LITERAL_LENGTH:
                raise CalculationError("string literal too long")
            return value
        raise CalculationError(f"unsupported constant type: {type(value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise CalculationError(f"unknown identifier: {node.id}")
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalculationError(f"unsupported unary operator: {type(node.op).__name__}")
        operand = _eval_node(node.operand, env)
        if isinstance(operand, bool) or not isinstance(operand, (int, float)):
            raise CalculationError("unary operator requires a numeric operand")
        return op(operand)
    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise CalculationError(f"unsupported operator: {type(node.op).__name__}")
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(left, bool) or isinstance(right, bool):
            raise CalculationError("boolean operands are not allowed")
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise CalculationError("binary operator requires numeric operands")
        if isinstance(node.op, ast.Pow):
            return _checked_pow(left, right)
        if isinstance(node.op, (ast.LShift, ast.RShift)):
            if type(left) is not int or type(right) is not int:
                raise CalculationError("bit shifts require integer operands")
            if right < 0 or right > MAX_BIT_SHIFT:
                raise CalculationError("bit shift count out of bounds")
        if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            if type(left) is not int or type(right) is not int:
                raise CalculationError("bitwise operators require integer operands")
        return op(left, right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise CalculationError("only simple function calls without keyword arguments are allowed")
        func = _FUNCTIONS.get(node.func.id)
        if func is None:
            raise CalculationError(f"unsupported function: {node.func.id}")
        if len(node.args) > 8:
            raise CalculationError("too many function arguments")
        args = [_eval_node(arg, env) for arg in node.args]
        return func(*args)
    if isinstance(node, (ast.Tuple, ast.List)):
        if len(node.elts) > 8:
            raise CalculationError("too many elements in sequence expression")
        return [_eval_node(elt, env) for elt in node.elts]
    raise CalculationError(f"unsupported syntax: {type(node).__name__}")


def _format_result(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_format_result(item) for item in value) + "]"
    if isinstance(value, str):
        return value
    if type(value) is int:
        if abs(value) > 10**60:
            raise CalculationError("integer result exceeds magnitude limit")
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CalculationError("non-finite calculation result")
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    raise CalculationError(f"unsupported result type: {type(value).__name__}")


def _eval_single(expr: str, env: dict[str, Any]) -> Any:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"invalid syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise CalculationError("expression is too complex")

    try:
        return _eval_node(tree, env)
    except CalculationError:
        raise
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, ArithmeticError) as exc:
        raise CalculationError(str(exc)) from exc


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split text by a single-character separator outside parentheses and quotes."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    for ch in text:
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _parse_statement(raw_stmt: str) -> tuple[str | None, str]:
    """Parse either `VAR = expr`, `Label: expr [= guess]`, or bare `expr`."""
    stmt = raw_stmt.strip()
    if match := _ASSIGN_STMT.match(stmt):
        return match.group(1).strip(), match.group(2).strip()
    if match := _LABEL_STMT.match(stmt):
        label = match.group(1).strip()
        rhs = match.group(2).strip()
        # If the model appended its own mental-math guess (`LLC: 1+1+1+5 = 10`),
        # discard the right-hand guess and compute the true expression on the left.
        if "=" in rhs and "==" not in rhs:
            rhs = rhs.split("=", 1)[0].strip()
        return label, rhs
    return None, stmt


def safe_calculate(expression: str) -> str:
    """Safely evaluate a math, bit/base, or multi-step labeled expression."""
    if not isinstance(expression, str):
        raise CalculationError("expression must be a string")
    normalized = _normalize_expression(expression)
    if not normalized:
        raise CalculationError("expression cannot be empty")
    if len(normalized) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(f"expression exceeds {MAX_EXPRESSION_LENGTH} characters")
    if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in normalized):
        raise CalculationError("expression contains control characters")

    env: dict[str, Any] = dict(_CONSTANTS)

    # Multi-statement or labeled/assigned expression path (e.g. `LLC = 1+1+1+5; MAC = 5; Total = LLC + MAC`
    # or comma-separated assignments `Nyquist = 2*3000*log2(2), Shannon = 3000*log2(1+1000)`).
    is_multi = ";" in normalized or "\n" in normalized
    comma_parts: list[str] | None = None
    if not is_multi and "=" in normalized and "==" not in normalized:
        candidate = _split_top_level(normalized, ",")
        if len(candidate) > 1 and all(_ASSIGN_STMT.match(item) or _LABEL_STMT.match(item) for item in candidate):
            is_multi = True
            comma_parts = candidate
    if not is_multi and (_ASSIGN_STMT.match(normalized) or _LABEL_STMT.match(normalized)):
        is_multi = True

    if not is_multi:
        return _format_result(_eval_single(normalized, env))

    raw_parts = (
        comma_parts
        if comma_parts is not None
        else [part.strip() for part in re.split(r"[;\n]+", normalized) if part.strip()]
    )
    if not raw_parts:
        raise CalculationError("expression cannot be empty")
    if len(raw_parts) > MAX_STATEMENTS:
        raise CalculationError(f"too many statements (max {MAX_STATEMENTS})")

    outputs: list[str] = []
    for part in raw_parts:
        if outputs and part.startswith("print("):
            try:
                value = _eval_single(part, env)
                outputs.append(_format_result(value))
            except CalculationError:
                pass
            continue
        label, expr = _parse_statement(part)
        if not expr:
            raise CalculationError("empty statement expression")
        if label is not None and label in _RESERVED_NAMES:
            raise CalculationError(f"cannot reassign reserved identifier: {label}")
        value = _eval_single(expr, env)
        formatted = _format_result(value)
        if label is not None:
            if _SAFE_IDENT.fullmatch(label):
                env[label] = value
            outputs.append(f"{label}={formatted}")
        else:
            outputs.append(formatted)
    return "; ".join(outputs)
