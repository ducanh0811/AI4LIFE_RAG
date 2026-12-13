import math

import pytest

from packages.modules.agentic_rag.calculator import (
    CalculationError,
    needs_calculation,
    safe_calculate,
)


def test_calculator_handles_industrial_network_formulas():
    # A037: UART 9600 bps with 1 start + 8 data + 1 parity + 1 stop = 11 bits/char
    assert math.isclose(float(safe_calculate("9600 / 11")), 872.727273, rel_tol=1e-6)
    # B048: Shannon capacity 3000 * log2(1 + 10^(30/10))
    assert math.isclose(
        float(safe_calculate("3000 * log2(1 + 10**(30/10))")), 29901.678791, rel_tol=1e-6
    )
    # C039: DeviceNet 11-bit binary identifier to uppercase hex (0b011110 = 30, 0b00101 = 5)
    assert safe_calculate("format(int('01111000101', 2), 'X')") == "3C5"
    assert safe_calculate("hex((30 << 5) | 5)") == "0x3c5"
    # C041: sum of protocol header bytes
    assert safe_calculate("5 + 6 + 6") == "17"
    # Multi-expression tuple (e.g. A037 chars/s & useful bps, or B048 Nyquist & Shannon)
    assert safe_calculate("9600 / 11, 9600 * 8 / 11") == "[872.727273, 6981.818182]"
    assert safe_calculate("2 * 3000 * log2(2), 3000 * log2(1 + 10**(30/10))") == "[6000, 29901.678777]"


def test_calculator_normalizes_unicode_operators_and_backticks():
    assert safe_calculate("`12 × 1000 ÷ 8 − 50`") == "1450"


def test_calculator_handles_spaced_binary_and_multi_step_variables():
    assert safe_calculate("to_hex(int('0 1 1 1 1 000101', 2))") == "3C5"
    assert safe_calculate("hex(from_bin('1 0 1 0 1100'))") == "0xac"
    assert (
        safe_calculate("LLC = 1+1+1+5; MAC = 1+1+1+2; HDLC = 1+1+1+2+1; Total = LLC + MAC + HDLC")
        == "LLC=8; MAC=5; HDLC=6; Total=19"
    )
    assert (
        safe_calculate("Nyquist=2*3000*log2(2), Shannon=3000*log2(1+1000)")
        == "Nyquist=6000; Shannon=29901.678777"
    )
    # Strips model's guessed `= 99` on labeled statements and computes real values.
    assert (
        safe_calculate("LLC: 1+1+1+5 = 99; MAC: 1+1+1+2 = 5; Total: LLC + MAC")
        == "LLC=8; MAC=5; Total=13"
    )


def test_needs_calculation_gate_precision():
    # True positives
    assert needs_calculation("Mã căn cước 11 bit là bao nhiêu (hex)?") is True
    assert needs_calculation("Các lớp thêm tổng cộng bao nhiêu byte?") is True
    assert needs_calculation("Giới hạn Shannon là bao nhiêu?") is True
    assert needs_calculation("Ở 9600 bit/s mỗi giây truyền được bao nhiêu ký tự?") is True
    assert needs_calculation("Tính tổng thời gian chu kỳ bus.") is True
    assert needs_calculation("Tỷ số giữa thời gian lan truyền tín hiệu (TS) và chu kỳ bit (TB) bằng bao nhiêu?") is True
    assert needs_calculation("Tính tỉ số giữa TS và TB.") is True

    # True negatives (must NOT trigger on fact / table / definition lookups)
    assert needs_calculation("Mạng truyền thông công nghiệp khác mạng máy tính thế nào?") is False
    assert needs_calculation("Tỉ số giữa thời gian lan truyền và chu kỳ bit có ý nghĩa gì?") is False
    assert needs_calculation("RS-422 truyền được xa tối đa bao nhiêu mét?") is False
    assert needs_calculation("MBP là viết tắt của gì và truyền với tốc độ bao nhiêu?") is False
    assert needs_calculation("Cáp STP có điện trở đặc tính thường là bao nhiêu?") is False
    assert needs_calculation("Ở 1,5 Mbit/s mỗi đoạn mạng PROFIBUS-DP dài tối đa bao nhiêu?") is False
    assert needs_calculation("Trong FMS, Date và Floating Point chiếm bao nhiêu byte?") is False


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "   ",
        "__import__('os').system('echo hi')",
        "open('/etc/passwd')",
        "10 ** 10000",
        "1 << 500",
        "(lambda x: x)(1)",
        "1 / 0",
        "True + 1",
        "format(1, '999999d')",
        "a + b",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(bad_expr):
    with pytest.raises(CalculationError):
        safe_calculate(bad_expr)
