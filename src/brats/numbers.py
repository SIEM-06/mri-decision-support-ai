"""Numbers as Turkish text. Every sentence, table and PDF uses these two functions.

The browser writes numbers with ``toLocaleString("tr-TR")``. It rounds the decimal number a person
sees and moves a half away from zero (0,25 -> 0,3), while Python's own formatting rounds the binary value and
gives 0,2. With one shared rule the screen and the PDF cannot disagree about the same measurement.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def tr_number(value: float, digits: int = 1) -> str:
    """1234.25 -> "1.234,3": decimal comma, dot between thousands, halves rounded away from zero."""
    # repr() gives the shortest decimal that means this float: 0.35, not 0.34999999999999997...
    exact = Decimal(repr(float(value)))
    rounded = exact.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{rounded:,f}".translate(str.maketrans(",.", ".,"))


def tr_volume(value: float) -> str:
    """Volume in cm³ without the unit. A tiny but real volume must not read as zero."""
    return "<0,1" if 0 < value < 0.05 else tr_number(value)
