"""Numbers the way they are written in German: 1.234,50 €."""
from __future__ import annotations


def number(v: float, digits: int = 0, sign: bool = False) -> str:
    text = f"{v:{'+' if sign else ''},.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def euro(v: float, sign: bool = False) -> str:
    return number(v, 2, sign) + " €"


def percent(v: float, sign: bool = True, digits: int = 1) -> str:
    return number(v * 100, digits, sign) + " %"
