"""Robustly extract a scalar grade from free-form judge output.

Reasoning-native judges wrap their answer in prose; we ask for a final line like
``GRADE: 7`` but must degrade gracefully when the model deviates. Strategy, in
order of preference:

1. An explicit ``GRADE: <n>`` / ``Score: <n>`` tag (last occurrence wins).
2. An ``<n>/<max>`` fraction.
3. The last standalone number in the text.

Anything found is clamped to ``[0, scale_max]``. Returns ``None`` only when no
number appears at all, so callers can decide on a fallback.
"""

from __future__ import annotations

import re

_TAG_RE = re.compile(r"(?:grade|score|rating)\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_FRACTION_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_grade(text: str, scale_max: int = 10) -> float | None:
    """Parse a grade from ``text``, clamped to ``[0, scale_max]``, or ``None``."""
    if not text:
        return None

    tags = _TAG_RE.findall(text)
    if tags:
        return _clamp(float(tags[-1]), scale_max)

    frac = _FRACTION_RE.search(text)
    if frac:
        num, denom = float(frac.group(1)), float(frac.group(2))
        if denom > 0:
            return _clamp(num / denom * scale_max, scale_max)

    numbers = _NUMBER_RE.findall(text)
    if numbers:
        return _clamp(float(numbers[-1]), scale_max)

    return None


def _clamp(x: float, scale_max: int) -> float:
    return max(0.0, min(float(scale_max), x))
