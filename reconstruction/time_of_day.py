"""Historical reconstruction, 2026-12-03: explicit hour-based day/night rule.

This corrects a logical predicate from the archived notebook without modifying
that notebook. It makes no empirical claim about NYC ride counts. Callers must
supply hours in the intended local timezone: no timezone conversion occurs here.
"""
from operator import index
from typing import Iterable


def classify_hour(hour: int) -> str:
    """Return day for 06:00 <= hour < 18:00; night for all other valid hours.

    Accept integer hours from 0 to 23. Reject booleans, fractional hours, strings,
    missing values and out-of-range hours rather than silently coercing them.
    """
    if isinstance(hour, bool):
        raise ValueError("hour must be an integer from 0 to 23")
    try:
        value = index(hour)
    except TypeError as exc:
        raise ValueError("hour must be an integer from 0 to 23") from exc
    if not 0 <= value <= 23:
        raise ValueError("hour must be an integer from 0 to 23")
    return "day" if 6 <= value < 18 else "night"


def count_periods(hours: Iterable[int]) -> dict[str, int]:
    """Count the two disjoint periods; each valid input contributes once."""
    counts = {"day": 0, "night": 0}
    for hour in hours:
        counts[classify_hour(hour)] += 1
    return counts
