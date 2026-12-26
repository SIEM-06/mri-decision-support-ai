"""The two simple forecasts a clever model would have to beat as well: a steady edge and the patient's own trend."""

from __future__ import annotations

import numpy as np

from src.forecast.score import dice, signed_distance

SPEEDS_MM_PER_DAY = np.round(np.arange(-0.10, 0.1001, 0.01), 2)
MAX_FACTOR = 4.0        # a trend is never followed beyond four times (or a quarter of) today's volume


def fit_edge_speed(pairs: list[dict], speeds=SPEEDS_MM_PER_DAY) -> float:
    """The speed (mm/day) with the best mean Dice over development patients. 0 is "no change" and wins ties.

    ``pairs``: patient, now, later, brain (masks), spacing, days.
    """
    ordered = [float(s) for s in sorted(speeds, key=abs)]
    per_patient: dict[str, list[list[float]]] = {}
    for p in pairs:
        distance, allowed = signed_distance(p["now"], p["spacing"]), p["brain"] | p["now"]
        row = [dice(p["now"] if s == 0 else (distance <= s * p["days"]) & allowed, p["later"]) for s in ordered]
        if None not in row:
            per_patient.setdefault(p["patient"], []).append(row)
    means = np.mean([np.mean(rows, axis=0) for rows in per_patient.values()], axis=0)
    scores = dict(zip(ordered, means.tolist()))
    return max(scores, key=scores.get)      # the first of equals, so the slowest


def own_trend(before_cm3: float, now_cm3: float, days_before: float, days_ahead: float) -> float:
    """Volume at the next scan if the patient's last rate of growth goes on (exponential, limited)."""
    if days_before <= 0 or days_ahead <= 0:
        raise ValueError("Scans must be in order of time.")
    if before_cm3 <= 0 or now_cm3 <= 0:
        return now_cm3          # no rate can be computed
    factor = (now_cm3 / before_cm3) ** (days_ahead / days_before)
    return now_cm3 * float(np.clip(factor, 1 / MAX_FACTOR, MAX_FACTOR))


def fit_range(forecast_cm3, true_cm3, share: float = 0.8) -> tuple[float, float]:
    """Factors (low, high): ``share`` of the given patients had a volume between forecast*low and forecast*high.

    0.1 cm3 is added to both volumes, so that a vanished tumour does not give an infinite factor.
    """
    ratio = (np.asarray(true_cm3, float) + 0.1) / (np.asarray(forecast_cm3, float) + 0.1)
    low, high = np.quantile(ratio, [(1 - share) / 2, (1 + share) / 2])
    return float(low), float(high)


def coverage(forecast_cm3, true_cm3, factors: tuple[float, float]) -> float:
    """Share of patients whose true volume lies inside the range."""
    ratio = (np.asarray(true_cm3, float) + 0.1) / (np.asarray(forecast_cm3, float) + 0.1)
    return float(np.mean((ratio >= factors[0]) & (ratio <= factors[1])))
