"""Rates with Wilson intervals: a confidence interval for a share that works well near 0 and 1."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Rate:
    successes: int
    total: int
    low: float
    high: float

    @property
    def value(self) -> float:
        return self.successes / self.total if self.total else math.nan

    def to_dict(self) -> dict:
        return {"rate": self.value, **asdict(self)}


def wilson(successes: int, total: int, z: float = 1.959964) -> Rate:
    """95% Wilson score interval by default."""
    if total == 0:
        return Rate(0, 0, math.nan, math.nan)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return Rate(successes, total, max(0.0, centre - half), min(1.0, centre + half))
