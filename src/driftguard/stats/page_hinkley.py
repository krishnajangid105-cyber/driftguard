from __future__ import annotations

import math
from typing import Literal


class PageHinkley:
    """Page-Hinkley cumulative-sum change detector on the running z-score of the stream.

    ``delta`` (magnitude tolerance) and ``threshold`` are expressed in units of the running
    standard deviation, so one setting transfers across streams of different scale. The detector
    resets itself after every detection.
    """

    def __init__(
        self,
        delta: float = 0.05,
        threshold: float = 100.0,
        direction: Literal["increase", "decrease", "both"] = "increase",
        min_instances: int = 30,
    ) -> None:
        self.delta = delta
        self.threshold = threshold
        self.direction = direction
        self.min_instances = min_instances
        self.reset()

    def reset(self) -> None:
        self._n = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._up = self._up_min = 0.0
        self._down = self._down_min = 0.0

    def update(self, x: float) -> bool:
        self._n += 1
        d = x - self._mean
        self._mean += d / self._n
        self._m2 += d * (x - self._mean)
        if self._n < self.min_instances:
            return False
        std = math.sqrt(self._m2 / self._n)
        if std < 1e-12:
            return False
        z = (x - self._mean) / std
        self._up += z - self.delta
        self._up_min = min(self._up_min, self._up)
        self._down += -z - self.delta
        self._down_min = min(self._down_min, self._down)
        hit = (
            self.direction in ("increase", "both") and self._up - self._up_min > self.threshold
        ) or (
            self.direction in ("decrease", "both") and self._down - self._down_min > self.threshold
        )
        if hit:
            self.reset()
        return hit
