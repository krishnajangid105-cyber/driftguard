from __future__ import annotations

import math


class ADWIN:
    """Adaptive windowing change detector (Bifet & Gavalda, 2007).

    The window is stored as an exponential histogram of buckets holding (sum, M2). Every ``clock``
    insertions each cut point is tested with the variance-aware Hoeffding-style bound; when the two
    sub-window means differ by more than the bound the oldest bucket is dropped and drift is
    reported.
    """

    def __init__(
        self, delta: float = 0.002, clock: int = 32, max_buckets: int = 5, min_sub_window: int = 5
    ) -> None:
        self.delta = delta
        self.clock = clock
        self.max_buckets = max_buckets
        self.min_sub_window = min_sub_window
        self._rows: list[list[tuple[float, float]]] = [[]]
        self._n = 0
        self._sum = 0.0
        self._m2 = 0.0
        self._ticks = 0

    @property
    def width(self) -> int:
        return self._n

    @property
    def mean(self) -> float:
        return self._sum / self._n if self._n else 0.0

    def update(self, x: float) -> bool:
        self._insert(x)
        self._ticks += 1
        if self._ticks % self.clock:
            return False
        drifted = False
        while self._n >= 2 * self.min_sub_window and self._cut_found():
            self._drop_oldest()
            drifted = True
        return drifted

    def _insert(self, x: float) -> None:
        if self._n:
            delta = x - self._sum / self._n
            self._m2 += delta * delta * self._n / (self._n + 1)
        self._n += 1
        self._sum += x
        rows = self._rows
        rows[0].append((x, 0.0))
        i = 0
        while i < len(rows) and len(rows[i]) > self.max_buckets:
            (t0, v0), (t1, v1) = rows[i][0], rows[i][1]
            del rows[i][:2]
            size = 1 << i
            merged = (t0 + t1, v0 + v1 + (t0 - t1) ** 2 / (2.0 * size))
            if i + 1 == len(rows):
                rows.append([])
            rows[i + 1].append(merged)
            i += 1

    def _cut_found(self) -> bool:
        n, total = self._n, self._sum
        variance = self._m2 / n
        dd = math.log(2.0 * math.log(n) / self.delta)
        n0, s0 = 0, 0.0
        for i in range(len(self._rows) - 1, -1, -1):
            size = 1 << i
            for t, _ in self._rows[i]:
                n0 += size
                s0 += t
                n1 = n - n0
                if n1 < self.min_sub_window:
                    return False
                if n0 < self.min_sub_window:
                    continue
                inv = 1.0 / n0 + 1.0 / n1
                eps = math.sqrt(2.0 * inv * variance * dd) + (2.0 / 3.0) * dd * inv
                if abs(s0 / n0 - (total - s0) / n1) > eps:
                    return True
        return False

    def _drop_oldest(self) -> None:
        i = len(self._rows) - 1
        while not self._rows[i]:
            i -= 1
        t, v = self._rows[i].pop(0)
        size = 1 << i
        remaining = self._n - size
        if remaining <= 0:
            self._rows, self._n, self._sum, self._m2 = [[]], 0, 0.0, 0.0
            return
        gap = t / size - (self._sum - t) / remaining
        self._m2 = max(0.0, self._m2 - v - gap * gap * size * remaining / self._n)
        self._n = remaining
        self._sum -= t
        while len(self._rows) > 1 and not self._rows[-1]:
            self._rows.pop()
