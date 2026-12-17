from __future__ import annotations

import numpy as np


class SlidingWindowReservoir:
    """Uniform without-replacement sample of size ``k`` over the last ``window`` rows.

    Each row draws an i.i.d. priority; the sample is the k highest-priority rows still inside the
    window. A row is discarded for good once k later rows outrank it, because every later window
    that contains it also contains those k rows, so only O(k log(window / k)) candidates are kept.
    """

    def __init__(self, window: int, k: int, dim: int, seed: int = 0) -> None:
        if not 0 < k <= window:
            raise ValueError("require 0 < k <= window")
        self.window, self.k, self.dim = window, k, dim
        self._rng = np.random.default_rng(seed)
        self._buf = np.empty((window, dim))
        self._seen = 0
        self._seq = np.empty(0, dtype=np.int64)
        self._pri = np.empty(0)
        self._dominated_by = np.empty(0, dtype=np.int64)

    @property
    def seen(self) -> int:
        return self._seen

    def __len__(self) -> int:
        return min(self._seen, self.window)

    def push_many(self, rows: np.ndarray) -> None:
        rows = np.asarray(rows, dtype=float).reshape(-1, self.dim)
        priorities = self._rng.random(rows.shape[0])
        seq, pri, dom = self._seq, self._pri, self._dominated_by
        for row, p in zip(rows, priorities, strict=True):
            s = self._seen
            self._buf[s % self.window] = row
            self._seen += 1
            dom = dom + (pri < p)
            keep = (dom < self.k) & (seq > s - self.window)
            seq = np.append(seq[keep], s)
            pri = np.append(pri[keep], p)
            dom = np.append(dom[keep], 0)
        self._seq, self._pri, self._dominated_by = seq, pri, dom

    def push(self, row: np.ndarray) -> None:
        self.push_many(np.asarray(row, dtype=float)[None, :])

    def sample(self) -> np.ndarray:
        if self._seq.size > self.k:
            top = np.argpartition(-self._pri, self.k - 1)[: self.k]
            seq = self._seq[top]
        else:
            seq = self._seq
        return self._buf[seq % self.window].copy()
