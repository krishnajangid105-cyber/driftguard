from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EventBatch:
    """Columnar block of prediction events for one model.

    ``score`` is the positive-class probability; ``label`` is NaN where ground truth has not
    arrived yet; ``embedding`` is optional.
    """

    features: np.ndarray
    score: np.ndarray
    label: np.ndarray
    ts: np.ndarray
    embedding: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.score.shape[0])
