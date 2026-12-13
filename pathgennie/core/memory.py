"""Selection memory for the target-mode driver.

A :class:`SelectionMemory` counts committed anchors per grid cell of a low-dimensional feature space. Given to
:class:`~pathgennie.core.driver.PathGennieDriver` as ``memory=``, it changes the softmax selection of each cycle to
``metric(trial) - weight * ln(1 + n)``, with ``n`` the committed anchors already in the cell of the trial's end. The
dynamics stay unbiased; only the choice among the trials changes. On Muller-Brown (phaseX/TS3_mb_sota, 28 Nov 2026)
this made one-way target mode cross at +1.2 kT instead of +6.7 to +10.8 kT; the molecular test is phaseX/TS6_memory_pm6.

``weight`` is in the units of the progress metric (for target mode: the CV distance), so it is set per system.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple, Union

import numpy as np

__all__ = ["SelectionMemory"]


class SelectionMemory:
    def __init__(self, features: Callable[[np.ndarray], np.ndarray], cell: Union[float, Sequence[float]],
                 weight: float):
        self.features = features
        self.cell = np.atleast_1d(np.asarray(cell, dtype=float))
        if np.any(self.cell <= 0):
            raise ValueError("cell sizes must be > 0")
        if weight < 0:
            raise ValueError("weight must be >= 0")
        self.weight = float(weight)
        self.counts: Dict[Tuple[int, ...], int] = {}
        self.total = 0

    def key(self, coords) -> Tuple[int, ...]:
        f = np.atleast_1d(np.asarray(self.features(np.asarray(coords, dtype=float)), dtype=float)).ravel()
        return tuple(int(k) for k in np.floor(f / self.cell))

    def count(self, coords) -> int:
        return self.counts.get(self.key(coords), 0)

    def penalty(self, coords) -> float:
        return self.weight * float(np.log1p(self.count(coords)))

    def add(self, coords) -> None:
        k = self.key(coords)
        self.counts[k] = self.counts.get(k, 0) + 1
        self.total += 1
