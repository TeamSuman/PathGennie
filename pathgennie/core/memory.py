"""Selection memory for the target-mode driver.

A :class:`SelectionMemory` counts committed anchors per grid cell of a low-dimensional feature space. Given to
:class:`~pathgennie.core.driver.PathGennieDriver` as ``memory=``, it changes the softmax selection of each cycle to
``metric(trial) - weight * ln(1 + n)``, with ``n`` the committed anchors already in the cell of the trial's end. The
dynamics stay unbiased; only the choice among the trials changes. On Muller-Brown (phaseX/TS3_mb_sota, 28 Nov 2026)
this made one-way target mode cross at +1.2 kT instead of +6.7 to +10.8 kT; the molecular test is phaseX/TS6_memory_pm6.

``weight`` is in the units of the progress metric (for target mode: the CV distance), so it is set per system.

What is counted: the start structure and the anchor after every cycle (with ``reject_worse_anchor`` a rejected cycle
counts its unchanged anchor again, i.e. cycles spent there). The counts live in the object: a second ``run()`` with
the same memory keeps accumulating. With a checkpoint they are written to ``<checkpoint>.memory.json`` at every
checkpoint and restored on resume.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple, Union

import numpy as np

from .box import call_with_box

__all__ = ["SelectionMemory"]


class SelectionMemory:
    def __init__(self, features: Callable[[np.ndarray], np.ndarray], cell: Union[float, Sequence[float]],
                 weight: float):
        self.features = features
        self.cell = np.atleast_1d(np.asarray(cell, dtype=float))
        if np.any(self.cell <= 0):
            raise ValueError("cell sizes must be > 0")
        if not weight >= 0:                                   # also refuses NaN
            raise ValueError("weight must be >= 0")
        self.weight = float(weight)
        self.counts: Dict[Tuple[int, ...], int] = {}
        self.total = 0

    def key(self, coords) -> Tuple[int, ...]:
        # features gets ``box=`` if it declares it and the coordinates carry one (pathgennie.core.box)
        if not isinstance(coords, np.ndarray):
            coords = np.asarray(coords, dtype=float)
        f = np.atleast_1d(np.asarray(call_with_box(self.features, coords), dtype=float)).ravel()
        if self.cell.size not in (1, f.size):
            raise ValueError(f"cell has {self.cell.size} entries but the features have {f.size}")
        if not np.all(np.isfinite(f)):
            raise ValueError("selection memory: non-finite feature value")
        return tuple(int(k) for k in np.floor(f / self.cell))

    def count(self, coords) -> int:
        return self.counts.get(self.key(coords), 0)

    def penalty(self, coords) -> float:
        return self.weight * float(np.log1p(self.count(coords)))

    def add(self, coords) -> None:
        k = self.key(coords)
        self.counts[k] = self.counts.get(k, 0) + 1
        self.total += 1

    def state(self) -> dict:
        """The counts in a JSON-friendly form (for the checkpoint side file), with cell and weight for a check on resume."""
        return {"cells": [list(k) for k in self.counts], "counts": list(self.counts.values()), "total": self.total,
                "cell": [float(c) for c in np.atleast_1d(self.cell)], "weight": float(self.weight)}

    def load_state(self, state: dict) -> None:
        """Restore counts written by :meth:`state`. Raises ValueError if they were made with another cell or weight."""
        if "cell" in state and not np.allclose(np.atleast_1d(state["cell"]), np.atleast_1d(self.cell)):
            raise ValueError(f"selection memory: saved counts used cell {state['cell']}, this memory has {np.atleast_1d(self.cell).tolist()}")
        if "weight" in state and not np.isclose(float(state["weight"]), float(self.weight)):
            raise ValueError(f"selection memory: saved counts used weight {state['weight']}, this memory has {self.weight}")
        self.counts = {tuple(int(i) for i in k): int(n) for k, n in zip(state["cells"], state["counts"])}
        self.total = int(state["total"])
