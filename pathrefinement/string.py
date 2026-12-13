"""String-method path refiners in collective-variable space.

Two established refiners that take the same input as the walker protocol of
:class:`~pathrefinement.refiner.PathRefiner` (an initial path in CV space) and
move it to the minimum free-energy path (MFEP):

* :class:`MeanForceString` -- restrained sampling at every image; each image
  moves to the mean CV position of its restrained window. With ``gain=1`` this
  is the mean-position update of Rosta et al., JACS 133, 8934 (2011), a
  finite-temperature string in the sense of Maragliano et al., JCP 125, 024106
  (2006).
* :class:`SwarmString` -- the string method with swarms of trajectories, Pan,
  Sezer and Roux, JPCB 112, 3432 (2008): short unrestrained trajectories from
  each restrained image; each image moves by the mean drift of its swarm.

Both are engine-agnostic. The dynamics are supplied as a callable, so any
backend (AMBER, GROMACS, OpenMM, a toy potential) can drive them, and the module
needs NumPy only. :class:`LangevinSampler` is a small reference sampler for
analytic potentials; the tests and the comparison example use it.

Sampler contracts
-----------------
``MeanForceString(sample=...)``::

    sample(image, center, n_steps, state) -> (mean_cv, state)

runs ``n_steps`` of dynamics restrained to ``center`` (the CV values of image
number ``image``), starting from ``state`` (``None`` on the first call for that
image), and returns the mean CV position and the state to continue from.

``SwarmString(sample=...)``::

    sample(image, center, n_equil, n_swarm, swarm_size, state) -> (end_cvs, state)

runs ``n_equil`` restrained steps, then ``swarm_size`` unrestrained
trajectories of ``n_swarm`` steps from configurations of that restrained run,
and returns their final CV values as an array ``[swarm_size, n_cv]``.

Cost is counted in force calls: ``n_images * n_steps`` per iteration for the
mean-force string, ``n_images * (n_equil + swarm_size * n_swarm)`` for the swarm
string. End images stay fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "reparametrize",
    "tangents",
    "perpendicular",
    "path_distance",
    "StringResult",
    "MeanForceString",
    "SwarmString",
    "LangevinSampler",
]


# ---------------------------------------------------------------------- geometry
def reparametrize(path: np.ndarray, n_images: Optional[int] = None) -> np.ndarray:
    """Return ``path`` with images at equal arc length (linear interpolation).

    ``path`` is ``[n_images, n_cv]``. The two end images are kept exactly.
    """
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or p.shape[0] < 2:
        raise ValueError("path must be an array [n_images >= 2, n_cv]")
    n = int(n_images or p.shape[0])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0.0:
        raise ValueError("path has zero length")
    t = np.linspace(0.0, cum[-1], n)
    out = np.stack([np.interp(t, cum, p[:, k]) for k in range(p.shape[1])], axis=1)
    out[0], out[-1] = p[0], p[-1]
    return out


def tangents(path: np.ndarray) -> np.ndarray:
    """Unit tangents by central differences (one-sided at the ends)."""
    p = np.asarray(path, dtype=float)
    t = np.empty_like(p)
    t[1:-1] = p[2:] - p[:-2]
    t[0] = p[1] - p[0]
    t[-1] = p[-1] - p[-2]
    norm = np.linalg.norm(t, axis=1, keepdims=True)
    return t / np.where(norm > 0.0, norm, 1.0)


def perpendicular(displacement: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Component of ``displacement`` perpendicular to the path; zero at the ends."""
    t = tangents(path)
    d = np.asarray(displacement, dtype=float)
    out = d - np.sum(d * t, axis=1, keepdims=True) * t
    out[0] = 0.0
    out[-1] = 0.0
    return out


def _point_to_polyline(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    a, b = line[None, :-1], line[None, 1:]
    ab = b - a
    ap = points[:, None] - a
    denom = np.sum(ab * ab, axis=-1)
    tp = np.clip(np.sum(ap * ab, axis=-1) / np.where(denom > 0.0, denom, 1.0), 0.0, 1.0)
    return np.linalg.norm(ap - tp[..., None] * ab, axis=-1).min(axis=1)


def path_distance(path: np.ndarray, reference: np.ndarray) -> float:
    """Symmetric mean distance between two polylines in CV space."""
    p = reparametrize(path, 4 * len(path))
    r = np.asarray(reference, dtype=float)
    return 0.5 * float(_point_to_polyline(p, r).mean() + _point_to_polyline(r, np.asarray(path, float)).mean())


# ------------------------------------------------------------------------ result
@dataclass
class StringResult:
    """Outcome of a string refinement.

    ``path`` is the final path (the average of the last half of the iterations
    when ``average=True``), ``history`` the path after every iteration,
    ``calls`` the cumulative force calls after every iteration, ``displacement``
    the mean image displacement of every iteration, ``converged`` whether the
    stopping rule was met, and ``states`` the sampler states of the images, so a
    later call can continue from them.
    """

    path: np.ndarray
    history: List[np.ndarray] = field(default_factory=list)
    calls: List[int] = field(default_factory=list)
    displacement: List[float] = field(default_factory=list)
    converged: bool = False
    states: List[Any] = field(default_factory=list)

    @property
    def n_iterations(self) -> int:
        return len(self.history)

    @property
    def total_calls(self) -> int:
        return int(self.calls[-1]) if self.calls else 0


def _smooth(path: np.ndarray, s: float) -> np.ndarray:
    if not s:
        return path
    out = path.copy()
    out[1:-1] = (1.0 - s) * path[1:-1] + 0.5 * s * (path[:-2] + path[2:])
    return out


class _StringBase:
    def __init__(self, n_iterations, tol, patience, smoothing, average, max_calls, callback):
        if n_iterations < 1:
            raise ValueError("n_iterations must be >= 1")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        self.n_iterations = int(n_iterations)
        self.tol = tol
        self.patience = int(patience)
        self.smoothing = float(smoothing)
        self.average = bool(average)
        self.max_calls = max_calls
        self.callback = callback

    def _step(self, path, states) -> Tuple[np.ndarray, int]:  # pragma: no cover - abstract
        raise NotImplementedError

    def run(self, path: np.ndarray, states: Optional[Sequence[Any]] = None) -> StringResult:
        """Refine ``path`` (``[n_images, n_cv]``). ``states``: sampler states to continue from."""
        p = reparametrize(path)
        m = p.shape[0]
        if m < 3:
            raise ValueError("a string needs at least 3 images")
        st = list(states) if states is not None else [None] * m
        if len(st) != m:
            raise ValueError("states must have one entry per image")
        res = StringResult(path=p.copy(), states=st)
        calls, quiet = 0, 0
        for it in range(self.n_iterations):
            new, used = self._step(p, st)
            new = reparametrize(_smooth(new, self.smoothing))
            disp = float(np.linalg.norm(new - p, axis=1).mean())
            p = new
            calls += int(used)
            res.history.append(p.copy())
            res.calls.append(calls)
            res.displacement.append(disp)
            if self.callback is not None:
                self.callback(it, p, calls)
            if self.tol is not None:
                quiet = quiet + 1 if disp < self.tol else 0
                if quiet >= self.patience:
                    res.converged = True
                    break
            if self.max_calls is not None and calls >= self.max_calls:
                break
        if self.average and res.history:
            half = res.history[len(res.history) // 2:]
            res.path = reparametrize(np.mean(half, axis=0))
        else:
            res.path = p.copy()
        return res


class MeanForceString(_StringBase):
    """Mean-force (restrained-mean) string.

    Each iteration runs ``n_steps`` restrained steps per image and moves every
    interior image by ``gain`` times the perpendicular part of
    ``mean_cv - center``; the path is then reparametrised to equal arc length.

    Parameters
    ----------
    sample:
        ``sample(image, center, n_steps, state) -> (mean_cv, state)`` (see the
        module docstring).
    n_steps:
        Restrained steps per image and iteration.
    gain:
        Step length; 1 moves each image to its window mean.
    n_iterations, tol, patience:
        Run at most ``n_iterations``; with ``tol`` set, stop once the mean image
        displacement stayed below ``tol`` for ``patience`` iterations. A useful
        ``tol`` is the thermal spread of the window mean, not zero: the path
        keeps fluctuating by the sampling noise.
    smoothing:
        Optional light smoothing of the path before reparametrisation (0 to 1).
    average:
        Return the average of the last half of the iterations (lower noise).
    max_calls:
        Optional force-call budget.
    callback:
        ``callback(iteration, path, calls)`` after every iteration.

    Notes
    -----
    The restraint must be stiff enough that each window stays on its image
    (window spread well below the image spacing); with a soft restraint the
    windows slide into the basins and the path cuts the corner of the MFEP.
    """

    def __init__(self, sample: Callable, n_steps: int, gain: float = 1.0, n_iterations: int = 100,
                 tol: Optional[float] = None, patience: int = 3, smoothing: float = 0.0, average: bool = False,
                 max_calls: Optional[int] = None, callback: Optional[Callable] = None):
        super().__init__(n_iterations, tol, patience, smoothing, average, max_calls, callback)
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if gain <= 0.0:
            raise ValueError("gain must be > 0")
        self.sample, self.n_steps, self.gain = sample, int(n_steps), float(gain)

    def _step(self, path, states):
        mean = np.empty_like(path)
        for i in range(path.shape[0]):
            mean[i], states[i] = self.sample(i, path[i], self.n_steps, states[i])
        return path + self.gain * perpendicular(mean - path, path), path.shape[0] * self.n_steps


class SwarmString(_StringBase):
    """String method with swarms of trajectories (Pan, Sezer and Roux 2008).

    Each iteration runs ``n_equil`` restrained steps per image, launches
    ``swarm_size`` unrestrained trajectories of ``n_swarm`` steps and moves each
    interior image by the mean drift of its swarm. ``project=True`` (default)
    removes the drift along the path before reparametrisation.

    ``sample(image, center, n_equil, n_swarm, swarm_size, state) -> (end_cvs, state)``;
    the other parameters are as for :class:`MeanForceString`.
    """

    def __init__(self, sample: Callable, n_equil: int, n_swarm: int, swarm_size: int, project: bool = True,
                 n_iterations: int = 100, tol: Optional[float] = None, patience: int = 3, smoothing: float = 0.0,
                 average: bool = False, max_calls: Optional[int] = None, callback: Optional[Callable] = None):
        super().__init__(n_iterations, tol, patience, smoothing, average, max_calls, callback)
        if min(n_equil, n_swarm, swarm_size) < 1:
            raise ValueError("n_equil, n_swarm and swarm_size must be >= 1")
        self.sample = sample
        self.n_equil, self.n_swarm, self.swarm_size, self.project = int(n_equil), int(n_swarm), int(swarm_size), project

    def _step(self, path, states):
        drift = np.zeros_like(path)
        for i in range(path.shape[0]):
            ends, states[i] = self.sample(i, path[i], self.n_equil, self.n_swarm, self.swarm_size, states[i])
            ends = np.asarray(ends, dtype=float)
            if ends.shape != (self.swarm_size, path.shape[1]):
                raise ValueError("swarm sampler must return an array [swarm_size, n_cv]")
            drift[i] = ends.mean(axis=0) - path[i]
        if self.project:
            drift = perpendicular(drift, path)
        else:
            drift[0] = 0.0
            drift[-1] = 0.0
        return path + drift, path.shape[0] * (self.n_equil + self.swarm_size * self.n_swarm)


# --------------------------------------------------------------- reference sampler
class LangevinSampler:
    """Reference sampler for analytic potentials (underdamped Langevin, BAOAB, unit mass).

    ``gradient(x) -> dV/dx`` for positions ``x`` of shape ``[..., n_dim]``; the
    first ``n_cv`` coordinates are the CVs. Use :meth:`restrained_mean` as the
    ``sample`` of :class:`MeanForceString` and :meth:`swarm` as the ``sample`` of
    :class:`SwarmString`. The restraint energy is ``0.5 * k * (cv - center)**2``.
    """

    def __init__(self, gradient: Callable[[np.ndarray], np.ndarray], n_dim: int, kT: float = 1.0, dt: float = 0.01,
                 friction: float = 1.0, k: float = 100.0, n_cv: Optional[int] = None, seed: Optional[int] = None,
                 skip_fraction: float = 0.2):
        self.gradient, self.n_dim, self.kT, self.dt = gradient, int(n_dim), float(kT), float(dt)
        self.friction, self.k, self.n_cv = float(friction), float(k), int(n_cv or n_dim)
        self.rng = np.random.default_rng(seed)
        self.skip_fraction = float(skip_fraction)
        self.calls = 0

    def _run(self, x, v, n, center=None, accumulate_from=None, grab=()):
        dt = self.dt
        c1 = np.exp(-self.friction * dt)
        c2 = np.sqrt((1.0 - c1 * c1) * self.kT)

        def force(x):
            f = -np.asarray(self.gradient(x), dtype=float)
            if center is not None:
                f[..., :self.n_cv] -= self.k * (x[..., :self.n_cv] - center)
            return f

        x, v = np.array(x, dtype=float), np.array(v, dtype=float)
        f = force(x)
        acc, cnt, out = np.zeros(x.shape[:-1] + (self.n_cv,)), 0, []
        for i in range(int(n)):
            v += 0.5 * dt * f
            x += 0.5 * dt * v
            v = c1 * v + c2 * self.rng.standard_normal(x.shape)
            x += 0.5 * dt * v
            f = force(x)
            v += 0.5 * dt * f
            if accumulate_from is not None and i >= accumulate_from:
                acc += x[..., :self.n_cv]
                cnt += 1
            if (i + 1) in grab:
                out.append(x.copy())
        self.calls += int(n) * int(np.prod(x.shape[:-1], dtype=int) or 1)
        return x, v, (acc / cnt if cnt else None), out

    def _init(self, center, state):
        if state is not None:
            return state
        x = np.zeros(self.n_dim)
        x[:self.n_cv] = center
        return x, np.sqrt(self.kT) * self.rng.standard_normal(self.n_dim)

    def restrained_mean(self, image, center, n_steps, state):
        x, v = self._init(center, state)
        skip = min(int(self.skip_fraction * n_steps), n_steps - 1)
        x, v, mean, _ = self._run(x, v, n_steps, center=np.asarray(center, float), accumulate_from=skip)
        return mean, (x, v)

    def swarm(self, image, center, n_equil, n_swarm, swarm_size, state):
        x, v = self._init(center, state)
        first = n_equil // 2 if n_equil >= 2 * swarm_size else 0
        grab = sorted({max(1, int(round(first + (n_equil - first) * (j + 1) / swarm_size))) for j in range(swarm_size)})
        x, v, _, conf = self._run(x, v, n_equil, center=np.asarray(center, float), grab=grab)
        while len(conf) < swarm_size:
            conf = conf + conf
        xs = np.stack(conf[:swarm_size])
        vs = np.sqrt(self.kT) * self.rng.standard_normal(xs.shape)
        xe, _, _, _ = self._run(xs, vs, n_swarm)
        return xe[:, :self.n_cv], (x, v)
