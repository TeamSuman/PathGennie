"""String-method path refiners in collective-variable space.

Two established refiners that take the same input as the walker protocol of
:class:`~pathrefinement.refiner.PathRefiner` (an initial path in CV space) and
move it to the minimum free-energy path (MFEP):

* :class:`MeanForceString` -- restrained sampling at every image; each image
  moves along ``M (mean_cv - center)``, where ``M`` is the metric tensor of the
  CVs (Maragliano et al., JCP 125, 024106 (2006)). With ``M = 1`` and
  ``gain = 1`` each image moves to its window mean and the path is then
  reparametrised, the update of Rosta et al., JACS 133, 8934 (2011).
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

    sample(image, center, n_steps, state) -> (mean_cv, state[, info])

runs ``n_steps`` of dynamics restrained to ``center`` (the CV values of image
number ``image``), starting from ``state`` (``None`` on the first call for that
image), and returns the mean CV position and the state to continue from.

``SwarmString(sample=...)``::

    sample(image, center, n_equil, n_swarm, swarm_size, state) -> ((start_cvs, end_cvs), state[, info])

runs ``n_equil`` restrained steps, then ``swarm_size`` unrestrained
trajectories of ``n_swarm`` steps from configurations of that restrained run,
and returns the CV values at the start and at the end of every trajectory, two
arrays ``[swarm_size, n_cv]``. The drift is taken per trajectory, end minus
start, as in Pan et al. Taking it from the image centre instead would add the
offset of the restrained window (start minus centre), which is a mean-force
step without the metric tensor and usually dominates a short swarm.

``info`` is an optional dict:

* ``"metric"`` (mean-force string only): the window average of the metric
  tensor ``M_ab = sum_i (1/m_i) (d cv_a / d x_i) (d cv_b / d x_i)``, shape
  ``[n_cv, n_cv]``. **It is needed whenever the CVs are not Cartesian
  coordinates of atoms of equal mass** (distances, angles, mixed units).
  Without it the mean-force string follows the plain free-energy gradient in CV
  space and converges to a different path than the swarm string, whose drift
  contains ``M`` through the dynamics. Only the direction of ``M`` is used: it
  is scaled to unit largest eigenvalue, so the step is never longer than
  ``gain`` times the window-mean shift. With very unequal eigenvalues the slow
  CVs then need a larger ``gain`` (up to the eigenvalue ratio). With a
  position-dependent ``M`` the two refiners agree only up to terms of order
  kT (the swarm drift has a ``kT div M`` term that the MFEP definition of
  Maragliano et al. does not).
* ``"calls"``: the force calls the sampler really spent. Without it the refiner
  counts integration steps: ``n_steps`` per image for the mean-force string and
  ``n_equil + swarm_size * n_swarm`` for the swarm string. An MD engine usually
  spends one more force call per started run (per swarm trajectory in
  particular); report it here so costs can be compared fairly.

Periodic CVs (dihedrals) are handled with ``period``: displacements are taken by
the minimum-image rule and the path is kept continuous (unwrapped) internally, so
``center`` may lie outside the primary interval; the sampler must wrap it and
must average periodic CVs relative to ``center``.

With ``fixed_ends=True`` (default) the two end images are not sampled and not
moved. With ``fixed_ends=False`` they are sampled and move with the full
displacement, so they relax into their basins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "wrap",
    "unwrap",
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
def _period(period, n_cv):
    if period is None:
        return None
    p = np.array([np.nan if q is None else float(q) for q in period], dtype=float)
    if p.shape != (n_cv,):
        raise ValueError("period must have one entry per CV (None or 0 for a non-periodic CV)")
    p[~(p > 0.0)] = np.nan
    return None if np.all(np.isnan(p)) else p


def wrap(delta: np.ndarray, period=None) -> np.ndarray:
    """Minimum-image form of a CV difference; ``period`` has one entry per CV (None/0: not periodic)."""
    d = np.asarray(delta, dtype=float)
    p = _period(period, d.shape[-1])
    if p is None:
        return d
    per = np.where(np.isnan(p), 1.0, p)
    return np.where(np.isnan(p), d, d - per * np.round(d / per))


def unwrap(path: np.ndarray, period=None) -> np.ndarray:
    """Make a path continuous across periodic boundaries (image 0 is kept)."""
    p = np.asarray(path, dtype=float)
    if _period(period, p.shape[1]) is None:
        return p.copy()
    return p[0] + np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(wrap(np.diff(p, axis=0), period), axis=0)])


def reparametrize(path: np.ndarray, n_images: Optional[int] = None, period=None) -> np.ndarray:
    """Return ``path`` with images at equal arc length (linear interpolation).

    ``path`` is ``[n_images, n_cv]``. The two end images are kept exactly. With
    ``period`` the path is unwrapped first and returned continuous.
    """
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or p.shape[0] < 2:
        raise ValueError("path must be an array [n_images >= 2, n_cv]")
    p = unwrap(p, period)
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
    """Unit tangents by central differences (one-sided at the ends); ``path`` must be continuous."""
    p = np.asarray(path, dtype=float)
    t = np.empty_like(p)
    t[1:-1] = p[2:] - p[:-2]
    t[0] = p[1] - p[0]
    t[-1] = p[-1] - p[-2]
    norm = np.linalg.norm(t, axis=1, keepdims=True)
    return t / np.where(norm > 0.0, norm, 1.0)


def perpendicular(displacement: np.ndarray, path: np.ndarray, fixed_ends: bool = True) -> np.ndarray:
    """Component of ``displacement`` perpendicular to the path.

    The end images get zero (``fixed_ends=True``) or keep their full displacement.
    """
    t = tangents(path)
    d = np.asarray(displacement, dtype=float)
    out = d - np.sum(d * t, axis=1, keepdims=True) * t
    out[0] = 0.0 if fixed_ends else d[0]
    out[-1] = 0.0 if fixed_ends else d[-1]
    return out


def _point_to_polyline(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    a, b = line[None, :-1], line[None, 1:]
    ab = b - a
    ap = points[:, None] - a
    denom = np.sum(ab * ab, axis=-1)
    tp = np.clip(np.sum(ap * ab, axis=-1) / np.where(denom > 0.0, denom, 1.0), 0.0, 1.0)
    return np.linalg.norm(ap - tp[..., None] * ab, axis=-1).min(axis=1)


def path_distance(path: np.ndarray, reference: np.ndarray, period=None) -> float:
    """Symmetric mean distance between two polylines in CV space.

    With ``period`` both are unwrapped and ``path`` is shifted by whole periods so that its first image lies in the
    same periodic cell as the first image of ``reference``.
    """
    q = unwrap(path, period)
    r = unwrap(reference, period)
    per = _period(period, q.shape[1])
    if per is not None:
        shift = np.where(np.isnan(per), 0.0, np.round((q[0] - r[0]) / np.where(np.isnan(per), 1.0, per)) * np.where(np.isnan(per), 0.0, per))
        q = q - shift
    p = reparametrize(q, 4 * len(q))
    return 0.5 * float(_point_to_polyline(p, r).mean() + _point_to_polyline(r, q).mean())


# ------------------------------------------------------------------------ result
@dataclass
class StringResult:
    """Outcome of a string refinement.

    ``path`` is the final path (the average of the last half of the iterations
    when ``average=True``), ``history`` the path after every iteration,
    ``calls`` the cumulative force calls of this ``run`` after every iteration
    (a continued run counts from zero again), ``displacement`` the mean image
    displacement of every iteration, ``converged`` whether the stopping rule
    was met, and ``states`` the sampler states of the images, so a later call
    can continue from them. Paths are continuous: with periodic CVs they are
    not wrapped back into the primary interval.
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


def _unpack(ret):
    if not isinstance(ret, tuple) or len(ret) not in (2, 3):
        raise ValueError("a sampler must return (value, state) or (value, state, info)")
    return ret[0], ret[1], (ret[2] if len(ret) == 3 and ret[2] else {})


class _StringBase:
    def __init__(self, n_iterations, tol, window, drift_ratio, smoothing, average, max_calls, callback, fixed_ends,
                 period, project):
        if n_iterations < 1:
            raise ValueError("n_iterations must be >= 1")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        if window < 2:
            raise ValueError("window must be >= 2")
        self.n_iterations = int(n_iterations)
        self.tol = tol
        self.window = int(window)
        self.drift_ratio = float(drift_ratio)
        self.smoothing = float(smoothing)
        self.average = bool(average)
        self.max_calls = max_calls
        self.callback = callback
        self.fixed_ends = bool(fixed_ends)
        self.period = period
        self.project = bool(project)

    def _displacement(self, image, center, state):  # pragma: no cover - abstract
        """-> (displacement of the image, new state, force calls)."""
        raise NotImplementedError

    def _step(self, path, states) -> Tuple[np.ndarray, int]:
        """One update before smoothing and reparametrisation. -> (new path, force calls)."""
        m = path.shape[0]
        d = np.zeros_like(path)
        calls = 0
        for i in (range(1, m - 1) if self.fixed_ends else range(m)):
            d[i], states[i], used = self._displacement(i, path[i], states[i])
            calls += int(used)
        if self.project:
            d = perpendicular(d, path, fixed_ends=self.fixed_ends)
        return path + d, calls

    def _stopped_drifting(self, history, start) -> bool:
        """Over the last ``window`` iterations the path moved by less than ``tol`` in total, and that net movement is
        less than ``drift_ratio`` of the distance travelled (the path fluctuates instead of drifting)."""
        w = self.window
        if len(history) < w:
            return False
        seq = ([start] if len(history) == w else [history[-w - 1]]) + history[-w:]
        net = float(np.linalg.norm(seq[-1] - seq[0], axis=1).mean())
        travelled = float(sum(np.linalg.norm(b - a, axis=1).mean() for a, b in zip(seq[:-1], seq[1:])))
        return net < self.tol and (travelled == 0.0 or net < self.drift_ratio * travelled)

    def run(self, path: np.ndarray, states: Optional[Sequence[Any]] = None) -> StringResult:
        """Refine ``path`` (``[n_images, n_cv]``). ``states``: sampler states to continue from."""
        p = reparametrize(path, period=self.period)
        m = p.shape[0]
        if m < 3:
            raise ValueError("a string needs at least 3 images")
        st = list(states) if states is not None else [None] * m
        if len(st) != m:
            raise ValueError("states must have one entry per image")
        res = StringResult(path=p.copy(), states=st)
        start = p.copy()
        calls = 0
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
            if self.tol is not None and self._stopped_drifting(res.history, start):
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


_COMMON = """
    n_iterations:
        Run at most this many iterations.
    tol, window, drift_ratio:
        Stopping rule, off when ``tol`` is None. The run stops once, over the
        last ``window`` iterations, the path moved by less than ``tol`` in
        total (mean over images, CV units) **and** this net movement is less
        than ``drift_ratio`` of the distance it travelled, i.e. it fluctuates
        rather than drifts. The size of one step alone says nothing: it scales
        with gain / (restraint stiffness) and is small far from the MFEP too.
        A drift slower than the sampling noise over ``window`` iterations
        cannot be seen; choose ``window`` accordingly. Without sampling noise
        the rule never fires; use ``n_iterations``.
    smoothing:
        Optional light smoothing of the path before reparametrisation (0 to 1).
    average:
        Return the average of the last half of the iterations (lower noise).
    max_calls:
        Force-call budget, tested after each iteration: the run stops after
        the iteration in which it is reached, so it can be exceeded by up to
        one iteration.
    callback:
        ``callback(iteration, path, calls)`` after every iteration.
    fixed_ends:
        Keep the end images (default; they are then not sampled) or let them relax.
    period:
        One entry per CV: its period, or None for a non-periodic CV.
    project:
        Remove the component of the update along the path before the
        reparametrisation. Default False: the reparametrisation already
        removes motion along the path (the simplified string of E, Ren and
        Vanden-Eijnden, JCP 126, 164103 (2007)), and with central-difference
        tangents the projected update does not settle beyond about 20 images.
"""


class MeanForceString(_StringBase):
    __doc__ = """Mean-force (restrained-mean) string.

    Each iteration runs ``n_steps`` restrained steps per image and moves every
    image by ``gain`` times ``M (mean_cv - center)``; the path is then
    reparametrised to equal arc length. ``M`` is the metric tensor reported by
    the sampler (``info["metric"]``), the identity if absent.

    Parameters
    ----------
    sample:
        ``sample(image, center, n_steps, state) -> (mean_cv, state[, info])``
        (see the module docstring).
    n_steps:
        Restrained steps per image and iteration.
    gain:
        Step length; with the identity metric, 1 moves each image to its window
        mean (before reparametrisation).""" + _COMMON + """
    Notes
    -----
    The restraint must be stiff enough that each window stays on its image
    (window spread well below the image spacing); with a soft restraint the
    windows slide into the basins and the path cuts the corner of the MFEP.
    The fixed point is the MFEP of the free energy smoothed by the restraint
    (a Gaussian of variance kT / k per CV), so a small bias of that order
    remains at finite temperature.
    """

    def __init__(self, sample: Callable, n_steps: int, gain: float = 1.0, n_iterations: int = 100,
                 tol: Optional[float] = None, window: int = 10, drift_ratio: float = 0.5, smoothing: float = 0.0,
                 average: bool = False, max_calls: Optional[int] = None, callback: Optional[Callable] = None,
                 fixed_ends: bool = True, period: Optional[Sequence] = None, project: bool = False):
        super().__init__(n_iterations, tol, window, drift_ratio, smoothing, average, max_calls, callback, fixed_ends,
                         period, project)
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if gain <= 0.0:
            raise ValueError("gain must be > 0")
        self.sample, self.n_steps, self.gain = sample, int(n_steps), float(gain)

    def _displacement(self, image, center, state):
        mean, state, info = _unpack(self.sample(image, center, self.n_steps, state))
        d = wrap(np.asarray(mean, dtype=float) - center, self.period)
        metric = info.get("metric")
        if metric is not None:
            metric = np.asarray(metric, dtype=float)
            if metric.shape != (center.size, center.size):
                raise ValueError("info['metric'] must have shape [n_cv, n_cv]")
            top = float(np.linalg.eigvalsh(0.5 * (metric + metric.T)).max())
            if not top > 0.0:
                raise ValueError("info['metric'] must have a positive eigenvalue")
            d = metric @ d / top
        return self.gain * d, state, info.get("calls", self.n_steps)


class SwarmString(_StringBase):
    __doc__ = """String method with swarms of trajectories (Pan, Sezer and Roux 2008).

    Each iteration runs ``n_equil`` restrained steps per image, launches
    ``swarm_size`` unrestrained trajectories of ``n_swarm`` steps and moves each
    image by ``gain`` times the mean drift of its swarm, the drift of a
    trajectory being its end CVs minus its start CVs.

    The drift contains the metric tensor through the dynamics (to leading
    order ``-tau M grad F`` plus a ``kT div M`` term and inertial corrections),
    so no ``info["metric"]`` is used. It is small for short swarms and grows
    with ``n_swarm``; expect more iterations than for the mean-force string, or
    use ``gain > 1`` (which amplifies the sampling noise by the same factor).
    The start configurations should be decorrelated: choose ``n_equil`` of
    several correlation times of the restrained window per swarm member, or
    accept a noisier drift.

    Parameters
    ----------
    sample:
        ``sample(image, center, n_equil, n_swarm, swarm_size, state) ->
        ((start_cvs, end_cvs), state[, info])`` (see the module docstring).
    n_equil, n_swarm, swarm_size:
        Restrained steps, steps per swarm trajectory, trajectories per image.
    gain:
        Multiplies the mean drift.""" + _COMMON

    def __init__(self, sample: Callable, n_equil: int, n_swarm: int, swarm_size: int, project: bool = False,
                 gain: float = 1.0, n_iterations: int = 100, tol: Optional[float] = None, window: int = 10,
                 drift_ratio: float = 0.5, smoothing: float = 0.0, average: bool = False,
                 max_calls: Optional[int] = None, callback: Optional[Callable] = None, fixed_ends: bool = True,
                 period: Optional[Sequence] = None):
        super().__init__(n_iterations, tol, window, drift_ratio, smoothing, average, max_calls, callback, fixed_ends,
                         period, project)
        if min(n_equil, n_swarm, swarm_size) < 1:
            raise ValueError("n_equil, n_swarm and swarm_size must be >= 1")
        if gain <= 0.0:
            raise ValueError("gain must be > 0")
        self.sample = sample
        self.n_equil, self.n_swarm, self.swarm_size = int(n_equil), int(n_swarm), int(swarm_size)
        self.gain = float(gain)

    def _displacement(self, image, center, state):
        value, state, info = _unpack(self.sample(image, center, self.n_equil, self.n_swarm, self.swarm_size, state))
        try:
            starts, ends = (np.asarray(v, dtype=float) for v in value)
        except (TypeError, ValueError):
            raise ValueError("swarm sampler must return (start_cvs, end_cvs)") from None
        shape = (self.swarm_size, center.size)
        if starts.shape != shape or ends.shape != shape:
            raise ValueError("swarm sampler must return (start_cvs, end_cvs), each [swarm_size, n_cv]")
        drift = wrap(ends - starts, self.period).mean(axis=0)
        return self.gain * drift, state, info.get("calls", self.n_equil + self.swarm_size * self.n_swarm)


# --------------------------------------------------------------- reference sampler
class LangevinSampler:
    """Reference sampler for analytic potentials (underdamped Langevin, BAOAB, unit mass).

    ``gradient(x) -> dV/dx`` for positions ``x`` of shape ``[..., n_dim]``. The
    CVs are the first ``n_cv`` coordinates times ``cv_scale`` (default 1), so a
    non-trivial metric tensor ``diag(cv_scale**2)`` can be tested. Use
    :meth:`restrained_mean` as the ``sample`` of :class:`MeanForceString` and
    :meth:`swarm` as the ``sample`` of :class:`SwarmString`. The restraint
    energy is ``0.5 * k * (cv - center)**2``.

    Every gradient evaluation is counted in ``calls`` and reported to the
    refiner. Gradients at the end of a restrained run and at the swarm start
    configurations are reused, so a restrained block of n steps costs n calls
    and a swarm trajectory of n steps costs n calls (plus one call per image at
    the very first iteration).
    """

    def __init__(self, gradient: Callable[[np.ndarray], np.ndarray], n_dim: int, kT: float = 1.0, dt: float = 0.01,
                 friction: float = 1.0, k: float = 100.0, n_cv: Optional[int] = None, seed: Optional[int] = None,
                 skip_fraction: float = 0.2, cv_scale: Optional[Sequence[float]] = None):
        self.gradient, self.n_dim, self.kT, self.dt = gradient, int(n_dim), float(kT), float(dt)
        self.friction, self.k, self.n_cv = float(friction), float(k), int(n_cv or n_dim)
        self.rng = np.random.default_rng(seed)
        self.skip_fraction = float(skip_fraction)
        self.scale = np.ones(self.n_cv) if cv_scale is None else np.asarray(cv_scale, dtype=float)
        if self.scale.shape != (self.n_cv,):
            raise ValueError("cv_scale must have one entry per CV")
        self.metric = None if cv_scale is None else np.diag(self.scale ** 2)
        self.calls = 0

    def _grad(self, x):
        self.calls += int(np.prod(x.shape[:-1], dtype=int)) if x.ndim > 1 else 1
        return np.asarray(self.gradient(x), dtype=float)

    def _run(self, x, v, g, n, center=None, accumulate_from=None, grab=()):
        """n BAOAB steps from (x, v) with bare gradient g at x. -> x, v, g, mean CV, grabbed (x, g) pairs."""
        dt = self.dt
        c1 = np.exp(-self.friction * dt)
        c2 = np.sqrt((1.0 - c1 * c1) * self.kT)

        def force(x, g):
            f = -g
            if center is not None:
                f = f.copy()
                f[..., :self.n_cv] -= self.k * self.scale * (self.scale * x[..., :self.n_cv] - center)
            return f

        x, v = np.array(x, dtype=float), np.array(v, dtype=float)
        f = force(x, g)
        acc, cnt, out = np.zeros(x.shape[:-1] + (self.n_cv,)), 0, []
        for i in range(int(n)):
            v += 0.5 * dt * f
            x += 0.5 * dt * v
            v = c1 * v + c2 * self.rng.standard_normal(x.shape)
            x += 0.5 * dt * v
            g = self._grad(x)
            f = force(x, g)
            v += 0.5 * dt * f
            if accumulate_from is not None and i >= accumulate_from:
                acc += self.scale * x[..., :self.n_cv]
                cnt += 1
            if (i + 1) in grab:
                out.append((x.copy(), g.copy()))
        return x, v, g, (acc / cnt if cnt else None), out

    def _init(self, center, state):
        if state is not None:
            return state
        x = np.zeros(self.n_dim)
        x[:self.n_cv] = np.asarray(center, dtype=float) / self.scale
        return x, np.sqrt(self.kT) * self.rng.standard_normal(self.n_dim), self._grad(x)

    def _info(self, calls0):
        info = {"calls": self.calls - calls0}
        if self.metric is not None:
            info["metric"] = self.metric
        return info

    def restrained_mean(self, image, center, n_steps, state):
        c0 = self.calls
        x, v, g = self._init(center, state)
        skip = min(int(self.skip_fraction * n_steps), n_steps - 1)
        x, v, g, mean, _ = self._run(x, v, g, n_steps, center=np.asarray(center, float), accumulate_from=skip)
        return mean, (x, v, g), self._info(c0)

    def swarm(self, image, center, n_equil, n_swarm, swarm_size, state):
        c0 = self.calls
        x, v, g = self._init(center, state)
        first = n_equil // 2 if n_equil >= 2 * swarm_size else 0
        grab = sorted({max(1, int(round(first + (n_equil - first) * (j + 1) / swarm_size))) for j in range(swarm_size)})
        x, v, g, _, conf = self._run(x, v, g, n_equil, center=np.asarray(center, float), grab=grab)
        while len(conf) < swarm_size:
            conf = conf + conf
        xs = np.stack([c[0] for c in conf[:swarm_size]])
        gs = np.stack([c[1] for c in conf[:swarm_size]])
        vs = np.sqrt(self.kT) * self.rng.standard_normal(xs.shape)
        xe, _, _, _, _ = self._run(xs, vs, gs, n_swarm)
        info = self._info(c0)
        info.pop("metric", None)
        return (self.scale * xs[:, :self.n_cv], self.scale * xe[:, :self.n_cv]), (x, v, g), info
