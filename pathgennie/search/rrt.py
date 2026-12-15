"""Rapidly-exploring Random Trees (RRT / RRT-Connect) over a PathGennie swarm.

The greedy driver follows a monotone progress metric, so it cannot backtrack,
change direction, or move orthogonally to the CV — the failure mode the paper
shows on Wolfe-Quapp.  RRT reframes each expansion as growing a tree in CV space:

1. sample a random CV target ``q_rand`` (occasionally the goal — *goal biasing*);
2. find the nearest existing tree node ``q_near`` (by CV distance);
3. run a PathGennie swarm from ``q_near`` and select the sampler whose CV moves
   closest to ``q_rand`` — i.e. the existing
   :func:`~pathgennie.core.selection.softmax_select` with metric ``-||cv-q_rand||``;
4. extend the chosen sampler with a ``tau2`` runner and add it as a new node.

Because targets can point in *any* CV direction and the tree remembers every
node, the search backtracks and explores naturally.  **RRT-Connect** grows two
trees — from the start and from a goal configuration — and links them.

What the stress test of 27 Nov 2026 changed (Mueller-Brown surface, kT = 1, 22 kT barriers;
``PathGennie_QMMM/phaseX/TS1_rrt_mb/RESULT_TS1.md``):

* **The join is tested in the full configuration, not in the CV** (``x_fn``).  With a 1-D CV the old CV-distance
  test joined the trees across a ridge in 12 to 15 of 16 runs.  An optional energy test on the interpolated
  structures (``energy_fn``) rejects joins with a barrier in the gap.
* **Every new node is tested against the whole other tree**, with each node's nearest partner kept incrementally.
* **The tolerance defaults to one extension's displacement**, measured on the first extensions.  The old default
  (0.3) left the crossing itself interpolated; a tight tolerance cost nothing.
* **CONNECT continues from its best node with patience 1.**  Patience 5 from the last node cost 2.6 times more.
* **The limit is a force-call budget** (``max_calls``), reported in the result.  One iteration costs 1 to 26 extensions.
* **Two trials per extension by default.**  One trial was as cheap as eight; more trials bought heat, not speed.
  The random *explore* move (steps 1 to 4) does the climbing: it extends the stored node nearest to a random target.
* **Independent random streams** for the two trees (the second used ``seed + 1``).
* ``tau1`` near or above the basin relaxation time fails; :func:`suggest_tau1` measures it.

This reuses the shared :class:`~pathgennie.core.engine.Engine` and
:class:`~pathgennie.core.parallel.ParallelExecutor`, so RRT is multi-GPU for free
and works with any backend (including the toy Langevin engine used in tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import warnings

import numpy as np

from pathgennie.core.box import call_with_box, frame_coords
from pathgennie.core.engine import Engine, Handle
from pathgennie.core.parallel import ParallelExecutor, SerialExecutor
from pathgennie.core.selection import softmax_select

__all__ = ["Node", "RRTResult", "RRT", "rrt_connect", "line_barrier", "pair_distances", "kabsch_line", "suggest_tau1"]


@dataclass
class Node:
    id: int
    handle: Handle
    cv: np.ndarray
    parent: Optional[int] = None
    x: Optional[np.ndarray] = None      # join-space vector (x_fn of the coordinates; the CV if no x_fn)
    coords: Optional[np.ndarray] = None  # full coordinates, kept only when an energy test needs them


@dataclass
class RRTResult:
    success: bool
    path: List[Node]          # root -> goal (empty if not successful)
    tree_size: int
    goal_node: Optional[Node] = None
    calls: int = 0                        # force calls: extensions (n_expand * tau1 + tau2 each) and join energy tests
    join_index: Optional[int] = None      # path[join_index] and path[join_index + 1] are the two join nodes
    join_gap: Optional[float] = None      # their distance in join space
    join_barrier: Optional[float] = None  # energy on the line between them above the higher end (if energy_fn)
    connect_tol: Optional[float] = None   # the tolerance used (measured if not given)
    rejected_joins: int = 0               # pairs within the tolerance that the energy test refused
    n_diverged: int = 0                   # swarm trials and runners with a non-finite CV, x or coordinates (quarantined)
    trees: Optional[List[List[Node]]] = None


# ---- geometry helpers ------------------------------------------------------------------------------------------
def pair_distances(coords) -> np.ndarray:
    """All interatomic distances of ``coords`` (n_atoms, 3), divided by sqrt(n_pairs): a rotation- and
    translation-invariant ``x_fn``.  The Euclidean distance of two such vectors is the distance-matrix RMSD (dRMSD)
    of the two structures.  Symmetry-equivalent atoms are not permuted."""
    x = np.asarray(coords, dtype=float).reshape(-1, 3)
    i, j = np.triu_indices(len(x), 1)
    return np.linalg.norm(x[i] - x[j], axis=1) / np.sqrt(max(1, len(i)))


def kabsch_line(a, b, n: int) -> np.ndarray:
    """``n`` structures on the straight line from ``a`` to ``b`` after ``b`` is superposed on ``a`` (Kabsch, no
    mass weighting).  The ``interp_fn`` to use for molecules."""
    a = np.asarray(a, dtype=float).reshape(-1, 3); b = np.asarray(b, dtype=float).reshape(-1, 3)
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((b - cb).T @ (a - ca))
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    b2 = (b - cb) @ rot + ca
    t = np.linspace(0.0, 1.0, int(n))[:, None, None]
    return a[None] * (1 - t) + b2[None] * t


def _linear_line(a, b, n: int) -> np.ndarray:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    t = np.linspace(0.0, 1.0, int(n)).reshape((-1,) + (1,) * a.ndim)
    return a[None] * (1 - t) + b[None] * t


def line_barrier(energy_fn: Callable[[np.ndarray], float], a, b, *, n_interp: int = 9,
                 interp_fn: Optional[Callable] = None) -> float:
    """Highest energy on the line from ``a`` to ``b`` above the higher of the two ends (``n_interp`` energies)."""
    line = (interp_fn or _linear_line)(a, b, n_interp)
    v = np.array([float(energy_fn(z)) for z in line])
    return float(v.max() - max(v[0], v[-1]))


def suggest_tau1(engine: Engine, handle: Handle, x_fn: Callable[[np.ndarray], np.ndarray], *, max_steps: int = 200,
                 n_traj: int = 16, n_points: int = 20, seed: int = 0, fraction: float = 0.8) -> dict:
    """Measure how fast unbiased segments from ``handle`` lose memory of it, and suggest ``tau1``.

    Runs ``n_traj`` segments (fresh velocities) to each of ``n_points`` lengths up to ``max_steps`` and records the
    rms displacement in ``x_fn`` space.  ``relaxation_steps`` is the first length at which it reaches ``fraction``
    of its plateau (the mean over the last quarter); the suggestion is half of that.  On the Mueller-Brown surface
    tau1 at or above the relaxation time failed (7 of 16 and fewer) and half of it worked.  Costs about
    ``n_traj * n_points * max_steps / 2`` force calls; the trajectories are discarded.
    """
    rng = np.random.default_rng(seed)
    x0 = np.asarray(call_with_box(x_fn, frame_coords(engine, handle)), dtype=float).ravel()
    lengths = np.unique(np.maximum(1, np.round(np.linspace(1, max_steps, n_points)).astype(int)))
    rms = []
    for n in lengths:
        d2 = []
        for _ in range(n_traj):
            h = engine.clone_anchor(handle)
            t = engine.run_segment(h, int(n), randomize_velocities=True, seed=int(rng.integers(1, 2_147_483_647)))
            d2.append(float(np.sum((np.asarray(call_with_box(x_fn, frame_coords(engine, t)), dtype=float).ravel() - x0) ** 2)))
            if t != h:
                engine.release(h)
            engine.release(t)
        rms.append(float(np.sqrt(np.mean(d2))))
    rms = np.array(rms)
    plateau = float(rms[-max(1, len(rms) // 4):].mean())
    relax = int(lengths[int(np.argmax(rms >= fraction * plateau))])
    return dict(tau1=max(1, relax // 2), relaxation_steps=relax, plateau=plateau, lengths=lengths, rms=rms)


class RRT:
    """A single rapidly-exploring random tree in CV space."""

    def __init__(
        self,
        engine: Engine,
        cv_fn: Callable[[np.ndarray], np.ndarray],
        *,
        lower: Sequence[float],
        upper: Sequence[float],
        tau1: int = 10,
        tau2: int = 5,
        n_expand: int = 2,
        sigma: float = 0.05,
        goal_bias: float = 0.1,
        executor: Optional[ParallelExecutor] = None,
        seed=0,
        x_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        min_node_dist: float = 0.0,
        keep_coords: bool = False,
        target_mode: str = "box",
        partner_bias: float = 0.0,
        local_radius: float = 3.0,
        density_candidates: int = 32,
        max_consecutive_diverged: Optional[int] = 10,
    ):
        self.engine = engine
        self.cv_fn = cv_fn
        self.x_fn = x_fn
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        # tau2 must never exceed tau1. tau1 is the exploratory push (fresh velocities,
        # softmax-selected toward q_rand); tau2 is the relaxation that follows it with
        # velocities continued. Relax for longer than you pushed and the downward fall
        # simply cancels the progress the push just made.
        if int(tau2) > int(tau1):
            warnings.warn(
                f"tau2 ({tau2}) exceeds tau1 ({tau1}): the relaxation segment is longer than "
                "the exploratory push. Downgraded from a hard error pending the tau2 scan.",
                RuntimeWarning, stacklevel=2,
            )
        self.tau1 = int(tau1)
        self.tau2 = int(tau2)
        self.n_expand = int(n_expand)
        self.sigma = float(sigma)
        self.goal_bias = float(goal_bias)
        self.executor = executor or SerialExecutor()
        self.rng = np.random.default_rng(seed)       # seed: an int or a numpy SeedSequence
        self.min_node_dist = float(min_node_dist)
        self.keep_coords = bool(keep_coords)
        if target_mode not in ("box", "local"):
            raise ValueError(f"target_mode must be 'box' or 'local', not {target_mode!r}")
        self.target_mode = target_mode
        self.partner_bias = float(partner_bias)
        self.local_radius = float(local_radius)
        self.density_candidates = int(density_candidates)
        # Raise only if this many expansions in a row produce no finite node (None: never raise, just count).
        self.max_consecutive_diverged = None if max_consecutive_diverged is None else int(max_consecutive_diverged)
        self.n_diverged = 0           # swarm trials / runners quarantined for a non-finite CV, x or coordinates
        self._diverged_streak = 0     # consecutive expansions that returned None
        self.cv_steps: List[float] = []  # parent -> child distance of each extension, in CV space
        self.nodes: List[Node] = []
        self.calls = 0                # force calls spent by this tree's extensions
        self.steps: List[float] = []  # parent -> child distance of each extension, in join space
        self.other: Optional["RRT"] = None           # the partner tree (set by rrt_connect)
        # Node CVs, join-space vectors and each node's nearest node of the partner tree, in arrays that grow by
        # doubling: a new node costs O(nodes), not O(nodes^2).
        self._cv_arr = np.empty((0, 0)); self._x_arr = np.empty((0, 0))
        self.dmin = np.empty(0); self.amin = np.empty(0, dtype=int)

    # -- helpers -------------------------------------------------------------
    def _cv_of(self, coords: np.ndarray) -> np.ndarray:
        # coords may be a FrameCoords carrying the frame's periodic box; cv_fn gets ``box=`` if it declares it.
        return np.atleast_1d(np.asarray(call_with_box(self.cv_fn, coords), dtype=float))

    def _cv(self, handle: Handle) -> np.ndarray:  # kept for callers of the old private name
        return self._cv_of(frame_coords(self.engine, handle))

    def cvs(self) -> np.ndarray:
        return self._cv_arr[:len(self.nodes)]

    def xs(self) -> np.ndarray:
        return self._x_arr[:len(self.nodes)]

    def _store(self, node: Node) -> None:
        k = len(self.nodes)
        if k == 0:
            self._cv_arr = np.empty((64, node.cv.size)); self._x_arr = np.empty((64, node.x.size))
            self.dmin = np.full(64, np.inf); self.amin = np.full(64, -1, dtype=int)
        elif k == len(self._cv_arr):
            self._cv_arr = np.concatenate([self._cv_arr, np.empty_like(self._cv_arr)])
            self._x_arr = np.concatenate([self._x_arr, np.empty_like(self._x_arr)])
            self.dmin = np.concatenate([self.dmin, np.full(k, np.inf)]); self.amin = np.concatenate([self.amin, np.full(k, -1, dtype=int)])
        self._cv_arr[k], self._x_arr[k] = node.cv, node.x
        self.dmin[k], self.amin[k] = np.inf, -1
        o = self.other
        if o is not None and o.nodes:
            d = np.linalg.norm(o.xs() - node.x, axis=1)
            j = int(d.argmin()); self.dmin[k], self.amin[k] = d[j], j
            m = len(o.nodes); better = d < o.dmin[:m]
            o.dmin[:m][better] = d[better]; o.amin[:m][better] = k
        self.nodes.append(node)

    def _cv_x(self, coords) -> tuple:
        """``(cv, x)`` of ``coords``; ``x`` is the CV itself without an ``x_fn``."""
        cv = self._cv_of(coords)
        x = cv if self.x_fn is None else np.asarray(call_with_box(self.x_fn, coords), dtype=float).ravel()
        return cv, x

    @staticmethod
    def _finite(coords, *arrays) -> bool:
        return bool(np.isfinite(np.asarray(coords, dtype=float)).all() and all(np.isfinite(a).all() for a in arrays))

    def add_node(self, handle: Handle, parent: Optional[int], *, _measured: Optional[tuple] = None) -> Node:
        coords, cv, x = _measured if _measured is not None else (None, None, None)
        if _measured is None:
            coords = frame_coords(self.engine, handle)
            cv, x = self._cv_x(coords)
        if parent is None and not self._finite(coords, cv, x):
            self.engine.release(handle)
            raise ValueError("non-finite CV or coordinates at a tree root; check the start/goal structure and cv_fn")
        node = Node(id=len(self.nodes), handle=handle, cv=cv, parent=parent, x=x,
                    coords=np.array(coords, dtype=float) if self.keep_coords else None)
        self._store(node)
        return node

    def _seed(self) -> int:
        return int(self.rng.integers(1, 2_147_483_647))

    def sample_target(self, goal_cv: Optional[np.ndarray]) -> np.ndarray:
        if goal_cv is not None and self.rng.random() < self.goal_bias:
            return np.asarray(goal_cv, dtype=float)
        return self.rng.uniform(self.lower, self.upper)

    def pick(self, goal_cv: Optional[np.ndarray] = None) -> tuple[Node, np.ndarray]:
        """Choose the node to extend and its CV target.

        * with probability ``partner_bias`` (two-tree searches): the target is the CV of a random node of the other
          tree, extended from this tree's nearest node;
        * ``target_mode="box"``: a uniform random target in the box, extended from the nearest node (the RRT move);
        * ``target_mode="local"``: for descriptors of many dimensions, where a box is mostly unreachable space.  Of
          ``density_candidates`` random nodes the one with the fewest neighbours within ``local_radius`` median
          extension steps is extended, towards a point at that radius in a random direction.
        """
        if self.other is not None and self.partner_bias > 0.0 and self.other.nodes and self.rng.random() < self.partner_bias:
            q = self.other.cvs()[int(self.rng.integers(len(self.other.nodes)))].copy()
            return self.nearest(q), q
        if self.target_mode == "local":
            cvs = self.cvs()
            step = float(np.median(self.cv_steps)) if self.cv_steps else 0.01 * float(np.linalg.norm(self.upper - self.lower))
            r = self.local_radius * step
            cand = self.rng.integers(len(self.nodes), size=min(len(self.nodes), self.density_candidates))
            counts = [int((np.linalg.norm(cvs - cvs[c], axis=1) < r).sum()) for c in cand]
            base = self.nodes[int(cand[int(np.argmin(counts))])]
            u = self.rng.standard_normal(base.cv.size)
            return base, base.cv + r * u / np.linalg.norm(u)
        q = self.sample_target(goal_cv)
        return self.nearest(q), q

    def nearest(self, q: np.ndarray) -> Node:
        d = np.linalg.norm(self.cvs() - np.asarray(q, dtype=float), axis=1)
        return self.nodes[int(d.argmin())]

    # -- expansion -----------------------------------------------------------
    def extend(self, node: Node, q_rand: np.ndarray) -> Optional[Node]:
        """Grow one new node from ``node`` toward ``q_rand`` via a swarm + runner.

        With ``min_node_dist`` > 0 a result that lands within that distance (join space) of an existing node of
        this tree is not stored; the existing node is returned instead.

        Returns ``None`` when the expansion produced no usable node because every swarm trial or the tau2 runner
        had a non-finite CV, join-space vector or coordinates.  Those are released and counted in ``n_diverged``
        (nothing non-finite is ever stored or enters the nearest-neighbour arrays); the force calls they cost
        are still counted.  After ``max_consecutive_diverged`` such expansions in a row a ``RuntimeError`` is
        raised (``None`` disables that), so a systematically broken engine or CV does not run silently to the budget.
        """
        q_rand = np.asarray(q_rand, dtype=float)
        seg_seeds = [self._seed() for _ in range(self.n_expand)]

        def worker(seg_seed, device):
            handle = self.engine.clone_anchor(node.handle)
            try:
                seg = self.engine.run_segment(
                    handle, self.tau1, randomize_velocities=True, seed=seg_seed, device=device
                )
            except BaseException:
                self.engine.release(handle)
                raise
            # Release the cloned-anchor input; the segment output (seg) is a new
            # handle. Without this every expansion leaks one clone (a scratch
            # restart file / engine-cache entry), filling scratch on long searches.
            if seg != handle:
                self.engine.release(handle)
            return seg

        trials = list(self.executor.map(worker, seg_seeds))
        live = list(trials)       # handles still owned here; each is released exactly once

        def drop(h):
            for k, g in enumerate(live):
                if g is h:                    # identity, not ==: handles may be arrays
                    del live[k]
                    self.engine.release(h)
                    return

        try:
            cvs = [self._cv(t) for t in trials]
            ok = [j for j, cv in enumerate(cvs) if np.isfinite(cv).all()]
            self.n_diverged += len(trials) - len(ok)
            for j, t in enumerate(trials):
                if j not in ok:
                    drop(t)
            self.calls += self.n_expand * self.tau1      # the swarm is spent whether or not anything survives
            if not ok:
                return self._diverged()
            metrics = np.array([-np.linalg.norm(cvs[j] - q_rand) for j in ok], dtype=float)
            chosen = trials[ok[softmax_select(metrics, self.sigma, self.rng)]]
            for j in ok:
                if trials[j] is not chosen:
                    drop(trials[j])

            self.calls += self.tau2                      # charged only once the runner really runs
            runner = self.engine.run_segment(
                chosen, self.tau2, randomize_velocities=False,
                seed=self._seed(), device=self.executor.devices[0],
            )
            if runner is not chosen:
                drop(chosen)
            else:
                live[:] = [g for g in live if g is not chosen]   # the runner is the chosen handle itself
        except BaseException:
            for h in list(live):
                drop(h)
            raise

        try:
            coords = frame_coords(self.engine, runner)
            cv, x = self._cv_x(coords)
        except BaseException:
            self.engine.release(runner)
            raise
        if not self._finite(coords, cv, x):
            self.n_diverged += 1
            self.engine.release(runner)
            return self._diverged()
        self._diverged_streak = 0

        if self.min_node_dist > 0.0:
            d = np.linalg.norm(self.xs() - x, axis=1)
            j = int(d.argmin())
            if d[j] < self.min_node_dist:
                self.engine.release(runner)
                self.steps.append(float(np.linalg.norm(x - node.x)))
                return self.nodes[j]
        new = self.add_node(runner, node.id, _measured=(coords, cv, x))
        self.steps.append(float(np.linalg.norm(new.x - node.x)))
        self.cv_steps.append(float(np.linalg.norm(new.cv - node.cv)))
        return new

    def _diverged(self) -> None:
        self._diverged_streak += 1
        n = self.max_consecutive_diverged
        if n is not None and self._diverged_streak >= n:
            raise RuntimeError(
                f"{self._diverged_streak} consecutive RRT expansions produced a non-finite CV, join-space vector or "
                f"coordinates ({self.n_diverged} trials/runners quarantined in total); the engine or cv_fn is "
                "diverging systematically.  Pass max_consecutive_diverged=None to keep going.")
        return None

    def connect(self, node: Node, q_target: np.ndarray, *, tol: float,
                max_steps: int = 25, patience: int = 1,
                stop: Optional[Callable[[Optional[Node]], bool]] = None) -> tuple["Node", bool]:
        """The RRT-Connect CONNECT operator: extend repeatedly toward ``q_target`` until it is reached, progress
        stalls, or ``stop(new_node)`` returns True (used by ``rrt_connect`` for the join test and the budget).
        ``stop`` is also called with ``None`` before each extension (a budget check) and so must accept ``None``.

        Each step continues from the **best** node so far (closest to the target), not from the last one, and the
        run ends after ``patience`` steps without a new best.  Thermal segments move away from the target about as
        often as towards it; continuing from a node that fell back, with patience 5, cost 2.6 times more force calls
        on the Mueller-Brown surface than patience 1 and gave no cooler path (72 420 against 28 178 calls).

        Returns ``(best_node, reached)``; ``reached`` is the CV-space test ``||cv - q_target|| <= tol``.
        """
        q_target = np.asarray(q_target, dtype=float)
        best = node
        d_best = float(np.linalg.norm(best.cv - q_target))
        stalled = 0
        for _ in range(max_steps):
            nxt = self.extend(best, q_target)
            if nxt is None:                      # diverged expansion: a stall, but the budget check still runs
                stalled += 1
                if stop is not None and stop(None):
                    return best, False
                if stalled >= patience:
                    break
                continue
            d_new = float(np.linalg.norm(nxt.cv - q_target))
            if d_new < d_best - 1e-9:
                best, d_best, stalled = nxt, d_new, 0
            else:
                stalled += 1
            if stop is not None and stop(nxt):
                return nxt, d_new <= tol
            if d_best <= tol:
                return best, True
            if stalled >= patience:
                break
        return best, False

    def path_to(self, node: Node) -> List[Node]:
        chain: List[Node] = []
        current: Optional[Node] = node
        while current is not None:
            chain.append(current)
            current = self.nodes[current.parent] if current.parent is not None else None
        chain.reverse()
        return chain

    # -- top-level driver ----------------------------------------------------
    def build(
        self,
        initial_handle: Handle,
        *,
        target_cv: Optional[Sequence[float]] = None,
        max_iter: int = 200,
        goal_tol: float = 0.3,
        max_calls: Optional[int] = None,
    ) -> RRTResult:
        goal = None if target_cv is None else np.asarray(target_cv, dtype=float)
        self.add_node(self.engine.clone_anchor(initial_handle), None)

        for _ in range(max_iter):
            if max_calls is not None and self.calls >= max_calls:
                break
            node, q = self.pick(goal)
            new = self.extend(node, q)
            if new is None:
                continue
            if goal is not None and np.linalg.norm(new.cv - goal) <= goal_tol:
                return RRTResult(True, self.path_to(new), len(self.nodes), new, calls=self.calls, n_diverged=self.n_diverged)

        if goal is not None:
            best = self.nodes[int(np.linalg.norm(self.cvs() - goal, axis=1).argmin())]
            return RRTResult(False, self.path_to(best), len(self.nodes), best, calls=self.calls, n_diverged=self.n_diverged)
        return RRTResult(False, [], len(self.nodes), None, calls=self.calls, n_diverged=self.n_diverged)


def rrt_connect(
    engine: Engine,
    cv_fn: Callable[[np.ndarray], np.ndarray],
    start_handle: Handle,
    goal_handle: Handle,
    *,
    lower: Sequence[float],
    upper: Sequence[float],
    tau1: int = 10,     # tau2 <= tau1 / 2; see suggest_tau1 for tau1
    tau2: int = 5,
    n_expand: int = 2,
    sigma: float = 0.05,
    executor: Optional[ParallelExecutor] = None,
    seed: int = 0,
    max_calls: Optional[int] = 300_000,
    max_iter: Optional[int] = None,
    x_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    connect_tol: Optional[float] = None,
    energy_fn: Optional[Callable[[np.ndarray], float]] = None,
    join_barrier: float = 2.0,
    n_interp: int = 9,
    interp_fn: Optional[Callable] = None,
    join_candidates: int = 3,
    connect_max_steps: int = 25,
    connect_patience: int = 1,
    min_node_dist: float = 0.0,
    tol_samples: int = 20,
    target_mode: str = "box",
    partner_bias: float = 0.0,
    local_radius: float = 3.0,
    max_consecutive_diverged: Optional[int] = 10,
) -> RRTResult:
    """Bidirectional RRT-Connect between two configurations.

    Each iteration one tree makes an *explore* move (random CV target, nearest node, one extension) and the other
    runs a short CONNECT toward the new node (``connect_max_steps=0`` switches CONNECT off; explore moves alone were
    the cheapest and the most robust mode in the stress test).  Every new node is tested for a join against the
    whole other tree.

    A **join** needs the two nodes within ``connect_tol`` in *join space*: ``x_fn(coords)``, a vector of the full
    configuration (for a molecule :func:`pair_distances`, so that the distance is a dRMSD).  Without ``x_fn`` the
    join is tested in the CV, which joins trees across ridges whenever the CV does not resolve the gap; a warning
    says so.  ``connect_tol=None`` measures the tolerance as the median displacement of the first ``tol_samples``
    extensions; no join is accepted before that, and the nodes stored until then are tested once it is known (as are
    the two roots when ``connect_tol`` is given).  With ``energy_fn(coords)`` the energy on the line between the two
    structures, without a periodic box (``interp_fn``, default linear; :func:`kabsch_line` for molecules; ``n_interp`` energies, counted as
    force calls) must not rise more than ``join_barrier`` above the higher end; refused pairs are remembered.

    ``target_mode`` and ``partner_bias`` choose how explore targets are drawn (:meth:`RRT.pick`).  With a
    10-D descriptor and 2 trials no target rule worked on F- + NH2Cl / PM6 (2 joins in 160 runs); 12 trials joined in
    10 of 10 but 20 kcal/mol and more above the saddle.  Keep ``cv_fn`` to a few slow coordinates.

    Expansions whose swarm or runner is non-finite are quarantined and counted in ``RRTResult.n_diverged``;
    ``max_consecutive_diverged`` such expansions in a row raise ``RuntimeError`` (``None`` never raises).  A
    non-finite CV or coordinates at either root raises ``ValueError``.

    The search stops at ``max_calls`` force calls (and at ``max_iter`` iterations if given).  ``join_barrier`` is
    in the units of ``energy_fn``.  Returns the joined start -> goal path with the join described in the result.
    """
    if max_calls is None and max_iter is None:
        raise ValueError("rrt_connect needs a limit: give max_calls or max_iter")
    if x_fn is None:
        warnings.warn(
            "rrt_connect: no x_fn given, so the join is tested in the collective variable. Two trees can then be "
            "joined across a barrier that the CV does not resolve. Pass x_fn (e.g. pathgennie.search.rrt.pair_distances).",
            RuntimeWarning, stacklevel=2,
        )
    ss = np.random.SeedSequence(seed).spawn(2)
    kw = dict(lower=lower, upper=upper, tau1=tau1, tau2=tau2, n_expand=n_expand, sigma=sigma, goal_bias=0.0,
              executor=executor, x_fn=x_fn, min_node_dist=min_node_dist, keep_coords=energy_fn is not None,
              target_mode=target_mode, partner_bias=partner_bias, local_radius=local_radius,
              max_consecutive_diverged=max_consecutive_diverged)
    tree_a = RRT(engine, cv_fn, seed=ss[0], **kw)
    tree_b = RRT(engine, cv_fn, seed=ss[1], **kw)
    tree_a.other, tree_b.other = tree_b, tree_a
    root_a = tree_a.add_node(engine.clone_anchor(start_handle), None)
    try:
        tree_b.add_node(engine.clone_anchor(goal_handle), None)
    except ValueError:
        engine.release(root_a.handle)   # the start root is already owned by tree_a; don't leak it
        raise

    state = dict(tol=connect_tol, extra=0, rejected=set(), found=None)

    def calls() -> int:
        return tree_a.calls + tree_b.calls + state["extra"]

    def tolerance() -> Optional[float]:
        if state["tol"] is None:
            steps = tree_a.steps + tree_b.steps
            if len(steps) >= tol_samples:
                state["tol"] = float(np.median(steps))
        return state["tol"]

    def try_join(tree: RRT, new: Node) -> bool:
        """Test ``new`` (a node of ``tree``) against the other tree; on success store the pair in state['found']."""
        tol = tolerance()
        other = tree.other
        if tol is None or new.id >= len(tree.nodes) or tree.dmin[new.id] > tol:
            return False
        d = np.linalg.norm(other.xs() - new.x, axis=1)
        for j in np.argsort(d)[:max(1, int(join_candidates))]:
            if d[j] > tol:
                break
            key = (new.id, int(j)) if tree is tree_a else (int(j), new.id)      # (node of a, node of b)
            if key in state["rejected"]:
                continue
            barrier = None
            if energy_fn is not None:
                barrier = line_barrier(energy_fn, new.coords, other.nodes[int(j)].coords, n_interp=n_interp, interp_fn=interp_fn)
                state["extra"] += int(n_interp)
                if barrier > join_barrier:
                    state["rejected"].add(key)
                    continue
            state["found"] = (tree, new, other.nodes[int(j)], float(d[j]), barrier)
            return True
        return False

    def result(success: bool) -> RRTResult:
        base = dict(tree_size=len(tree_a.nodes) + len(tree_b.nodes), calls=calls(), connect_tol=state["tol"],
                    rejected_joins=len(state["rejected"]), n_diverged=tree_a.n_diverged + tree_b.n_diverged, trees=[tree_a.nodes, tree_b.nodes])
        if not success:
            return RRTResult(False, [], **base)
        tree, new, hit, gap, barrier = state["found"]
        na, nb = (new, hit) if tree is tree_a else (hit, new)
        path_a, path_b = tree_a.path_to(na), tree_b.path_to(nb)
        return RRTResult(True, path_a + list(reversed(path_b)), goal_node=new, join_index=len(path_a) - 1,
                         join_gap=gap, join_barrier=barrier, **base)

    def spent() -> bool:
        return max_calls is not None and calls() >= max_calls

    def scan_existing() -> bool:
        """Test every stored node once: the roots, and the nodes stored before the tolerance was known."""
        state["scanned"] = True
        for tree in (tree_a, tree_b):
            for node in list(tree.nodes):
                if try_join(tree, node):
                    return True
        return False

    if state["tol"] is not None and scan_existing():
        return result(True)

    a, b = tree_a, tree_b
    it = 0
    while not spent() and (max_iter is None or it < max_iter):
        it += 1
        node, q = a.pick()
        a_new = a.extend(node, q)
        if a_new is not None:
            if try_join(a, a_new):
                return result(True)
            if not state.get("scanned") and tolerance() is not None and scan_existing():
                return result(True)

        # A short CONNECT of the other tree toward the new node: from the best node, patience 1 by default.
        if a_new is not None and connect_max_steps > 0 and not spent():
            b.connect(b.nearest(a_new.cv), a_new.cv, tol=0.0, max_steps=connect_max_steps, patience=connect_patience,
                      stop=lambda n: (n is not None and try_join(b, n)) or spent())
            if state["found"] is not None:
                return result(True)

        a, b = b, a

    return result(False)
