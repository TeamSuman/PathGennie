"""Ensemble path refiners: a PyTorch network and a dependency-free NumPy twin.

torch is optional (``[ml]`` extra) and cannot always share a process with
PLUMED + libtorch, so it is imported lazily and only by
:class:`EnsemblePathRefinerFast` when it is actually constructed. Importing this
module never imports torch. Use :func:`make_ensemble_refiner` with
``backend="auto"|"numpy"|"torch"`` to pick one; ``"auto"`` tries ``import torch``
(any exception -> fallback) and uses :class:`EnsemblePathRefinerNumpy` otherwise.
If torch would crash the whole process rather than raise (PLUMED + libtorch),
``"auto"`` cannot protect you: set ``nn_backend="numpy"`` so torch is never imported.
"""

import functools

import numpy as np

BACKENDS = ("auto", "numpy", "torch")


def torch_available() -> bool:
    """True if ``import torch`` succeeds (any exception counts as unavailable).

    A real import is attempted rather than ``find_spec``: a torch that is
    installed but broken (missing CUDA/shared libraries, ABI clashes) raises on
    import and must make ``backend="auto"`` fall back to NumPy. Note that a
    native crash (segfault/abort, as can happen with PLUMED + libtorch in one
    process) cannot be caught from Python; in that situation select
    ``nn_backend="numpy"`` explicitly so torch is never imported.
    """
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001 - broken installs raise many exception types
        return False
    return True


def resolve_backend(backend="auto") -> str:
    """Map ``"auto"|"numpy"|"torch"`` to ``"numpy"`` or ``"torch"``.

    ``"numpy"`` never imports torch (the escape hatch when torch would crash the
    process, e.g. PLUMED + libtorch).
    """
    backend = str(backend).lower()
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "auto":
        return "torch" if torch_available() else "numpy"
    if backend == "torch" and not torch_available():
        raise ImportError("backend='torch' requested but torch is not importable; "
                          "use backend='numpy' or 'auto'.")
    return backend


def make_ensemble_refiner(backend="auto", hidden_dim=64, device=None, seed=0):
    """Build a refiner for the requested backend (``device`` is torch-only,
    ``seed`` seeds the NumPy backend's initialisation and batch shuffling)."""
    if resolve_backend(backend) == "torch":
        return EnsemblePathRefinerFast(hidden_dim=hidden_dim, device=device)
    return EnsemblePathRefinerNumpy(hidden_dim=hidden_dim, seed=seed)


@functools.lru_cache(maxsize=None)
def _torch_pathnet_cls():
    """Build the ``_PathNet`` module class once (torch imported on first use)."""
    import torch
    import torch.nn as nn

    class _PathNet(nn.Module):
        def __init__(self, dim, start, end, hidden):
            super().__init__()

            self.register_buffer("start", torch.tensor(start.reshape(-1), dtype=torch.float32))
            self.register_buffer("end",   torch.tensor(end.reshape(-1),   dtype=torch.float32))

            self.net = nn.Sequential(
                nn.Linear(1, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, dim),
            )

        def forward(self, t):
            base = (1.0 - t) * self.start + t * self.end
            return base + t * (1.0 - t) * self.net(t)

    # Make instances picklable: pickle resolves ``<module>._PathNet``, served by
    # the module-level __getattr__ below.
    _PathNet.__module__ = __name__
    _PathNet.__qualname__ = "_PathNet"
    return _PathNet


def __getattr__(name):  # PEP 562: lazy, torch-free module import
    if name == "_PathNet":
        return _torch_pathnet_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _prepare_ensemble(trajectories, start, end, samples_per_traj, consensus_mode):
    """Shared by both backends: endpoints, arc-length-aligned consensus and weights."""
    avg_start = start if start is not None else np.mean([t[0] for t in trajectories], axis=0)
    avg_end   = end   if end   is not None else np.mean([t[-1] for t in trajectories], axis=0)

    # Flat configurations of all trajectories, for mapping to nearest physical frames
    all_configs = np.concatenate([t.reshape(t.shape[0], -1) for t in trajectories], axis=0)

    aligned_paths = []
    s_target = None
    for traj in trajectories:
        flat = traj.reshape(traj.shape[0], -1)
        x_resampled, y_resampled = EnsemblePathRefinerFast._resample_uniform_s(flat, samples_per_traj)
        if s_target is None:
            s_target = x_resampled
        aligned_paths.append(y_resampled)
    aligned_paths = np.stack(aligned_paths, axis=0)

    if consensus_mode == "mean":
        consensus = np.mean(aligned_paths, axis=0)
    elif consensus_mode == "median":
        consensus = np.median(aligned_paths, axis=0)
    else:
        raise ValueError("consensus_mode must be 'mean' or 'median'.")

    spread = np.mean(np.linalg.norm(aligned_paths - consensus[None, :, :], axis=2), axis=0)
    point_weights = 1.0 / (spread + 1e-3)
    point_weights = point_weights / np.mean(point_weights)
    return avg_start, avg_end, s_target, consensus, point_weights, all_configs


def _reparametrize(raw, n_points):
    """Arc-length resample of a dense curve ``raw`` (M, D) to ``n_points``."""
    seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    s /= s[-1]
    s_u = np.linspace(0.0, 1.0, n_points)
    return np.vstack([np.interp(s_u, s, raw[:, d]) for d in range(raw.shape[1])]).T


def _project_to_real(out, all_configs):
    if all_configs is None:
        return out
    return np.vstack([all_configs[np.argmin(np.linalg.norm(all_configs - node, axis=1))]
                      for node in out])


class EnsemblePathRefinerFast:
    """
    Learn a smooth representative path from an ensemble of smooth trajectories.
    (PyTorch backend; torch is imported on construction, not at module import.)
    """

    def __init__(self, hidden_dim=64, device=None):
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_dim = hidden_dim
        self.model = None
        self.input_shape = None  # (N_atoms, 3)

    # --------------------------------------------------
    # Utilities
    # --------------------------------------------------

    @staticmethod
    def _arc_length(flat_path):
        seg = np.linalg.norm(np.diff(flat_path, axis=0), axis=1)
        s = np.concatenate(([0.0], np.cumsum(seg)))
        return s / (s[-1] + 1e-12)

    @staticmethod
    def _resample_uniform_s(flat_path, n):
        s = EnsemblePathRefinerFast._arc_length(flat_path)
        s_target = np.linspace(0.0, 1.0, n)

        # Remove duplicate arc-length entries so interpolation stays well-defined
        s_unique, unique_idx = np.unique(s, return_index=True)
        flat_unique = flat_path[unique_idx]

        if len(s_unique) == 1:
            return s_target[:, None], np.repeat(flat_unique, n, axis=0)

        out = np.vstack([
            np.interp(s_target, s_unique, flat_unique[:, d])
            for d in range(flat_unique.shape[1])
        ]).T
        return s_target[:, None], out

    # --------------------------------------------------
    # Training
    # --------------------------------------------------
    def fit(
        self,
        trajectories,
        epochs=2000,
        lr=1e-3,
        batch_size=1024,
        samples_per_traj=100,
        start=None,
        end=None,
        patience=100,
        smoothness_weight=1e-2,
        smoothness_points=256,
        consensus_mode="median",
        verbosity=1,
    ):
        """
        trajectories: list of (T_i, N, 3) numpy arrays
        """
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        (avg_start, avg_end, s_target, consensus, point_weights,
         self.all_configs_) = _prepare_ensemble(trajectories, start, end,
                                                samples_per_traj, consensus_mode)
        self.input_shape = avg_start.shape
        dim = avg_start.size

        X = torch.from_numpy(s_target).float()
        Y = torch.from_numpy(consensus).float()
        W = torch.from_numpy(point_weights[:, None]).float()

        dataset = TensorDataset(X, Y, W)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True)

        # --------------------------------------------------
        # Model
        # --------------------------------------------------
        self.model = self._PathNet(dim, avg_start, avg_end, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        smooth_grid = torch.linspace(0.0, 1.0, smoothness_points, device=self.device).view(-1, 1)

        # --------------------------------------------------
        # Training loop
        # --------------------------------------------------
        best = np.inf
        stall = 0

        for epoch in range(epochs):
            loss_acc = 0.0
            data_acc = 0.0
            smooth_acc = 0.0
            self.model.train()

            for xb, yb, wb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                wb = wb.to(self.device)

                pred = self.model(xb)
                data_loss = torch.mean(wb * (pred - yb) ** 2)

                smooth_path = self.model(smooth_grid)
                second_diff = smooth_path[:-2] - 2.0 * smooth_path[1:-1] + smooth_path[2:]
                smooth_loss = torch.mean(second_diff ** 2)

                loss = data_loss + smoothness_weight * smooth_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                loss_acc += loss.item()
                data_acc += data_loss.item()
                smooth_acc += smooth_loss.item()

            loss_acc /= len(loader)
            data_acc /= len(loader)
            smooth_acc /= len(loader)

            if verbosity and epoch % 200 == 0:
                print(
                    f"Epoch {epoch:5d} | "
                    f"Loss {loss_acc:.3e} | "
                    f"Data {data_acc:.3e} | "
                    f"Smooth {smooth_acc:.3e}"
                )

            # early stopping
            if loss_acc < best - 1e-6:
                best = loss_acc
                stall = 0
            else:
                stall += 1
                if stall > patience:
                    if verbosity:
                        print(f"Early stopping at epoch {epoch}")
                    break

        return self

    # --------------------------------------------------
    # Generate representative path
    # --------------------------------------------------
    def transform(self, n_points=100, oversample=5, project_to_real=False):
        import torch
        self.model.eval()

        M = n_points * oversample
        t = torch.linspace(0.0, 1.0, M, device=self.device).view(-1, 1)

        with torch.no_grad():
            raw = self.model(t).cpu().numpy()

        out = _reparametrize(raw, n_points)
        if project_to_real:
            out = _project_to_real(out, getattr(self, "all_configs_", None))

        return out.reshape(n_points, *self.input_shape)

    # --------------------------------------------------
    # Network (built lazily so the class body needs no torch)
    # --------------------------------------------------
    @staticmethod
    def _PathNet(dim, start, end, hidden):
        return _torch_pathnet_cls()(dim, start, end, hidden)


# ----------------------------------------------------------------------
# NumPy backend (no torch)
# ----------------------------------------------------------------------

def _sigmoid(x):
    """Overflow-free logistic function (never exponentiates a positive number)."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0, e) / (1.0 + e)


def _silu(x):
    return x * _sigmoid(x)


def _silu_grad(x):
    sg = _sigmoid(x)
    return sg * (1.0 + x * (1.0 - sg))


class EnsemblePathRefinerNumpy:
    """NumPy implementation of :class:`EnsemblePathRefinerFast` (same model/loss).

    ``x(t) = (1-t) start + t end + t (1-t) MLP(t)`` with a 1-H-H-D SiLU MLP, trained
    with Adam on ``mean(w (x(t)-consensus)^2) + smoothness_weight * mean(second_diff^2)``
    and the same early stopping. Gradients are written out by hand. It needs only
    NumPy, so it runs where torch is absent or cannot be loaded (e.g. next to
    PLUMED + libtorch). Weights are initialised like ``torch.nn.Linear`` (uniform
    ``+-1/sqrt(fan_in)``) from ``seed``; ``device`` is accepted and ignored.
    """

    def __init__(self, hidden_dim=64, device=None, seed=0):
        self.hidden_dim = hidden_dim
        self.device = "cpu"
        self.seed = seed
        self.model = None
        self.input_shape = None

    # -- network -------------------------------------------------------
    def _init_params(self, dim):
        rng = np.random.default_rng(self.seed)
        h = self.hidden_dim

        def lin(fan_in, fan_out):
            k = 1.0 / np.sqrt(fan_in)
            return rng.uniform(-k, k, (fan_in, fan_out)), rng.uniform(-k, k, fan_out)

        W1, b1 = lin(1, h)
        W2, b2 = lin(h, h)
        W3, b3 = lin(h, dim)
        return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}

    def _forward(self, t, cache=False):
        P = self.model
        z1 = t @ P["W1"] + P["b1"]
        a1 = _silu(z1)
        z2 = a1 @ P["W2"] + P["b2"]
        a2 = _silu(z2)
        g = a2 @ P["W3"] + P["b3"]
        gate = t * (1.0 - t)
        out = (1.0 - t) * self._start + t * self._end + gate * g
        if cache:
            return out, (t, z1, a1, z2, a2, gate)
        return out

    def _backward(self, cache, d_out):
        """Gradients of a scalar loss given dLoss/d(out)."""
        P = self.model
        t, z1, a1, z2, a2, gate = cache
        dg = d_out * gate
        grads = {"W3": a2.T @ dg, "b3": dg.sum(0)}
        da2 = dg @ P["W3"].T
        dz2 = da2 * _silu_grad(z2)
        grads["W2"], grads["b2"] = a1.T @ dz2, dz2.sum(0)
        da1 = dz2 @ P["W2"].T
        dz1 = da1 * _silu_grad(z1)
        grads["W1"], grads["b1"] = t.T @ dz1, dz1.sum(0)
        return grads

    # -- training ------------------------------------------------------
    def fit(self, trajectories, epochs=2000, lr=1e-3, batch_size=1024, samples_per_traj=100,
            start=None, end=None, patience=100, smoothness_weight=1e-2,
            smoothness_points=256, consensus_mode="median", verbosity=1):
        """Same arguments as :meth:`EnsemblePathRefinerFast.fit`."""
        (avg_start, avg_end, X, Y, W1d, self.all_configs_) = _prepare_ensemble(
            trajectories, start, end, samples_per_traj, consensus_mode)
        W = W1d[:, None]
        self.input_shape = avg_start.shape
        dim = avg_start.size
        self._start = np.asarray(avg_start, dtype=float).reshape(-1)
        self._end = np.asarray(avg_end, dtype=float).reshape(-1)
        self.model = self._init_params(dim)

        grid = np.linspace(0.0, 1.0, smoothness_points).reshape(-1, 1)
        n_smooth = (smoothness_points - 2) * dim
        m = {k: np.zeros_like(v) for k, v in self.model.items()}
        v = {k: np.zeros_like(x) for k, x in self.model.items()}
        b1c, b2c, eps, step = 0.9, 0.999, 1e-8, 0
        shuffler = np.random.default_rng(self.seed + 1)
        best, stall, n = np.inf, 0, len(X)

        for epoch in range(epochs):
            order = shuffler.permutation(n)
            loss_acc, n_batches = 0.0, 0
            for lo in range(0, n, batch_size):
                idx = order[lo:lo + batch_size]
                xb, yb, wb = X[idx], Y[idx], W[idx]
                pred, c1 = self._forward(xb, cache=True)
                diff = pred - yb
                data_loss = np.mean(wb * diff ** 2)
                d_pred = 2.0 * wb * diff / diff.size

                sp, c2 = self._forward(grid, cache=True)
                sd = sp[:-2] - 2.0 * sp[1:-1] + sp[2:]
                smooth_loss = np.mean(sd ** 2)
                dsd = smoothness_weight * 2.0 * sd / n_smooth
                d_sp = np.zeros_like(sp)
                d_sp[:-2] += dsd
                d_sp[1:-1] -= 2.0 * dsd
                d_sp[2:] += dsd

                g1, g2 = self._backward(c1, d_pred), self._backward(c2, d_sp)
                step += 1
                for k in self.model:
                    g = g1[k] + g2[k]
                    m[k] = b1c * m[k] + (1 - b1c) * g
                    v[k] = b2c * v[k] + (1 - b2c) * g * g
                    mh, vh = m[k] / (1 - b1c ** step), v[k] / (1 - b2c ** step)
                    self.model[k] = self.model[k] - lr * mh / (np.sqrt(vh) + eps)
                loss_acc += data_loss + smoothness_weight * smooth_loss
                n_batches += 1
            loss_acc /= n_batches

            if verbosity and epoch % 200 == 0:
                print(f"Epoch {epoch:5d} | Loss {loss_acc:.3e}")
            if loss_acc < best - 1e-6:
                best, stall = loss_acc, 0
            else:
                stall += 1
                if stall > patience:
                    if verbosity:
                        print(f"Early stopping at epoch {epoch}")
                    break
        return self

    def transform(self, n_points=100, oversample=5, project_to_real=False):
        t = np.linspace(0.0, 1.0, n_points * oversample).reshape(-1, 1)
        out = _reparametrize(self._forward(t), n_points)
        if project_to_real:
            out = _project_to_real(out, getattr(self, "all_configs_", None))
        return out.reshape(n_points, *self.input_shape)
