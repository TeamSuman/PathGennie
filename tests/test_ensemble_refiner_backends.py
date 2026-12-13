"""PG-004: torch is optional for path refinement; a NumPy backend replaces it."""

import subprocess
import sys

import numpy as np
import pytest

from pathrefinement import ensemblerefiner as er


def _ensemble(seed=0, n=5, T=30):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, T)
    base = np.stack([t, 0.5 * np.sin(3 * t)], axis=1)
    return [(base + 0.02 * rng.normal(size=base.shape))[:, None, :] for _ in range(n)], base


def _fit(refiner, trajs, **kw):
    refiner.fit(trajs, epochs=1500, lr=5e-3, patience=2000, start=trajs[0][:1][0],
                end=trajs[0][-1:][0], verbosity=0, **kw)
    return refiner.transform(n_points=20)[:, 0, :]


def test_importing_pathrefinement_does_not_import_torch():
    code = ("import sys, pathrefinement, pathrefinement.ensemblerefiner as e, "
            "pathrefinement.pathcv, pathrefinement.principal_curve; "
            "e.EnsemblePathRefinerNumpy; assert 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_numpy_backend_recovers_consensus_path():
    trajs, base = _ensemble()
    out = _fit(er.EnsemblePathRefinerNumpy(hidden_dim=32), trajs)
    assert out.shape == (20, 2)
    np.testing.assert_allclose(out[0], trajs[0][0, 0])
    np.testing.assert_allclose(out[-1], trajs[0][-1, 0])
    ref = np.stack([np.linspace(0, 1, 20), 0.5 * np.sin(3 * np.linspace(0, 1, 20))], axis=1)
    assert np.max(np.abs(out - ref)) < 0.1


def test_numpy_backend_gradients_match_finite_differences():
    r = er.EnsemblePathRefinerNumpy(hidden_dim=8)
    r._start, r._end = np.zeros(2), np.ones(2)
    r.model = r._init_params(2)
    rng = np.random.default_rng(1)
    t, y = rng.uniform(size=(6, 1)), rng.normal(size=(6, 2))
    out, cache = r._forward(t, cache=True)
    grads = r._backward(cache, out - y)
    for key in ("W1", "b2", "W3"):
        p = r.model[key]
        idx = (0,) * p.ndim
        old = p[idx]
        vals = []
        for d in (1e-6, -1e-6):
            p[idx] = old + d
            vals.append(0.5 * np.sum((r._forward(t) - y) ** 2))
        p[idx] = old
        assert (vals[0] - vals[1]) / 2e-6 == pytest.approx(grads[key][idx], rel=1e-5, abs=1e-8)


def test_backend_selection(monkeypatch):
    assert er.resolve_backend("numpy") == "numpy"
    with pytest.raises(ValueError):
        er.resolve_backend("jax")
    monkeypatch.setattr(er, "torch_available", lambda: False)
    assert er.resolve_backend("auto") == "numpy"
    with pytest.raises(ImportError):
        er.resolve_backend("torch")
    assert isinstance(er.make_ensemble_refiner("auto"), er.EnsemblePathRefinerNumpy)


def test_numpy_and_torch_backends_agree():
    pytest.importorskip("torch")
    trajs, _ = _ensemble()
    a = _fit(er.make_ensemble_refiner("numpy", hidden_dim=32), trajs)
    b = _fit(er.make_ensemble_refiner("torch", hidden_dim=32, device="cpu"), trajs)
    assert np.max(np.abs(a - b)) < 0.02  # measured ~3e-3


def test_path_refiner_runs_with_numpy_backend():
    from pathrefinement.refiner import PathRefinementConfig, PathRefiner

    init = np.stack([np.linspace(0, 1, 8), np.zeros(8)], axis=1)

    def sampler(path_cv, start_pt, seed):
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 1, 15)
        return np.stack([t, 0.1 * np.sin(np.pi * t)], axis=1) + 0.005 * rng.normal(size=(15, 2))

    cfg = PathRefinementConfig(n_iterations=1, n_trajectories=3, nn_epochs=200,
                               nn_hidden_dim=16, nn_backend="numpy", verbosity=0)
    res = PathRefiner(potential=None, config=cfg, sampler=sampler).refine(init)
    assert res.refined_path.shape == init.shape
    assert np.all(np.isfinite(res.refined_path))


def test_auto_falls_back_when_torch_import_raises(monkeypatch):
    # A torch that is installed but broken raises on import (not ImportError only).
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch -> ImportError
    assert er.resolve_backend("auto") == "numpy"
    monkeypatch.delitem(sys.modules, "torch")

    import builtins
    real = builtins.__import__

    def boom(name, *a, **k):
        if name == "torch":
            raise OSError("libtorch_cuda.so: cannot open shared object file")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", boom)
    assert er.resolve_backend("auto") == "numpy"
    with pytest.raises(ImportError):
        er.resolve_backend("torch")


def test_numpy_sigmoid_is_overflow_free():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = er._sigmoid(np.array([-1e4, -50.0, 0.0, 50.0, 1e4]))
        er._silu(np.array([-1e4, 1e4]))
        er._silu_grad(np.array([-1e4, 1e4]))
    np.testing.assert_allclose(out, [0.0, 1 / (1 + np.exp(50)), 0.5, 1 / (1 + np.exp(-50)), 1.0], atol=1e-15)


def test_factory_passes_seed_to_numpy_backend():
    assert er.make_ensemble_refiner("numpy", seed=7).seed == 7


def test_torch_pathnet_cached_and_picklable():
    pytest.importorskip("torch")
    import pickle
    assert er._torch_pathnet_cls() is er._torch_pathnet_cls()
    net = er.EnsemblePathRefinerFast._PathNet(dim=2, start=np.zeros(2), end=np.ones(2), hidden=4)
    assert type(net).__qualname__ == "_PathNet" and type(net).__module__ == er.__name__
    clone = pickle.loads(pickle.dumps(net))
    assert type(clone) is type(net)
