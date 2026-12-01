"""Anomaly descriptors (cardiomag.sim.anomaly) and the replay used to annotate older inverse datasets."""
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from cardiomag import paths
from cardiomag.sim.anomaly import describe
from cardiomag.sim.scenarios import Activation


def _sim(kind="whole", group="healthy", n=50):
    rng = np.random.default_rng(0)
    pts = rng.normal(0, 0.03, (n, 3))
    vent = np.zeros(n, bool); vent[: n // 2] = True
    h = SimpleNamespace(kind=kind, group=group, points=pts, n_nodes=n, sites={"AVN": np.array([30, 31])},
                        connections=[dict(name="BB", la=np.array([40]), ra=np.array([41]))])
    at = np.where(vent, 120.0 + np.arange(n), np.arange(n, dtype=float))
    sim = SimpleNamespace(h=h, vent=vent, lv_sites=[(np.array([1, 2, 3]), 0.0)], rv_site=(np.array([4, 5]), 8.6))
    return sim, at


def _act(at, label, **params):
    a = Activation(at_ms=at, sigma_scale=np.ones(1), label=label, params=params)
    a.rt_ms = at + 300.0
    return a


def test_healthy_beat_has_no_anomaly():
    sim, at = _sim()
    assert describe(sim, _act(at, "normal")) is None


def test_scar_is_a_sphere_in_mm_acting_in_the_qrs():
    sim, at = _sim()
    d = describe(sim, _act(at, "scar", centre_m=[0.01, -0.02, 0.03], radius_m=0.018))
    assert d["kind"] == "sphere" and d["centre_mm"] == [10.0, -20.0, 30.0] and d["radius_mm"] == 18.0
    vent = sim.vent
    assert d["window"] == "QRS" and d["window_ms"] == [at[vent].min(), at[vent].max()]


def test_sites_and_windows_per_class():
    sim, at = _sim()
    h = sim.h
    d = describe(sim, _act(at, "lbbb"))
    assert np.allclose(d["centre_mm"], h.points[[1, 2, 3]].mean(0) * 1e3, atol=0.01)
    d = describe(sim, _act(at, "rbbb"))
    assert np.allclose(d["centre_mm"], h.points[[4, 5]].mean(0) * 1e3, atol=0.01)
    d = describe(sim, _act(at, "av_block", av_delay=200.0))
    assert d["window"] == "PR" and np.allclose(d["centre_mm"], h.points[[30, 31]].mean(0) * 1e3, atol=0.01)
    atr = ~sim.vent
    assert d["window_ms"] == [at[atr].max(), at[sim.vent].min()]          # P end -> QRS onset
    d = describe(sim, _act(at, "ectopic_atrial", focus_m=[0.0, 0.01, 0.0], focus_side="LA"))
    assert d["kind"] == "point" and d["centre_mm"] == [0.0, 10.0, 0.0] and d["window_ms"][0] == at[atr].min()
    d = describe(sim, _act(at, "long_qt", apd_v=380.0))
    assert d["kind"] == "region" and d["window"] == "T" and d["window_ms"][1] == (at + 300.0)[sim.vent].max()
    d = describe(sim, _act(at, "ia_block"))
    assert d["kind"] == "point" and len(d["points_mm"]) == 1


def test_heart_failure_anatomy_is_structural():
    sim, at = _sim(group="heart_failure")
    d = describe(sim, _act(at, "normal"))
    assert d["kind"] == "anatomy" and d["centre_mm"] is None


def test_phase_override():
    sim, at = _sim()
    ph = dict(p_on=0.0, p_end=90.0, qrs_on=150.0, qrs_end=240.0, t_end=500.0)
    assert describe(sim, _act(at, "av_block"), phase=ph)["window_ms"] == [90.0, 150.0]
    assert describe(sim, _act(at, "long_qt"), phase=ph)["window_ms"] == [240.0, 500.0]


@pytest.mark.skipif(not (paths.STROCCHI_HEALTHY / "01.vtk").exists(), reason="needs the Strocchi healthy meshes")
def test_replay_with_a_noop_solver_reproduces_the_random_draws():
    """inverse.export_viewer._replay relies on this: sample() draws the same numbers whatever the solver returns."""
    from cardiomag.sim import whole_heart as wh

    class _NoSolve:
        def __init__(self, n):
            self.n = n

        def solve(self, *a, **k):
            return np.zeros(self.n)

    h = wh.load_whole_heart("healthy", "01")
    real = wh.WholeHeartSimulator(h)
    with mock.patch.object(wh, "make_solver", lambda pts, *a, **k: _NoSolve(len(pts))):
        fake = wh.WholeHeartSimulator(h)
    r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
    a1, a2 = real.sample("scar", r1), fake.sample("scar", r2)
    assert a1.params["centre_m"] == a2.params["centre_m"] and a1.params["radius_m"] == a2.params["radius_m"]
    assert r1.random() == r2.random()                                          # same number of draws
    d = describe(real, a1)
    dead = ~np.isfinite(a1.at_ms)                                              # scar nodes never activate
    dist = np.linalg.norm(h.points[dead] * 1e3 - np.array(d["centre_mm"]), axis=1)
    assert dead.any() and dist.max() <= d["radius_mm"] + 0.5
