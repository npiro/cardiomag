import numpy as np

from cardiomag.physics import leadfield as lf
from cardiomag.physics.sensors import SensorArray, ptb49_layout, kiel36_layout
from cardiomag.io.hearts import HalfSpaceSkin
from cardiomag.sim.eikonal import EdgeGraph, make_solver, vm_from_at
from cardiomag.sim.fim import TetEikonal


def _cube_mesh(n=10, L=0.02):
    """Structured tetrahedral mesh of a cube (6 tets per cell), metres."""
    g = np.linspace(0, L, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = [idx(i + a, j + b, k + d) for a in (0, 1) for b in (0, 1) for d in (0, 1)]
                for t in ([0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]):
                    tets.append([c[q] for q in t])
    return pts, np.array(tets)


def test_leadfield_matches_direct_biot_savart():
    pts, tets = _cube_mesh(4)
    rng = np.random.default_rng(0)
    vm = rng.normal(size=pts.shape[0])
    fib = np.tile([1.0, 0, 0], (tets.shape[0], 1))
    sig = lf.conductivity_tensors(fib, np.zeros(tets.shape[0], int), {0: "X"}, {"X": (0.6, 0.3)}, k_cal=1.0)
    sensors = np.array([[0.01, 0.01, 0.08], [0.05, -0.02, 0.06]])
    normals = np.array([[0, 0, 1.0], [0.6, 0, 0.8]])
    W = lf.node_leadfield(pts, tets, sig, sensors, normals, chunk=37)
    cen, a = lf.element_dipole_operator(pts, tets, sig)
    m = np.einsum("eki,ek->ei", a, vm[tets])
    for s in range(2):
        R = sensors[s] - cen
        # assembly check against a direct sum of the exact half-space kernel (any sensor orientation)
        direct = (lf.dipole_kernel(R, normals[s]) * m).sum()
        assert np.isclose(W[s] @ vm, direct, rtol=1e-9, atol=1e-30)
        if normals[s][2] == 1.0:    # normal component = primary Biot-Savart
            B = 1e-7 * (np.cross(m, R) / np.linalg.norm(R, axis=1)[:, None] ** 3).sum(0)
            assert np.isclose(W[s] @ vm, B[2], rtol=1e-9, atol=1e-30)


def test_uniform_gradient_gives_expected_dipole():
    pts, tets = _cube_mesh(3, L=0.01)
    vm = 2.0 * pts[:, 0]                    # dV/dx = 2 V/m
    fib = np.tile([1.0, 0, 0], (tets.shape[0], 1))
    sig = lf.conductivity_tensors(fib, np.zeros(tets.shape[0], int), {0: "X"}, {"X": (1.0, 1.0)}, k_cal=1.0)
    P = lf.dipole_operator_total(pts, tets, sig) @ vm
    expected = -lf.SIGMA_IL_PHYS * 2.0 * 0.01 ** 3          # -sigma * grad * volume
    assert np.allclose(P, [expected, 0, 0], rtol=1e-9, atol=1e-18)


def test_eikonal_isotropic_cube_speed():
    pts, tets = _cube_mesh(12, L=0.024)
    g = EdgeGraph(pts, tets, np.tile([1.0, 0, 0], (tets.shape[0], 1)))
    v = np.full(tets.shape[0], 0.5)                           # mm/ms
    at = g.solve(v, v, [(np.array([0]), 0.0)], factor=1.0)
    d = np.linalg.norm(pts - pts[0], axis=1) * 1e3
    far = d > 10
    ratio = at[far] / (d[far] / 0.5)
    assert 1.0 <= ratio.min() and ratio.max() < 1.25           # graph paths overestimate, bounded


def test_eikonal_anisotropy_and_block():
    pts, tets = _cube_mesh(10, L=0.02)
    g = EdgeGraph(pts, tets, np.tile([1.0, 0, 0], (tets.shape[0], 1)))
    vl, vt = np.full(tets.shape[0], 1.0), np.full(tets.shape[0], 0.25)
    at = g.solve(vl, vt, [(np.array([0]), 0.0)], factor=1.0)
    along = np.argmin(np.linalg.norm(pts - [0.02, 0, 0], axis=1))
    across = np.argmin(np.linalg.norm(pts - [0, 0.02, 0], axis=1))
    assert at[across] > 3 * at[along]
    blocked = pts[:, 0] > 0.015
    at_b = g.solve(vl, vt, [(np.array([0]), 0.0)], blocked_nodes=blocked, factor=1.0)
    assert np.isinf(at_b[blocked]).all()


def _jittered_cube(n=10, L=0.02, seed=0):
    pts, tets = _cube_mesh(n, L)
    inner = np.all((pts > 1e-12) & (pts < L - 1e-12), axis=1)
    pts = pts.copy()
    pts[inner] += np.random.default_rng(seed).uniform(-0.25, 0.25, (inner.sum(), 3)) * L / n
    return pts, tets


def test_fim_plane_wave_is_exact():
    """Linear arrival times are reproduced exactly by the tetrahedral updates (no zig-zag error),
    unlike the edge graph on the same irregular mesh."""
    pts, tets = _jittered_cube(12, L=0.024)
    fib = np.tile([1.0, 0, 0], (tets.shape[0], 1))
    v = np.full(tets.shape[0], 0.5)
    face = np.flatnonzero(pts[:, 0] < 1e-12)
    exact = pts[:, 0] * 1e3 / 0.5
    at = TetEikonal(pts, tets, fib).solve(v, v, [(face, 0.0)])
    assert np.abs(at - exact).max() < 0.01
    at_g = EdgeGraph(pts, tets, fib).solve(v, v, [(face, 0.0)], factor=1.0)
    assert np.abs(at_g - exact).max() > 0.5


def test_fim_anisotropy_block_and_backends():
    pts, tets = _jittered_cube(10, L=0.02)
    f = np.ones(3) / np.sqrt(3)
    g = TetEikonal(pts, tets, np.tile(f, (tets.shape[0], 1)))
    vl, vt = np.full(tets.shape[0], 0.6), np.full(tets.shape[0], 0.2)
    stim = [(np.array([0]), 0.0)]
    at = g.solve(vl, vt, stim)
    d = (pts - pts[0]) * 1e3
    dl = d @ f
    exact = np.sqrt(dl ** 2 / 0.6 ** 2 + ((d * d).sum(1) - dl ** 2) / 0.2 ** 2)
    far = np.linalg.norm(d, axis=1) > 8
    rel = at[far] / exact[far] - 1
    rel_g = EdgeGraph(pts, tets, np.tile(f, (tets.shape[0], 1))).solve(vl, vt, stim, factor=1.0)[far] / exact[far] - 1
    assert rel.min() > -1e-9 and rel.mean() < 0.06                                   # upper bound, first-order error
    assert rel.std() < 0.5 * rel_g.std() and np.abs(rel).max() < np.abs(rel_g).max()  # smoother than the edge graph
    blocked = pts[:, 0] > 0.015
    fast = pts[:, 2] < 1e-12
    for kw in (dict(blocked_nodes=blocked), dict(fast_nodes=fast, v_fast=2.0)):
        a, b = g.solve(vl, vt, stim, backend="c", **kw), g.solve(vl, vt, stim, backend="numpy", **kw)
        assert (np.isfinite(a) == np.isfinite(b)).all() and np.nanmax(np.abs(np.where(np.isfinite(a), a - b, 0))) < 1e-3
    assert np.isinf(g.solve(vl, vt, stim, blocked_nodes=blocked)[blocked]).all()
    fast_at = g.solve(vl, vt, stim, fast_nodes=fast, v_fast=2.0)
    corner = np.argmin(np.linalg.norm(pts - [0.02, 0.02, 0], axis=1))
    assert fast_at[corner] < 0.5 * at[corner]                                   # the fast layer conducts


def test_make_solver_switch(monkeypatch):
    pts, tets = _cube_mesh(2, L=0.004)
    fib = np.tile([1.0, 0, 0], (tets.shape[0], 1))
    monkeypatch.delenv("CARDIOMAG_EIKONAL", raising=False)
    assert make_solver(pts, tets, fib).method == "fim"
    assert make_solver(pts, tets, fib, "graph").method == "graph"
    monkeypatch.setenv("CARDIOMAG_EIKONAL", "graph")
    assert make_solver(pts, tets, fib).method == "graph"
    assert make_solver(pts, tets, fib, "fim").method == "fim"


def test_vm_template():
    at = np.array([10.0, np.inf])
    v = vm_from_at(at, np.array([0.0, 10.0, 30.0]))
    assert v[0, 0] < -80 and -40 < v[1, 0] < -20 and v[2, 0] > 0
    assert np.all(v[:, 1] == -85.0)


def test_sensor_presets():
    assert ptb49_layout()[0].shape == (49, 2)
    assert kiel36_layout()[0].shape == (36, 2)
    arr = SensorArray(preset="grid", nx=3, ny=2, spacing_mm=10, centre_mm=(5, 0), standoff_mm=10)
    pos, n = arr.place(HalfSpaceSkin(0.05))
    assert pos.shape == (6, 3) and np.allclose(pos[:, 2], 0.06) and np.allclose(n, [0, 0, 1])
    assert np.isclose(pos[:, 0].mean(), 0.005)
