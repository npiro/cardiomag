import numpy as np
import pytest

from cardiomag.inverse.grid import SourceGrid, gain, laplacian, lumping
from cardiomag.inverse.metrics import compare
from cardiomag.inverse.solvers import ECD, L21, MNE, PHYSICS, WMNE
from cardiomag.physics import leadfield as lf


def _array(z=0.09, n=8, sp=0.025):
    g = (np.arange(n) - (n - 1) / 2) * sp
    X, Y = np.meshgrid(g, g)
    pos = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
    return pos, np.tile([0.0, 0.0, 1.0], (pos.shape[0], 1))


def _cube_mesh(lo=-0.02, hi=0.02, n=5):
    ax = np.linspace(lo, hi, n)
    P = np.array(np.meshgrid(ax, ax, ax, indexing="ij")).reshape(3, -1).T
    idx = np.arange(n ** 3).reshape(n, n, n)
    tets = []
    for i in range(n - 1):
        for j in range(n - 1):
            for k in range(n - 1):
                v = [idx[i + a, j + b, k + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
                for t in ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)):
                    tets.append([v[q] for q in t])
    return P, np.array(tets)


def test_lumping_matches_element_leadfield():
    P, T = _cube_mesh()
    sig = np.tile(np.eye(3) * 0.1, (T.shape[0], 1, 1))
    grid = SourceGrid(lo_mm=(-30, -30, -30), shape=(6, 6, 6), spacing_mm=10)
    M, mask, _ = lumping(grid, P, T, sig)
    pos, nrm = _array()
    vm = 0.1 * P[:, 0] + 0.05 * P[:, 1] ** 2                                   # some smooth Vm (V)
    b_exact = lf.node_leadfield(P, T, sig, pos, nrm) @ vm
    b_grid = gain(grid.centres(), pos, nrm) @ (M @ vm)
    assert mask.sum() >= 8
    assert np.linalg.norm(b_grid - b_exact) / np.linalg.norm(b_exact) < 0.05


def test_laplacian_rows_sum_to_zero():
    grid = SourceGrid(lo_mm=(0, 0, 0), shape=(4, 3, 3), spacing_mm=10)
    mask = np.ones(grid.n, bool); mask[0] = False
    L = laplacian(grid, mask).toarray()
    assert L.shape == (grid.n - 1,) * 2
    assert np.allclose(L.sum(1), 0) and np.allclose(L, L.T)


def _single_dipole(k=40):
    grid = SourceGrid(lo_mm=(-40, -40, -40), shape=(8, 8, 6), spacing_mm=10)
    mask = np.ones(grid.n, bool)
    c = grid.centres()
    pos, nrm = _array(z=0.06)
    A = gain(c, pos, nrm) * 1e3
    x = np.zeros((3, 3 * grid.n))
    x[:, 3 * k:3 * k + 3] = [[1.0, 0.5, 0.0], [0.3, -1.0, 0.0], [-0.8, 0.2, 0.0]]
    return grid, mask, c, A, x


def test_ecd_recovers_single_dipole_noiseless():
    grid, mask, c, A, x = _single_dipole()
    B = x @ A.T
    X = ECD().setup(A, c, mask, grid).solve(B, 1e-6)
    assert np.allclose(X, x, atol=1e-6)


def test_tikhonov_discrepancy_hits_noise_level():
    grid, mask, c, A, x = _single_dipole()
    rng = np.random.default_rng(0)
    xs = np.repeat(x, 30, axis=0)
    B = xs @ A.T
    sigma = 0.05 * np.abs(B).max()
    Bn = B + rng.normal(0, sigma, B.shape)
    s = WMNE().setup(A, c, mask, grid)
    X = s.solve(Bn, sigma)
    res2 = ((X @ A.T - Bn) ** 2).sum()
    assert res2 == pytest.approx(Bn.size * sigma ** 2, rel=1e-3)


def test_wmne_and_l21_localise_dipole():
    grid, mask, c, A, x = _single_dipole()
    B = x @ A.T
    T = B.shape[0]
    for S in (WMNE, L21):
        X = S().setup(A, c, mask, grid).solve(B, 1e-3 * np.abs(B).max())
        m = compare(X.reshape(T, -1, 3), x.reshape(T, -1, 3), c, np.arange(T, dtype=float))
        assert m["loc_err_mm"] < 15, (S.name, m["loc_err_mm"])
        assert m["dip_ang_deg"] < 10, (S.name, m["dip_ang_deg"])


def test_compare_perfect_reconstruction():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 30, 3))
    c = rng.uniform(-0.05, 0.05, size=(30, 3))
    m = compare(X.copy(), X, c, np.arange(20.0))
    assert m["rel_err"] == pytest.approx(0, abs=1e-12) and m["cc"] == pytest.approx(1)
    assert m["loc_err_mm"] == pytest.approx(0, abs=1e-9) and m["dip_ang_deg"] < 1e-3


def test_all_physics_solvers_run():
    grid, mask, c, A, x = _single_dipole()
    B = np.repeat(x, 4, axis=0) @ A.T
    for name, S in PHYSICS.items():
        X = S().setup(A, c, mask, grid).solve(B, 0.01 * np.abs(B).max())
        assert X.shape == (B.shape[0], A.shape[1]) and np.isfinite(X).all(), name


def test_array_sensors_layout():
    from cardiomag.inverse.nets import DATA_STANDOFF_MM, array_sensors
    d = dict(sensors=np.array([[0.0, 0.0, 0.07]]))
    spec = dict(nx=3, ny=2, spacing_mm=20.0, standoff_mm=30.0, centre_mm=(-10.0, 5.0))
    s = array_sensors(d, spec)
    assert s.shape == (6, 3)
    assert np.allclose(s[:, 2], 0.07 - DATA_STANDOFF_MM * 1e-3 + 0.03)
    assert np.allclose(s[:, :2].mean(0), [-0.010, 0.005])
    assert np.allclose(np.diff(np.unique(s[:, 0])), 0.02)


def test_portable_nets_match_batched_models():
    torch = pytest.importorskip("torch")
    from cardiomag.inverse import nets as N
    from cardiomag.inverse.onnx_export import Portable
    torch.manual_seed(0)
    shape, S = (5, 4, 6), 9
    K = int(np.prod(shape))
    A = torch.randn(S, 3 * K) * 0.1
    Kw = torch.randn(3 * K, S) * 0.1
    mask = (torch.rand(K) > 0.3).float()
    b = torch.randn(3, S)
    for cls in (N.MNEUNet, N.Unrolled):
        m = cls(S, 3 * K).eval()
        with torch.no_grad():
            ref = m(b, A[None].expand(3, -1, -1), Kw[None].expand(3, -1, -1), mask[None].expand(3, -1), shape)
            got = Portable(m, shape)(b, A, Kw, mask)
        assert torch.allclose(ref, got, atol=1e-5, rtol=1e-4), cls.__name__


def test_halfspace_gain_matches_primary_for_bz_and_is_potential_field():
    rng = np.random.default_rng(3)
    c = np.column_stack([rng.uniform(-0.04, 0.04, (30, 2)), rng.uniform(-0.08, -0.01, 30)])
    pos = np.column_stack([rng.uniform(-0.1, 0.1, (12, 2)), rng.uniform(0.0, 0.05, 12)])
    z = np.tile([0.0, 0.0, 1.0], (12, 1))
    assert np.allclose(gain(c, pos, z, "halfspace"), gain(c, pos, z), rtol=1e-10, atol=0)
    # normal dipoles are silent in every component
    for e in np.eye(3):
        A = gain(c, pos, np.tile(e, (12, 1)), "halfspace").reshape(12, -1, 3)
        assert np.allclose(A[..., 2], 0)
    # curl-free: dBx/dy == dBy/dx (finite differences on one dipole)
    h, p0 = 1e-6, pos[:1]
    Bx = lambda q: gain(c[:1], q, np.array([[1.0, 0, 0]]), "halfspace")[0, 0]
    By = lambda q: gain(c[:1], q, np.array([[0, 1.0, 0]]), "halfspace")[0, 0]
    dBx_dy = (Bx(p0 + [0, h, 0]) - Bx(p0 - [0, h, 0])) / (2 * h)
    dBy_dx = (By(p0 + [h, 0, 0]) - By(p0 - [h, 0, 0])) / (2 * h)
    assert dBx_dy == pytest.approx(dBy_dx, rel=1e-5)
