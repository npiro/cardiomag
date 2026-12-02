import numpy as np
import pytest

from cardiomag.physics import bem as B
from cardiomag.physics import edl
from cardiomag.physics import leadfield as lf
from cardiomag.physics.thorax import icosphere, synthetic_thorax

from .test_physics import _cube_mesh


def _sphere(radius, level, sigma_in, sigma_out, name="s"):
    u, t = icosphere(level)
    return B.Surface(name, u * radius, t, sigma_in, sigma_out)


def _sarvas(r, r0, q):
    a = r - r0
    an, rn = np.linalg.norm(a), np.linalg.norm(r)
    F = an * (rn * an + rn ** 2 - r0 @ r)
    gF = (an ** 2 / rn + a @ r / an + 2 * an + 2 * rn) * r - (an + 2 * rn + a @ r / an) * r0
    qr0 = np.cross(q, r0)
    return B.MU0_4PI / F ** 2 * (F * qr0 - (qr0 @ r) * gF)


def test_solid_angles_of_closed_surface():
    u, t = icosphere(2)
    pts = u * 0.05
    P1, P2, P3 = pts[t[:, 0]], pts[t[:, 1]], pts[t[:, 2]]
    y = np.array([[0.01, -0.02, 0.005], [0.2, 0.1, -0.3]])
    om = B.solid_angle(y, P1, P2, P3).sum(1)
    assert np.allclose(om, [4 * np.pi, 0.0], atol=1e-9)
    lin = B.linear_solid_angle(y, P1, P2, P3)
    assert np.allclose(lin.sum(-1), B.solid_angle(y, P1, P2, P3), atol=1e-12)


def test_linear_solid_angle_matches_quadrature():
    rng = np.random.default_rng(1)
    p = rng.normal(size=(3, 3)) * 0.01
    y = np.array([[0.004, -0.003, 0.006], [0.02, 0.01, -0.015]])
    lin = B.linear_solid_angle(y, p[0:1], p[1:2], p[2:3])[:, 0, :]
    bary, w = B.triangle_rule(48)
    n, area, _ = B.tri_geometry(p, np.array([[0, 1, 2]]))
    X = bary @ p
    for m in range(2):
        R = X - y[m]
        g = (R @ n[0]) / np.linalg.norm(R, axis=1) ** 3 * w * area[0]
        assert np.allclose(lin[m], bary.T @ g, rtol=1e-4, atol=1e-8)


def test_centred_dipole_in_sphere_potential():
    sig, R = 0.2, 0.1
    bem = B.BEM([_sphere(R, 4, sig, 0.0)])
    p = np.array([2e-6, -1e-6, 3e-6])
    phi = bem.solve(bem.dipole_source(np.zeros((1, 3)), p[None]))
    rhat = bem.points / R
    exact = 3 * rhat @ p / (4 * np.pi * sig * R ** 2)
    assert np.abs(phi - exact).max() < 0.01 * np.abs(exact).max()


@pytest.mark.parametrize("nested", [False, True])
def test_magnetic_field_matches_sarvas(nested):
    """Spherically symmetric conductor: the external field is independent of the conductivities (Sarvas 1987)."""
    surfs = [_sphere(0.1, 4, 0.04 if nested else 0.2, 0.0, "outer")]
    if nested:
        surfs.append(_sphere(0.08, 3, 0.2, 0.04, "inner"))
    bem = B.BEM(surfs)
    r0 = np.array([0.02, 0.01, 0.03])
    q = np.array([1e-5, -2e-5, 0.5e-5])
    q -= (q @ r0) / (r0 @ r0) * r0                                          # tangential
    rng = np.random.default_rng(3)
    d = rng.normal(size=(6, 3))
    sens = 0.115 * d / np.linalg.norm(d, axis=1, keepdims=True)
    S = np.repeat(sens, 3, axis=0)
    dirs = np.tile(np.eye(3), (6, 1))
    LF = B.dipole_leadfield(bem, r0[None], S, dirs)
    b = (LF @ q).reshape(6, 3)
    ref = np.array([_sarvas(s, r0, q) for s in sens])
    assert np.abs(b - ref).max() < 0.02 * np.abs(ref).max()
    radial = (LF @ (r0 / np.linalg.norm(r0) * 2e-5)).reshape(6, 3)         # radial dipole: no external field
    assert np.abs(radial).max() < 0.02 * np.abs(ref).max()


def test_boundary_of_cube_mesh_is_closed():
    pts, tets = _cube_mesh(5, 0.03)
    tri = edl.boundary_triangles(tets, pts)
    assert B.open_edges(tri) == 0
    assert np.isclose(B.enclosed_volume(pts, tri), 0.03 ** 3)


def test_edl_equals_isotropic_volume_source():
    """Exact equivalence (up to point-dipole quadrature) of the EDL and -sigma grad Vm with isotropic sigma, and
    a visible difference with fibre anisotropy."""
    pts, tets = _cube_mesh(6, 0.03)
    pts = pts - 0.015
    rng = np.random.default_rng(0)
    vm = np.tanh((pts @ np.array([40.0, -25.0, 30.0])) + 0.3) * 0.05 + 1e-3 * rng.normal(size=pts.shape[0])
    tri = edl.boundary_triangles(tets, pts)
    k, sh = 0.4, 0.2
    ce, Pe = edl.edl_operator(pts, tri, voxel=1e-5, k_edl=k, sigma_heart=sh)
    cv, Pv = edl.volume_operator(pts, tets, edl.isotropic_sigma(tets.shape[0], k * sh), voxel=1e-5)
    pe, pv = (Pe @ vm).reshape(-1, 3), (Pv @ vm).reshape(-1, 3)
    assert np.allclose(pe.sum(0), pv.sum(0), rtol=1e-9, atol=1e-15)            # total dipole: exact
    d = rng.normal(size=(20, 3))
    y = 0.15 * d / np.linalg.norm(d, axis=1, keepdims=True)

    def fields(c, p):
        R = y[:, None] - c[None]
        r3 = np.linalg.norm(R, axis=-1) ** 3
        s = np.einsum("ydc,dc->y", R / r3[..., None], p)
        b = np.einsum("ydc->yc", np.cross(p[None], R) / r3[..., None])
        return s, b

    se, be = fields(ce, pe)
    sv, bv = fields(cv, pv)
    assert np.abs(se - sv).max() < 0.01 * np.abs(sv).max()
    assert np.abs(be - bv).max() < 0.01 * np.abs(bv).max()
    fib = np.tile([1.0, 0.0, 0.0], (tets.shape[0], 1))
    sa = lf.conductivity_tensors(fib, np.zeros(tets.shape[0], int), {0: "X"}, {"X": (0.6, 0.2)}, k_cal=1.0)
    ca, Pa = edl.volume_operator(pts, tets, sa * (k * sh / sa[0, 0, 0]), voxel=1e-5)
    sa_, ba_ = fields(ca, (Pa @ vm).reshape(-1, 3))
    assert np.abs(ba_ - be).max() > 0.1 * np.abs(be).max()


def test_demeaned_edl_has_same_field_and_no_resting_layer():
    pts, tets = _cube_mesh(6, 0.03)
    pts = pts - 0.015
    tri = edl.boundary_triangles(tets, pts)
    ce, Pe = edl.edl_operator(pts, tri, voxel=0.012)                         # coarse voxels: lumping errors
    rng = np.random.default_rng(2)
    vm = np.vstack([np.full(pts.shape[0], -0.085), -0.085 + 0.1 * (pts[:, 0] > 0) + 1e-3 * rng.normal(size=pts.shape[0])])
    vd = edl.demean_on_surfaces(vm, tri, pts)
    assert np.abs(Pe @ vd[0]).max() < 1e-15                                 # rest: no dipoles at all
    y = np.array([[0.0, 0.0, 0.12], [0.08, -0.05, 0.06]])
    R = y[:, None] - ce[None]
    L = np.cross(R, [0.0, 0.0, 1.0]) / (np.linalg.norm(R, axis=-1) ** 3)[..., None]
    b_raw = np.einsum("yvc,vc->y", L, (Pe @ vm[1]).reshape(-1, 3))
    b_dm = np.einsum("yvc,vc->y", L, (Pe @ vd[1]).reshape(-1, 3))
    b_rest = np.einsum("yvc,vc->y", L, (Pe @ vm[0]).reshape(-1, 3))       # lumping artefact of a uniform layer
    c = (vm[1] - vd[1])[tri[0, 0]]                                          # the subtracted surface mean
    assert np.allclose(b_dm, b_raw - c / -0.085 * b_rest, rtol=1e-9, atol=1e-30)
    assert np.abs(b_rest).max() > 1e-3 * np.abs(b_raw).max()               # ...which is not negligible here


def test_synthetic_thorax_clears_heart():
    u, _ = icosphere(3)
    heart = u * np.array([0.05, 0.06, 0.045])
    surfs, skin = synthetic_thorax(heart, torso_level=3, lung_level=2)
    assert [s.name for s in surfs] == ["torso", "lung_r", "lung_l"]
    for s in surfs:
        assert B.open_edges(s.tris) == 0 and B.enclosed_volume(s.points, s.tris) > 0
    assert np.isclose(skin(0.0, 0.0), heart[:, 2].max() + 0.02)
    for s in surfs[1:]:
        c = s.points.mean(0)
        semi = (s.points.max(0) - s.points.min(0)) / 2
        assert ((((heart - c) / (semi + 0.01)) ** 2).sum(1) >= 1).all()
