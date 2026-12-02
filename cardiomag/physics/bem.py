"""Boundary-element volume conductor for ECG and MCG (vertex collocation, linear potentials).

The torso is a set of closed triangulated surfaces S_j (outward normals), each with conductivity sigma_in inside
and sigma_out outside (the outer torso surface has sigma_out = 0). For a primary current J_p anywhere inside, the
surface potentials solve (Geselowitz 1967; Barr et al. 1977)

    (sigma^- + sigma^+)/2 phi(y) = s(y) + 1/(4 pi) sum_j (sigma_j^- - sigma_j^+) int_{S_j} phi(x) dOmega_y(x)

    s(y)          = 1/(4 pi) int J_p(x) . (y - x) / |y - x|^3 dV     (current dipole p at c: p . (y - c)/(4 pi R^3))
    dOmega_y(x)   = (x - y) . n(x) / |x - y|^3 dS                     (n outward; a closed surface subtends +4 pi
                                                                       from inside, 0 from outside, 2 pi on it)

phi is linear on each triangle and the integrals are analytic (solid angle of van Oosterom & Strackee 1983,
split over the three vertices as in de Munck 1992). The singular own-surface term is fixed by requiring each
surface to subtend exactly 2 pi from its own vertices (the "auto solid angle"), so that a constant potential is
the null vector; the outer surface's sigma_out = 0 makes the system singular and it is deflated (potentials are
returned with zero area-weighted mean on the outer surface).

Magnetic field outside the conductor (Geselowitz 1970):

    B(r) = B0(r) - mu0/(4 pi) sum_j (sigma_j^- - sigma_j^+) int_{S_j} phi(x) n(x) x (r - x) / |r - x|^3 dS

with B0 the Biot-Savart field of J_p alone. The surface integral is done by quadrature (each triangle split into
n_div^2 sub-triangles, 7-point Dunavant rule), accurate to < 1e-3 at sensor stand-offs down to ~1 cm with the
default torso mesh (see tests/test_bem.py: Sarvas sphere).

Outputs are linear in the source, so everything is packaged as lead fields: `dipole_leadfield` returns LF with
output = LF @ p for current dipoles p (3 per position), for magnetometers (B along a direction, T) and for
electrodes (potential, V). The adjoint trick (solve with M^T once per output) keeps the cost independent of the
number of source positions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

MU0_4PI = 1e-7
FOUR_PI = 4.0 * np.pi


@dataclass
class Surface:
    name: str
    points: np.ndarray        # (V, 3) m
    tris: np.ndarray          # (T, 3) vertex indices, counter-clockwise seen from outside (outward normals)
    sigma_in: float           # S/m
    sigma_out: float          # S/m (0 for the outer torso surface)


# ------------------------------------------------------------------------------------------- geometry
def tri_geometry(points, tris):
    """Unit normals (T,3) from (p2 - p1) x (p3 - p1), areas (T,), centroids (T,3)."""
    p1, p2, p3 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    N = np.cross(p2 - p1, p3 - p1)
    a2 = np.linalg.norm(N, axis=1)
    return N / a2[:, None], 0.5 * a2, (p1 + p2 + p3) / 3.0


def enclosed_volume(points, tris):
    """Signed volume enclosed by a closed surface (> 0 when the normals point outward)."""
    p1, p2, p3 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    return float(np.einsum("ij,ij->i", p1, np.cross(p2, p3)).sum() / 6.0)


def open_edges(tris):
    """Number of directed edges without the opposite edge (0 for a closed, consistently oriented surface)."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    n = int(tris.max()) + 1
    fwd = e[:, 0].astype(np.int64) * n + e[:, 1]
    rev = e[:, 1].astype(np.int64) * n + e[:, 0]
    return int((~np.isin(rev, fwd)).sum())


def vertex_areas(points, tris):
    _, area, _ = tri_geometry(points, tris)
    return np.bincount(tris.ravel(), weights=np.repeat(area / 3.0, 3), minlength=points.shape[0])


# ------------------------------------------------------------------------------------------- solid angles
def solid_angle(y, p1, p2, p3):
    """(M, T) solid angle of triangles (p1, p2, p3) seen from points y (M, 3); > 0 when y lies on the side
    opposite the normal (p2 - p1) x (p3 - p1)."""
    r1, r2, r3 = p1[None] - y[:, None], p2[None] - y[:, None], p3[None] - y[:, None]
    return _omega(r1, r2, r3)


def _omega(r1, r2, r3):
    l1, l2, l3 = (np.linalg.norm(r, axis=-1) for r in (r1, r2, r3))
    triple = np.einsum("...i,...i->...", r1, np.cross(r2, r3))
    den = (l1 * l2 * l3 + np.einsum("...i,...i->...", r1, r2) * l3 + np.einsum("...i,...i->...", r1, r3) * l2
           + np.einsum("...i,...i->...", r2, r3) * l1)
    return 2.0 * np.arctan2(triple, den)


def linear_solid_angle(y, p1, p2, p3):
    """(M, T, 3) int_T lambda_k dOmega_y for the three linear (barycentric) basis functions; the sum over k is
    the solid angle. With h the signed height of y below the plane, p its foot point, e_k the edge opposite
    vertex k and gamma_k = int_{e_k} dl / |x - y|:
        I_k = lambda_k(p) Omega + h / (2A) sum_i (e_k . e_i) gamma_i / |e_i|."""
    P = (p1, p2, p3)
    r = [q[None] - y[:, None] for q in P]                                   # (M, T, 3)
    N = np.cross(p2 - p1, p3 - p1)
    A2 = np.linalg.norm(N, axis=1)                                          # 2 * area
    n = N / A2[:, None]
    om = _omega(*r)
    h = np.einsum("mti,ti->mt", r[0], n)
    scale = np.sqrt(A2)
    flat = np.abs(h) < 1e-9 * scale[None]                                   # y in the triangle's plane
    E = [P[(k + 2) % 3] - P[(k + 1) % 3] for k in range(3)]                 # e_k: vertex k+1 -> k+2
    LE = [np.linalg.norm(e, axis=1) for e in E]
    g = []
    tiny = 1e-30
    for k in range(3):
        a, b = r[(k + 1) % 3], r[(k + 2) % 3]
        la, lb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        num = lb * LE[k][None] + np.einsum("mti,ti->mt", b, E[k])
        den = la * LE[k][None] + np.einsum("mti,ti->mt", a, E[k])
        with np.errstate(divide="ignore", invalid="ignore"):
            gk = np.log(np.maximum(num, tiny) / np.maximum(den, tiny)) / LE[k][None]
        g.append(np.where(flat, 0.0, gk))
    out = np.empty(om.shape + (3,))
    for k in range(3):
        lam = np.einsum("mti,ti->mt", np.cross(r[(k + 1) % 3], r[(k + 2) % 3]), n) / A2[None]
        corr = sum(np.einsum("ti,ti->t", E[k], E[i])[None] * g[i] for i in range(3))
        out[..., k] = lam * om + np.where(flat, 0.0, h / A2[None] * corr)
    return out


# ------------------------------------------------------------------------------------------- quadrature
_DUNAVANT7 = np.array([
    [1 / 3, 1 / 3, 1 / 3, 0.225],
    [0.0597158717, 0.4701420641, 0.4701420641, 0.1323941527],
    [0.4701420641, 0.0597158717, 0.4701420641, 0.1323941527],
    [0.4701420641, 0.4701420641, 0.0597158717, 0.1323941527],
    [0.7974269853, 0.1012865073, 0.1012865073, 0.1259391805],
    [0.1012865073, 0.7974269853, 0.1012865073, 0.1259391805],
    [0.1012865073, 0.1012865073, 0.7974269853, 0.1259391805],
])


def triangle_rule(n_div=4):
    """Barycentric points (Q, 3) and weights (Q,) summing to 1: each triangle split into n_div^2 sub-triangles,
    7-point degree-5 rule in each."""
    pts, wts = [], []
    s = 1.0 / n_div
    for i in range(n_div):
        for j in range(n_div - i):
            corners = [np.array([i, j]), np.array([i + 1, j]), np.array([i, j + 1])]          # up triangle
            subs = [corners]
            if i + j < n_div - 1:
                subs.append([np.array([i + 1, j]), np.array([i + 1, j + 1]), np.array([i, j + 1])])
            for c in subs:
                uv = np.array(c, float) * s                                                     # (3, 2) in (u, v)
                for q in _DUNAVANT7:
                    u, v = q[:3] @ uv
                    pts.append([1 - u - v, u, v])
                    wts.append(q[3] / n_div ** 2)
    return np.array(pts), np.array(wts)


# ------------------------------------------------------------------------------------------- solver
class BEM:
    """Assembled and factorised volume conductor. `points`/`tris` are the global (stacked) vertices/triangles."""

    def __init__(self, surfaces: list[Surface], chunk=256):
        self.surfaces = surfaces
        offs = np.cumsum([0] + [s.points.shape[0] for s in surfaces])
        self.offsets = offs
        self.points = np.vstack([s.points for s in surfaces])
        self.tris = [s.tris + o for s, o in zip(surfaces, offs[:-1])]
        N = self.n = int(offs[-1])
        sig_bar = np.concatenate([np.full(s.points.shape[0], 0.5 * (s.sigma_in + s.sigma_out)) for s in surfaces])
        self.dsig = np.concatenate([np.full(s.points.shape[0], s.sigma_in - s.sigma_out) for s in surfaces])
        for s in surfaces:
            if open_edges(s.tris):
                raise ValueError(f"surface {s.name} is not closed / consistently oriented")
            if enclosed_volume(s.points, s.tris) <= 0:
                raise ValueError(f"surface {s.name} has inward normals")

        Om = np.zeros((N, N))
        for tg in self.tris:
            P1, P2, P3 = self.points[tg[:, 0]], self.points[tg[:, 1]], self.points[tg[:, 2]]
            T = tg.shape[0]
            inc = sp.csr_matrix((np.ones(3 * T), (np.arange(3 * T), tg.ravel())), shape=(3 * T, N))
            for i0 in range(0, N, chunk):
                ids = np.arange(i0, min(i0 + chunk, N))
                Wl = linear_solid_angle(self.points[ids], P1, P2, P3)          # (m, T, 3)
                adj = (tg[None, :, :] == ids[:, None, None]).any(-1)            # triangles containing y
                Wl[adj] = 0.0
                Om[ids] += (inc.T @ Wl.reshape(ids.size, 3 * T).T).T
        for a, b in zip(offs[:-1], offs[1:]):                                   # auto solid angle: own = 2 pi
            idx = np.arange(a, b)
            Om[idx, idx] += 2.0 * np.pi - Om[a:b, a:b].sum(1)
        self.omega = Om
        M = np.diag(sig_bar) - Om * (self.dsig[None, :] / FOUR_PI)
        w = np.zeros(N)                                                         # deflation on the outer surface(s)
        for s, a, b in zip(surfaces, offs[:-1], offs[1:]):
            if s.sigma_out == 0:
                va = vertex_areas(s.points, s.tris)
                w[a:b] = s.sigma_in * va / va.sum()
        self.deflate = w
        self.M = M + np.ones((N, 1)) * w[None, :]
        self.lu = sla.lu_factor(self.M)

    # -------------------------------------------------------------- sources
    def dipole_source(self, centres, moments=None):
        """s (N,) for dipoles `moments` (D,3) at `centres` (D,3); without moments the operator (N, 3D)."""
        R = self.points[:, None, :] - centres[None]
        K = R / (FOUR_PI * np.linalg.norm(R, axis=-1) ** 3)[..., None]
        if moments is None:
            return K.reshape(self.n, -1)
        return np.einsum("ndc,dc->n", K, moments)

    def solve(self, s):
        """Surface potentials (N,) or (N, k) in V for source term(s) s."""
        return sla.lu_solve(self.lu, s)

    def adjoint(self, R):
        """Q (k, N) with R @ phi = Q @ s for any source term s."""
        return sla.lu_solve(self.lu, np.asarray(R).T, trans=1).T

    # -------------------------------------------------------------- outputs
    def nearest_vertices(self, pos, surface=0):
        a, b = self.offsets[surface], self.offsets[surface + 1]
        d = np.linalg.norm(self.points[None, a:b] - pos[:, None], axis=-1)
        return a + np.argmin(d, axis=1)

    def selector(self, idx):
        E = np.zeros((len(idx), self.n))
        E[np.arange(len(idx)), idx] = 1.0
        return E

    def magnetic_operator(self, sensors, directions, n_div=4, chunk=None):
        """G (S, N): secondary (volume-current) field along `directions` (S,3) at `sensors` (S,3), B = G @ phi."""
        bary, wq = triangle_rule(n_div)
        chunk = chunk or max(500, int(2e7 // sensors.shape[0]))
        G = np.zeros((sensors.shape[0], self.n))
        for tg in self.tris:
            dsig = self.dsig[tg[0, 0]]
            nrm, area, _ = tri_geometry(self.points, tg)
            T = tg.shape[0]
            X = np.einsum("qk,tkc->tqc", bary, self.points[tg]).reshape(-1, 3)       # (T*Q, 3)
            Wt = (area[:, None] * wq[None]).reshape(-1)
            Nq = np.repeat(nrm, bary.shape[0], axis=0)
            L = sp.csr_matrix((np.tile(bary, (T, 1)).ravel(),
                               (np.repeat(np.arange(T * bary.shape[0]), 3), np.repeat(tg, bary.shape[0], axis=0).ravel())),
                              shape=(T * bary.shape[0], self.n))
            for i in range(0, X.shape[0], chunk):
                sl = slice(i, i + chunk)
                Rv = sensors[:, None, :] - X[None, sl]                               # (S, q, 3)
                k = np.einsum("sqc,sc->sq", np.cross(Nq[None, sl], Rv), directions)  # (n x R) . d
                k *= Wt[None, sl] / np.linalg.norm(Rv, axis=-1) ** 3
                G -= MU0_4PI * dsig * (L[sl].T @ k.T).T
        return G


def output_adjoint(bem: BEM, sensors=None, directions=None, electrodes=None, n_div=4):
    """Q (S + E, N) mapping a source term s to [secondary B at sensors; electrode potentials]: reusable for any
    number of source models on the same sensors (see dipole_leadfield)."""
    rows = []
    if sensors is not None:
        rows.append(bem.magnetic_operator(sensors, directions, n_div=n_div))
    if electrodes is not None:
        rows.append(bem.selector(electrodes))
    return bem.adjoint(np.vstack(rows))


def dipole_series(bem: BEM | None, centres, p, Q=None, sensors=None, directions=None, chunk=1000):
    """Outputs (S + E, T) for dipole moments p (3D, T): like dipole_leadfield(...) @ p but without forming the
    lead field (cheap for many sensors). bem=None / Q=None gives the primary field only (exact Bz for a flat
    half-space chest)."""
    S = 0 if sensors is None else sensors.shape[0]
    T = p.shape[1]
    s = np.zeros((bem.n, T)) if Q is not None else None
    prim = np.zeros((S, T))
    for i in range(0, centres.shape[0], chunk):
        c = centres[i:i + chunk]
        pc = p[3 * i:3 * (i + c.shape[0])]
        if s is not None:
            s += bem.dipole_source(c) @ pc
        if S:
            R = sensors[:, None, :] - c[None]
            K = MU0_4PI * np.cross(R, directions[:, None, :]) / (np.linalg.norm(R, axis=-1) ** 3)[..., None]
            prim += K.reshape(S, -1) @ pc
    if s is None:
        return prim
    out = Q @ s
    out[:S] += prim
    return out


def dipole_leadfield(bem: BEM, centres, sensors=None, directions=None, electrodes=None, chunk=1000, n_div=4, Q=None):
    """LF (S + E, 3D): [B along directions at sensors (T); electrode potentials (V)] = LF @ p.ravel() for current
    dipoles p (D, 3) in A m at `centres` (D, 3). Electrodes are vertex indices on the outer surface (potential
    reference: zero area-weighted mean over the torso). Pass Q from `output_adjoint` to reuse it."""
    S = 0 if sensors is None else sensors.shape[0]
    if Q is None:
        Q = output_adjoint(bem, sensors, directions, electrodes, n_div)
    LF = np.zeros((Q.shape[0], 3 * centres.shape[0]))
    for i in range(0, centres.shape[0], chunk):
        c = centres[i:i + chunk]
        LF[:, 3 * i:3 * (i + c.shape[0])] = Q @ bem.dipole_source(c)
    if S:
        for i in range(0, centres.shape[0], chunk):
            c = centres[i:i + chunk]
            R = sensors[:, None, :] - c[None]                                         # (S, d, 3)
            K = MU0_4PI * np.cross(R, directions[:, None, :]) / (np.linalg.norm(R, axis=-1) ** 3)[..., None]
            LF[:S, 3 * i:3 * (i + c.shape[0])] += K.reshape(S, -1)                    # primary: p . (R x d)/R^3
    return LF
