"""Synthetic thorax for the boundary-element volume conductor: torso and two lungs around a heart mesh.

A stand-in until patient torsos are available (e.g. ECGSIM-style heart/torso/lung models): the torso is a
super-ellipsoid (elliptic cross-sections, flattened top and bottom), the lungs are ellipsoids pushed away from
the heart until they clear it by `lung_gap_m`. Body frame as everywhere in cardiomag: x = patient's left,
y = superior, z = anterior, origin at the heart (ventricular) centroid. Conductivities as in ECGSIM and
van Dam et al. 2009 / Boonstra et al. 2022: thorax and heart 0.2 S/m, lungs 0.04 S/m. Blood cavities (0.6 S/m)
are not modelled: they share the endocardial surface with the double-layer source.
"""
from __future__ import annotations

import numpy as np

from .bem import Surface

SIGMA_TORSO = 0.2
SIGMA_LUNG = 0.04
MIDLINE_M = -0.035          # sternal midline relative to the heart centroid (as cardiomag.physics.ecg)
TORSO_SEMI = (0.16, 0.32, 0.11)   # half width, half height, half depth (m)
TORSO_Q = 4.0               # super-ellipsoid exponent along y (2 = ellipsoid)
TORSO_Y = 0.03              # torso centre above the heart centroid
LUNGS = {                   # centre offset from (midline, heart y, torso centre z) and semi-axes (m)
    "lung_r": ((-0.085, 0.05, 0.0), (0.06, 0.12, 0.075)),
    "lung_l": ((0.115, 0.05, -0.01), (0.05, 0.12, 0.07)),
}


def icosphere(level=3):
    """Unit sphere: vertices (V,3), outward triangles (T,3); V = 10 * 4**level + 2."""
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    pts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    tris = np.array(f)
    for _ in range(level):
        cache, new = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = pts[a] + pts[b]
                pts.append(m / np.linalg.norm(m))
                cache[key] = len(pts) - 1
            return cache[key]

        for a, b, c in tris:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        tris = np.array(new)
    return np.array(pts), tris


def superellipsoid(centre, semi, level=3, q=2.0):
    """Closed surface ((x/a)^2 + (z/c)^2)^(q/2) + |y/b|^q = 1 by radial projection of an icosphere."""
    u, tris = icosphere(level)
    a, b, c = semi
    rq = ((u[:, 0] / a) ** 2 + (u[:, 2] / c) ** 2) ** (q / 2) + np.abs(u[:, 1] / b) ** q
    return np.asarray(centre) + u * rq[:, None] ** (-1.0 / q), tris


def _torso_level(x, y, z, centre, semi=TORSO_SEMI, q=TORSO_Q):
    a, b, c = semi
    dx, dy, dz = x - centre[0], y - centre[1], z - centre[2]
    return ((dx / a) ** 2 + (dz / c) ** 2) ** (q / 2) + np.abs(dy / b) ** q


class TorsoSkin:
    """Anterior skin height z(x, y) of the super-ellipsoid torso (callable like HalfSpaceSkin)."""

    def __init__(self, centre, semi=TORSO_SEMI, q=TORSO_Q):
        self.centre, self.semi, self.q = np.asarray(centre, float), semi, q

    def __call__(self, x, y):
        a, b, c = self.semi
        x, y = np.asarray(x, float), np.asarray(y, float)
        r = np.clip(1 - np.abs((y - self.centre[1]) / b) ** self.q, 0, None) ** (2 / self.q) \
            - ((x - self.centre[0]) / a) ** 2
        return self.centre[2] + c * np.sqrt(np.clip(r, 0, None))


def synthetic_thorax(heart_points, chest_wall_m=0.02, lung_gap_m=0.012, torso_level=4, lung_level=3,
                     sigma_torso=SIGMA_TORSO, sigma_lung=SIGMA_LUNG, lungs=True):
    """[torso, lung_r, lung_l] Surfaces around `heart_points` (body frame) and the TorsoSkin. The anterior skin
    lies `chest_wall_m` in front of the heart's most anterior point (as cardiomag's half-space chest)."""
    hp = np.asarray(heart_points)
    a, b, c = TORSO_SEMI
    zx = np.sqrt((1 - (TORSO_Y / b) ** TORSO_Q) ** (2 / TORSO_Q) - (MIDLINE_M / a) ** 2)   # skin height at (0,0)
    cz = hp[:, 2].max() + chest_wall_m - c * zx
    centre = np.array([MIDLINE_M, TORSO_Y, cz])
    tp, tt = superellipsoid(centre, TORSO_SEMI, torso_level, TORSO_Q)
    if _torso_level(hp[:, 0], hp[:, 1], hp[:, 2], centre).max() >= 0.9:
        raise ValueError("heart does not fit inside the synthetic torso")
    surfaces = [Surface("torso", tp, tt, sigma_torso, 0.0)]
    hc = hp.mean(0)
    sub = hp[:: max(1, hp.shape[0] // 20000)]
    for name, (off, semi) in (LUNGS.items() if lungs else []):
        lc = np.array([MIDLINE_M + off[0], off[1], cz + off[2]])
        semi = np.array(semi, float)
        d = lc - hc
        d[1] = 0.0
        d /= np.linalg.norm(d)
        for _ in range(200):
            grown = (((sub - lc) / (semi + lung_gap_m)) ** 2).sum(1)
            lp, _ = superellipsoid(lc, semi, 2)
            inside_torso = _torso_level(lp[:, 0], lp[:, 1], lp[:, 2], centre).max() < 0.8
            if grown.min() >= 1.0 and inside_torso:
                break
            if not inside_torso:
                semi *= 0.97
            else:
                lc = lc + 0.002 * d
        else:
            raise ValueError(f"could not fit {name}")
        lp, lt = superellipsoid(lc, semi, lung_level)
        surfaces.append(Surface(name, lp, lt, sigma_lung, sigma_torso))
    return surfaces, TorsoSkin(centre)


def torso_electrodes(bem, skin, electrodes_mm):
    """Vertex indices on the torso (surface 0) nearest to cardiomag's nominal electrode positions
    {name: (left, superior, depth below the skin) mm}."""
    names = list(electrodes_mm)
    e = np.array([electrodes_mm[n] for n in names]) * 1e-3
    z = skin(e[:, 0], e[:, 1]) - e[:, 2]
    return bem.nearest_vertices(np.column_stack([e[:, :2], z])), names
