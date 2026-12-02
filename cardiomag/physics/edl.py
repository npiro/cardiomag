"""Equivalent double layer (EDL) source, as in ECGSIM (van Oosterom & Oostendorp 2004; van Dam et al. 2009).

The electrical activity inside a closed myocardial surface S_h is replaced by a double layer on S_h whose local
strength is proportional to the transmembrane potential Vm there. For an intracellular primary current
J_p = -sigma_i grad Vm with *uniform, isotropic* sigma_i this is exact outside the myocardium, for the
potential and for the magnetic field alike: grad(Vm) x grad(1/R) = curl(Vm grad(1/R)), so the volume integrals of
both the potential and the Biot-Savart kernel reduce to surface integrals,

    int_V -sigma_i grad Vm . grad'(1/R) dV  = -sigma_i oint Vm n . grad'(1/R) dS
    int_V -sigma_i grad Vm x grad'(1/R) dV  = -sigma_i oint Vm n x grad'(1/R) dS,

i.e. a layer of current dipoles p dS = -sigma_i Vm n dS (n outward). Uniform Vm gives no external field. ECGSIM
writes the strength as k_edl * sigma_heart * Vm with the potential step across the layer k_edl * Vm = 40 mV for a
fully activated element (Boonstra et al. 2022: 8 uA/mm at sigma_heart = 0.2 S/m); with the ~105 mV action potential
of `cardiomag.sim.whole_heart.vm_full` that is k_edl = 0.4.

With anisotropic sigma_i (fibres) the volume source is not a gradient field and the EDL is no longer exact; the
difference is what an EDL model cannot represent ("EDL-silent" sources, electrically and magnetically). The
volumetric source of cardiomag (`leadfield.element_dipole_operator`) keeps it. Both sources are lumped into
voxels (dipole at the area/volume-weighted centroid of each voxel's content) before the volume-conductor
lead field is applied, so the cost is independent of the mesh size.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import leadfield as lf

SIGMA_HEART = 0.2
K_EDL = 0.4


def boundary_triangles(tets, points):
    """Closed boundary surface(s) of a tetrahedral mesh as triangles (node ids), normals pointing outward.
    Compartments with duplicated nodes (cardiomag whole-heart meshes) give one closed surface each."""
    faces = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    F = tets[:, faces].reshape(-1, 3)                                   # (4E, 3)
    opp = tets.reshape(-1)                                              # vertex opposite each face, same order
    s = np.sort(F, axis=1).astype(np.int64)
    n = int(points.shape[0])
    key = (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    _, first, counts = np.unique(key, return_index=True, return_counts=True)
    keep = first[counts == 1]
    tri, o = F[keep], opp[keep]
    p1, p2, p3 = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(p2 - p1, p3 - p1), p1 - points[o]) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri


def _voxel_ids(x, voxel):
    key = np.floor(x / voxel).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    return vid.ravel()


def edl_operator(points, tris, voxel=0.003, k_edl=K_EDL, sigma_heart=SIGMA_HEART):
    """Voxel-lumped EDL: centres (D,3) and sparse P (3D, N) with dipoles p = (P @ Vm).reshape(D, 3) in A m
    for Vm in V at the mesh nodes (only surface nodes are used)."""
    p1, p2, p3 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    N = np.cross(p2 - p1, p3 - p1) / 2.0                               # area-weighted outward normal
    area = np.linalg.norm(N, axis=1)
    cen = (p1 + p2 + p3) / 3.0
    vid = _voxel_ids(cen, voxel)
    D = vid.max() + 1
    w = np.bincount(vid, weights=area, minlength=D)
    centres = np.stack([np.bincount(vid, weights=cen[:, c] * area, minlength=D) for c in range(3)], 1) / w[:, None]
    coef = -k_edl * sigma_heart * N / 3.0                               # (T, 3): per node of the triangle
    rows = (3 * vid[:, None, None] + np.arange(3)[None, None, :]).repeat(3, axis=1)   # (T, 3 nodes, 3 comps)
    cols = np.broadcast_to(tris[:, :, None], rows.shape)
    vals = np.broadcast_to(coef[:, None, :], rows.shape)
    P = sp.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * D, points.shape[0]))
    return centres, P


def volume_operator(points, tets, sigma, voxel=0.003, elements=None):
    """Voxel-lumped volumetric source J_p = -sigma grad Vm (sigma (E,3,3)): centres (D,3) and P (3D, N)."""
    if elements is not None:
        tets, sigma = tets[elements], sigma[elements]
    cen, a = lf.element_dipole_operator(points, tets, sigma)            # a (E, 4, 3)
    _, vol, _ = lf.element_geometry(points, tets)
    vid = _voxel_ids(cen, voxel)
    D = vid.max() + 1
    w = np.bincount(vid, weights=vol, minlength=D)
    centres = np.stack([np.bincount(vid, weights=cen[:, c] * vol, minlength=D) for c in range(3)], 1) / w[:, None]
    rows = (3 * vid[:, None, None] + np.arange(3)[None, None, :]).repeat(4, axis=1)   # (E, 4, 3)
    cols = np.broadcast_to(tets[:, :, None], rows.shape)
    P = sp.csr_matrix((a.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * D, points.shape[0]))
    return centres, P


def demean_on_surfaces(vm, tris, points):
    """vm (T, N) minus, per closed surface and per frame, its area-weighted mean over that surface's nodes.

    The EDL field does not change (a uniform layer on a closed surface has no external field), but voxel-lumped
    dipoles no longer have to cancel a large uniform part: at 9 mm voxels the resting or plateau layer otherwise
    leaves a spurious few-pT field (rest 3.8 pT rms, ST 5 pT on whole heart 01)."""
    from scipy.sparse.csgraph import connected_components
    n = points.shape[0]
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    _, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    p1, p2, p3 = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    area = np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1) / 2
    va = np.bincount(tris.ravel(), weights=np.repeat(area / 3, 3), minlength=n)
    nodes = np.unique(tris)
    out = np.array(vm, dtype=np.float64, copy=True)
    for c in np.unique(lab[nodes]):
        idx = nodes[lab[nodes] == c]
        w = va[idx] / va[idx].sum()
        out[:, idx] -= (out[:, idx] @ w)[:, None]
    return out


def isotropic_sigma(n_elements, value=1.0):
    return np.broadcast_to(value * np.eye(3), (n_elements, 3, 3)).copy()
