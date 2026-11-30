"""Source space for MCG inverse problems: a fixed regular grid of current dipoles in the body frame.

Every heart is expressed on the same box grid (origin at the ventricular centroid, see
`load_whole_heart`), so reconstructions, ground truth and learned models share one index space.
Voxel k carries a current dipole m_k (3 components, A m); vectors are flattened as x[3k + c].

Gain (lead field of a point dipole, normal field component, flat chest):
    B_s = sum_k L_sk . m_k,   L_sk = mu0/4pi (R_sk x n_s) / |R_sk|^3,   R_sk = r_s - c_k
Note L_sk . e_z = 0 when n_s = e_z: currents normal to the chest are magnetically silent for a
normal-component (Bz) array. They are not recoverable from such data without a prior.

Ground truth: the element dipoles m_e = sum_k a_ek Vm_k of the simulation, summed per voxel
(J = M @ Vm with a sparse lumping matrix M), i.e. the exact total current in each voxel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..physics import leadfield as lf

MU0_4PI = lf.MU0_4PI


@dataclass(frozen=True)
class SourceGrid:
    lo_mm: tuple = (-105.0, -55.0, -85.0)   # box corner (left, superior, anterior), mm
    shape: tuple = (17, 14, 15)              # voxels along x, y, z
    spacing_mm: float = 10.0

    @property
    def h(self):
        return self.spacing_mm * 1e-3

    @property
    def n(self):
        return int(np.prod(self.shape))

    def centres(self):
        """(K, 3) voxel centres, m, C order over (x, y, z)."""
        ax = [(np.arange(s) + 0.5) * self.h + lo * 1e-3 for s, lo in zip(self.shape, self.lo_mm)]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    def index(self, pts):
        """Voxel id of each point (m), -1 outside the box."""
        ijk = np.floor((pts - np.array(self.lo_mm) * 1e-3) / self.h).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=1)
        idx = np.full(pts.shape[0], -1, np.int64)
        idx[ok] = np.ravel_multi_index(ijk[ok].T, self.shape)
        return idx

    def to_dict(self):
        return dict(lo_mm=list(self.lo_mm), shape=list(self.shape), spacing_mm=self.spacing_mm)

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(d["lo_mm"]), tuple(d["shape"]), float(d["spacing_mm"]))


def gain(centres, sensors, normals, model="primary"):
    """A (S, 3K): B = A @ x for dipoles x (A m) at `centres`; T per A m.

    model="primary": Biot-Savart of the primary current only (exact for the component normal to a flat
    chest, i.e. Bz). model="halfspace": exact external field of a homogeneous half-space conductor bounded
    by the chest plane (normal +z), any sensor orientation, volume currents included. Above the plane the
    field derives from a potential fixed by Bz (which the volume currents do not change), giving
        B = -(mu0/4pi) grad[ (p_x Y - p_y X) / (R (R + Z)) ],   (X, Y, Z) = sensor - dipole,
    so dipoles normal to the chest are silent in every component. Both models agree exactly for Bz.
    """
    R = sensors[:, None, :] - centres[None]
    L = lf.dipole_kernel(R, normals[:, None, :], model)
    return L.reshape(sensors.shape[0], -1)


def lumping(grid: SourceGrid, points, tets, sigma, region=None):
    """Sparse M (3K, N) with x = M @ Vm (exact voxel-summed current dipoles), the voxel mask (K,)
    and the majority tissue region per voxel (K,), -1 = empty."""
    centroid, a = lf.element_dipole_operator(points, tets, sigma)       # (E,3), (E,4,3)
    vid = grid.index(centroid)
    if (vid < 0).any():
        raise ValueError(f"{(vid < 0).sum()} elements outside the source box; enlarge SourceGrid")
    E = tets.shape[0]
    rows = (3 * vid[:, None, None] + np.arange(3)[None, None, :]).repeat(4, axis=1)   # (E,4,3)
    cols = np.broadcast_to(tets[:, :, None], (E, 4, 3))
    M = sp.csr_matrix((a.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * grid.n, points.shape[0]))
    _, vol, _ = lf.element_geometry(points, tets)
    occ = np.bincount(vid, weights=vol, minlength=grid.n)
    mask = occ > 0.02 * grid.h ** 3                   # >= 2% of the voxel volume is myocardium
    reg = np.full(grid.n, -1)
    if region is not None:
        nreg = int(region.max()) + 1
        w = np.zeros((grid.n, nreg))
        for r in range(nreg):
            w[:, r] = np.bincount(vid, weights=vol * (region == r), minlength=grid.n)
        reg = np.where(occ > 0, w.argmax(1), -1)
    return M, mask, reg


def node_voxels(grid: SourceGrid, points):
    return grid.index(points)


def laplacian(grid: SourceGrid, mask):
    """Graph Laplacian (Km, Km) over 6-neighbours inside the mask (Neumann at the mask boundary)."""
    K = grid.n
    keep = np.flatnonzero(mask)
    pos = np.full(K, -1)
    pos[keep] = np.arange(keep.size)
    ijk = np.array(np.unravel_index(keep, grid.shape)).T
    r, c = [], []
    for d in np.eye(3, dtype=int):
        nb = ijk + d
        ok = np.all(nb < np.array(grid.shape), axis=1)
        j = np.full(keep.size, -1)
        j[ok] = pos[np.ravel_multi_index(nb[ok].T, grid.shape)]
        sel = j >= 0
        r += [np.arange(keep.size)[sel], j[sel]]
        c += [j[sel], np.arange(keep.size)[sel]]
    r, c = np.concatenate(r), np.concatenate(c)
    Adj = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(keep.size, keep.size))
    return sp.diags(np.asarray(Adj.sum(1)).ravel()) - Adj
