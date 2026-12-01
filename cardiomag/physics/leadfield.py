"""Linear map from nodal membrane voltage to magnetic field at sensors.

Primary current per tetrahedron:  J_e = -sigma_e grad(Vm)  (piecewise-linear Vm -> constant gradient)
Element current dipole:           m_e = vol_e J_e = sum_k a_ek Vm_k,  a_ek = -vol_e sigma_e g_ek
Field component along n_s:        B_s = mu0/4pi sum_e (m_e x R_se)/|R_se|^3 . n_s
                                      = sum_e m_e . L_se,   L_se = mu0/4pi (R_se x n_s)/|R_se|^3
=> B = W @ Vm  with  W[s, k] = sum_{e containing k} L_se . a_ek

For a flat (half-space) chest, the component normal to the chest is exact from the primary current
alone. Tangential components include the volume currents through the exact half-space kernel
(`dipole_kernel`): above the chest the field derives from a potential fixed by Bz, so
    B = -(mu0/4pi) grad[ (p_x Y - p_y X) / (R (R + Z)) ],   (X, Y, Z) = sensor - dipole,
and dipoles normal to the chest are silent in every component. (Before 2026-11 the tangential components
were primary-only Biot-Savart, wrong by up to a factor ~2.)

Conductivity (effective, calibrated): sigma_il = K_CAL * 0.174 S/m everywhere (uniform mode);
sigma_it from the region's CV ratio, sigma_it = sigma_il (v_t/v_l)^2. K_CAL = 0.33 was calibrated
against the measured PTB P-wave over the four biatrial patients (Analysis/calibrate_sigma.py).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

MU0_4PI = 1e-7
SIGMA_IL_PHYS = 0.174   # S/m (openCARP default g_il)
K_CAL = 0.33            # effective amplitude calibration (see module docstring)
# Ventricular amplitude factor (relative to K_CAL). Without it the simulated QRS/P field ratio is far below the
# measured 15.6 (median of PTB + 7 Kiel recordings, a model-free ratio). It was 5.9 for the original
# conduction model (fast whole-endocardium layer); with the calibrated Purkinje model (cardiomag.sim.purkinje,
# 2026-11) the QRS/P ratio drops by a further factor 1.24 on healthy hearts 01-12, so K_VENT = 5.9 x 1.24.
# Dipole cancellation from synchronous activation is therefore not the cause; candidates are the atrial
# amplitude (K_CAL from four atrial models), the template action potential and the flat-chest volume conductor.
K_VENT = 7.3


def element_geometry(points, tets):
    """Returns centroids (E,3), volumes (E,), shape-function gradients g (E,4,3)."""
    p0 = points[tets[:, 0]]
    D = np.stack([points[tets[:, i]] - p0 for i in (1, 2, 3)], axis=2)  # columns = edges
    det = np.linalg.det(D)
    vol = np.abs(det) / 6.0
    good = vol > 0
    Minv = np.zeros_like(D)
    Minv[good] = np.linalg.inv(np.transpose(D[good], (0, 2, 1)))  # grad = Minv @ (V1-V0, V2-V0, V3-V0)
    g = np.zeros((tets.shape[0], 4, 3))
    g[:, 1:, :] = np.transpose(Minv, (0, 2, 1))
    g[:, 0, :] = -g[:, 1:, :].sum(axis=1)
    centroid = points[tets].mean(axis=1)
    return centroid, vol, g


def conductivity_tensors(fibres, region, region_names, cv, k_cal=K_CAL, scale=None, region_scale=None):
    """(E,3,3) intracellular conductivity tensors. `scale` (E,) multiplies sigma (e.g. 0 in scar);
    `region_scale` {region name: factor} (e.g. K_VENT for LV/RV)."""
    sl = np.full(region.shape, k_cal * SIGMA_IL_PHYS)
    for idx, name in region_names.items():
        if region_scale and name in region_scale:
            sl[region == idx] *= region_scale[name]
    ratio = np.ones(region.shape)
    for idx, name in region_names.items():
        vl, vt = cv[name]
        ratio[region == idx] = (vt / vl) ** 2
    st = sl * ratio
    if scale is not None:
        sl, st = sl * scale, st * scale
    f = fibres
    return st[:, None, None] * np.eye(3)[None] + (sl - st)[:, None, None] * f[:, :, None] * f[:, None, :]


def element_dipole_operator(points, tets, sigma):
    """a (E,4,3): element dipole moment m_e = sum_k a[e,k] * Vm[tets[e,k]]  (A m per V)."""
    centroid, vol, g = element_geometry(points, tets)
    a = -vol[:, None, None] * np.einsum("eij,ekj->eki", sigma, g)
    return centroid, a


def dipole_kernel(R, n, model="halfspace"):
    """L (..., 3) with B . n = L . p (T per A m) for a current dipole p at offset R = sensor - dipole (m).
    model "halfspace": homogeneous conductor below the chest plane (normal +z), volume currents included,
    exact for every component. model "primary": Biot-Savart of the primary current only (equal for Bz)."""
    if model == "primary":
        return MU0_4PI * np.cross(R, n) / (np.linalg.norm(R, axis=-1) ** 3)[..., None]
    X, Y, Z = R[..., 0], R[..., 1], R[..., 2]
    r = np.sqrt(X * X + Y * Y + Z * Z)
    K = r * (r + Z)
    dK = np.stack([2 * X + Z * X / r, 2 * Y + Z * Y / r, 2 * Z + r + Z * Z / r], -1)
    nb = np.broadcast_to(n, R.shape)
    out = np.zeros(R.shape)
    for c, gq, q in ((0, (0.0, 1.0, 0.0), Y), (1, (-1.0, 0.0, 0.0), -X)):       # Q = p_x Y - p_y X
        grad = np.asarray(gq) / K[..., None] - (q / K ** 2)[..., None] * dK
        out[..., c] = -MU0_4PI * (grad * nb).sum(-1)
    return out


def node_leadfield(points, tets, sigma, sensors, normals, n_nodes=None, chunk=60000, elements=None):
    """W (S, N) [T/V]: B_s = W @ Vm (Vm in volts). `elements` restricts the sum (e.g. scar subtraction)."""
    n_nodes = n_nodes or points.shape[0]
    if elements is not None:
        tets, sigma = tets[elements], sigma[elements]
    centroid, a = element_dipole_operator(points, tets, sigma)
    S = sensors.shape[0]
    W = np.zeros((S, n_nodes))
    for i in range(0, tets.shape[0], chunk):
        sl = slice(i, i + chunk)
        R = sensors[:, None, :] - centroid[None, sl, :]          # (S,Ec,3)
        L = dipole_kernel(R, normals[:, None, :])                 # (S,Ec,3), exact half-space
        C = np.einsum("sei,eki->sek", L, a[sl])                    # (S,Ec,4)
        Ec = C.shape[1]
        P = sp.csr_matrix((np.ones(4 * Ec), (np.arange(4 * Ec), tets[sl].ravel())), shape=(4 * Ec, n_nodes))
        W += (P.T @ C.reshape(S, 4 * Ec).T).T
    return W


def dipole_operator_total(points, tets, sigma, n_nodes=None):
    """Q (3, N): total current dipole P = Q @ Vm  (A m per V)."""
    n_nodes = n_nodes or points.shape[0]
    _, a = element_dipole_operator(points, tets, sigma)
    Q = np.zeros((3, n_nodes))
    for k in range(4):
        for c in range(3):
            Q[c] += np.bincount(tets[:, k], weights=a[:, k, c], minlength=n_nodes)
    return Q


def voxel_moments(points, tets, sigma, vm_frames, voxel=0.006):
    """Lump element dipoles into voxels for compact export (viewer). Returns centres (V,3), m (T,V,3)."""
    centroid, a = element_dipole_operator(points, tets, sigma)
    key = np.floor(centroid / voxel).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.ravel()
    nv = vid.max() + 1
    _, vol, _ = element_geometry(points, tets)
    w = np.bincount(vid, weights=vol, minlength=nv)
    centres = np.stack([np.bincount(vid, weights=centroid[:, c] * vol, minlength=nv) for c in range(3)], 1) / w[:, None]
    m = np.zeros((vm_frames.shape[0], nv, 3))
    for t in range(vm_frames.shape[0]):
        v = vm_frames[t][tets]                                      # (E,4)
        me = np.einsum("eki,ek->ei", a, v)
        for c in range(3):
            m[t, :, c] = np.bincount(vid, weights=me[:, c], minlength=nv)
    return centres, m


def sigma_for(h, scale=None):
    """Conductivity tensors of a HeartMesh, including its per-region factors."""
    return conductivity_tensors(h.fibres, h.region, h.region_names, h.cv, scale=scale,
                                region_scale=getattr(h, "sigma_region_scale", None))
