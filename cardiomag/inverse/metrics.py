"""Metrics comparing a reconstructed current field with the simulated one (both on the source grid).

X, Xh : (T, Km, 3) voxel current dipoles (any common unit), centres (Km, 3) in m.
Frames are restricted to "active" ones (||X(t)|| > 1% of the beat's peak) and frame averages are
weighted by the true energy ||X(t)||^2, so baseline frames do not dominate.

    rel_err       ||Xh - X||_F / ||X||_F                       (all three components)
    rel_err_xy    same on the chest-parallel components; Bz arrays cannot see currents along z
    cc, cc_xy     uncentred correlation <Xh, X> / (||Xh|| ||X||)
    loc_err_mm    distance between the energy centroids of |Xh|^2 and |X|^2 per frame
    peak_err_mm   distance between the voxels of max |Xh| and max |X|
    sd_mm         spatial dispersion of |Xh|^2 around the true peak
    dip_ang_deg   angle between the total (heart-vector) moments, chest-parallel part
    region_cc     Pearson correlation of per-chamber energy time courses (LV, RV, LA, RA), mean
    at_err_ms     activation mapping: per voxel, time of max |Xh| during depolarisation vs the voxel's
                  mean activation time (median |error| over voxels); at_err_oracle_ms is the same
                  for the true field (the floor of this estimator)
    rel_err_xy_20mm / _40mm, cc_xy_20mm / _40mm: the same after summing dipoles in 20 / 40 mm blocks
                  (which spatial scales the array resolves)
    + rel_err_xy / loc_err_mm restricted to the P, QRS and T windows.
"""
from __future__ import annotations

import numpy as np


def _w(X):
    e = (X ** 2).sum((1, 2))
    act = e > 1e-4 * e.max()                      # |X| > 1% of peak
    return act, e


def _cc(a, b):
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-30))


def _loc(Xh, X, c, act, e):
    def centroid(Y):
        p = (Y ** 2).sum(2)
        return (p @ c) / np.maximum(p.sum(1, keepdims=True), 1e-30)
    d = np.linalg.norm(centroid(Xh[act]) - centroid(X[act]), axis=1) * 1e3
    return float((d * e[act]).sum() / e[act].sum())


def _peak_times(Y, t, t_end):
    sel = t <= t_end
    return t[sel][np.argmax(np.linalg.norm(Y[sel], axis=2), axis=0)]


def compare(Xh, X, centres, t_ms, phase=None, region=None, vat=None):
    Xh = Xh.reshape(X.shape)
    act, e = _w(X)
    A, Ah = X[act], Xh[act]
    m = {}
    m["rel_err"] = float(np.linalg.norm(Ah - A) / np.linalg.norm(A))
    m["rel_err_xy"] = float(np.linalg.norm(Ah[..., :2] - A[..., :2]) / np.linalg.norm(A[..., :2]))
    m["cc"], m["cc_xy"] = _cc(Ah, A), _cc(Ah[..., :2], A[..., :2])
    m["loc_err_mm"] = _loc(Xh, X, centres, act, e)
    ph = np.linalg.norm(Xh[act], axis=2).argmax(1)
    pt = np.linalg.norm(X[act], axis=2).argmax(1)
    w = e[act] / e[act].sum()
    m["peak_err_mm"] = float((np.linalg.norm(centres[ph] - centres[pt], axis=1) * 1e3 * w).sum())
    ph2 = (Xh[act] ** 2).sum(2)
    d2 = ((centres[None] - centres[pt][:, None]) ** 2).sum(2)
    m["sd_mm"] = float((np.sqrt((ph2 * d2).sum(1) / np.maximum(ph2.sum(1), 1e-30)) * 1e3 * w).sum())
    P, Ph = X[act].sum(1)[:, :2], Xh[act].sum(1)[:, :2]
    cosang = (P * Ph).sum(1) / np.maximum(np.linalg.norm(P, axis=1) * np.linalg.norm(Ph, axis=1), 1e-30)
    m["dip_ang_deg"] = float((np.degrees(np.arccos(np.clip(cosang, -1, 1))) * w).sum())
    for mm in (20, 40):                                   # resolvable scale: sum dipoles in mm-sized blocks
        _, blk = np.unique(np.floor(centres * 1e3 / mm).astype(int), axis=0, return_inverse=True)
        blk = blk.ravel()
        nb = blk.max() + 1
        Ab = np.stack([np.stack([np.bincount(blk, weights=Y[:, c], minlength=nb) for c in range(2)], 1)
                       for Y in A], 0)
        Ahb = np.stack([np.stack([np.bincount(blk, weights=Y[:, c], minlength=nb) for c in range(2)], 1)
                        for Y in Ah], 0)
        m[f"rel_err_xy_{mm}mm"] = float(np.linalg.norm(Ahb - Ab) / np.linalg.norm(Ab))
        m[f"cc_xy_{mm}mm"] = _cc(Ahb, Ab)
    if region is not None:
        ccs = []
        for r in range(4):
            sel = region == r
            if sel.sum() < 3:
                continue
            a = (X[:, sel] ** 2).sum((1, 2)); b = (Xh[:, sel] ** 2).sum((1, 2))
            if a.std() > 0 and b.std() > 0:
                ccs.append(np.corrcoef(a, b)[0, 1])
        m["region_cc"] = float(np.mean(ccs)) if ccs else float("nan")
    if phase is not None:
        p_on, his, qrs_end, t_end = phase
        win = {"P": (p_on, his), "QRS": (his, qrs_end + 10), "T": (qrs_end + 10, t_end + 40)}
        for k, (a, b) in win.items():
            sel = (t_ms >= a) & (t_ms < b) & act
            if sel.sum() < 2:
                continue
            m[f"rel_err_xy_{k}"] = float(np.linalg.norm(Xh[sel][..., :2] - X[sel][..., :2]) / np.linalg.norm(X[sel][..., :2]))
            m[f"loc_err_mm_{k}"] = _loc(Xh[sel], X[sel], centres, np.ones(sel.sum(), bool), e[sel])
        if vat is not None:
            ok = np.isfinite(vat) & (np.linalg.norm(X, axis=2).max(0) > 0.05 * np.linalg.norm(X, axis=2).max())
            te = qrs_end + 10
            m["at_err_ms"] = float(np.median(np.abs(_peak_times(Xh[:, ok], t_ms, te) - vat[ok])))
            m["at_err_oracle_ms"] = float(np.median(np.abs(_peak_times(X[:, ok], t_ms, te) - vat[ok])))
    return m
