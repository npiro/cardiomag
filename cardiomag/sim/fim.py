"""Anisotropic eikonal activation on tetrahedra: fast iterative method (FIM) with exact simplex updates.

Solves  sqrt(grad T^T D grad T) = 1,  D = v_l^2 f f^T + v_t^2 (I - f f^T)  (per element, fibre f),
with stimuli T(x_k) = t_k. Unlike shortest paths on the edge graph (eikonal.EdgeGraph), the front may cross
an element anywhere, not only along its edges, so arrival times carry no zig-zag error and need no
global speed correction (GRAPH_FACTOR); local errors are O(h) and smooth instead of edge-pattern noise.

Local solver (Fu, Kirby & Whitaker 2013, SIAM J Sci Comput 35:C473): the arrival time at vertex a of a
tetrahedron is the minimum over points p of the opposite face of T(p) + |x_a - p|_M, M = D^-1, with T
linear on the face. Writing p = x_d + E lam, the stationary point has the closed form
    lam = Q^-1 (b - dist t),   dist^2 = (a^T M a - b^T Q^-1 b) / (1 - t^T Q^-1 t),
    Q = E^T M E,  b = E^T M (x_a - x_d),  t = (T_b - T_d, T_c - T_d),
valid when lam lies in the face and t^T Q^-1 t < 1 (the front crosses the face slower than it can travel).
Otherwise the minimum lies on an edge (same formula in 1D) or a vertex. The minimum over all valid
candidates is the update (the objective is convex, so an interior stationary point is the global minimum).

Iteration: a small C kernel (_fim_kernel.c, compiled on first use with the system C compiler into the cache
directory and loaded with ctypes) processes nodes in order of arrival time from a heap and re-queues any node
whose time decreases, so most nodes are finalised in one pass (~seconds for a 2M-element heart). Without a
compiler it falls back to vectorised NumPy Jacobi sweeps over the elements touching nodes whose time
decreased in the previous sweep (the FIM active list); same fixed point, ~100x slower.

Fast conducting layer (Purkinje-like endocardium, `fast_nodes`): tetrahedra whose four nodes are fast
conduct isotropically at v_fast; in addition every triangle and edge with all nodes fast is a 2D / 1D
element at v_fast, so a one-node-thick layer conducts as a surface (the edge graph's fast edges did the
same along edges only).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])     # target vertex a -> (b, c, d)
_KERNEL_SRC = Path(__file__).with_name("_fim_kernel.c")
_kernel = None


def _load_kernel():
    """Compile (once per source version) and load the C kernel; None if no compiler is available."""
    global _kernel
    if _kernel is not None:
        return _kernel or None
    try:
        from .. import paths
        src = _KERNEL_SRC.read_bytes()
        tag = hashlib.sha1(src + sys.platform.encode()).hexdigest()[:12]
        lib = paths.cache_dir("build") / f"fim_kernel_{tag}.so"
        if not lib.exists():
            tmp = lib.with_suffix(f".{os.getpid()}.tmp")
            cc = os.environ.get("CC", "cc")
            subprocess.run([cc, "-O3", "-shared", "-fPIC", "-o", str(tmp), str(_KERNEL_SRC), "-lm"],
                           check=True, capture_output=True)
            tmp.replace(lib)                                             # atomic: safe with parallel workers
        k = ctypes.CDLL(str(lib))
        i64, f64 = ctypes.c_int64, ctypes.c_double
        P = lambda t: np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
        k.fim_solve.restype = i64
        k.fim_solve.argtypes = [i64, P(np.float64),
                                i64, P(np.int64), P(np.float64), P(np.float64), P(np.float64), P(np.int64), P(np.int64),
                                i64, P(np.int64), P(np.int64), P(np.int64),
                                i64, P(np.int64), P(np.int64), P(np.int64),
                                f64, P(np.float64), f64]
        _kernel = k
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"fim: C kernel unavailable ({e!r}); using the NumPy solver (much slower)")
        _kernel = False
    return _kernel or None


def _csr(elems, n):
    """node -> element incidence (indptr, element ids)."""
    flat = elems.ravel()
    order = np.argsort(flat, kind="stable")
    counts = np.bincount(flat, minlength=n)
    indptr = np.concatenate([[0], np.cumsum(counts)])
    return indptr, (order // elems.shape[1]).astype(np.int64)


def _touching(indptr, eid, nodes, mark):
    """Element ids incident to any of `nodes` (unique), using the scratch boolean array `mark`."""
    if nodes.size == 0:
        return np.empty(0, np.int64)
    starts, ends = indptr[nodes], indptr[nodes + 1]
    cnt = ends - starts
    tot = int(cnt.sum())
    if tot == 0:
        return np.empty(0, np.int64)
    offs = np.repeat(starts - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
    e = eid[np.arange(tot) + offs]
    mark[e] = True
    out = np.flatnonzero(mark)
    mark[out] = False
    return out


def _mdot(u, v, fu, fv, al, be):
    """u^T M v with M = al I + be f f^T (fu = u.f, fv = v.f)."""
    return al * np.einsum("ij,ij->i", u, v) + be * fu * fv


def _vertex(Tu, xa, xu, f, al, be):
    r = xa - xu
    fr = np.einsum("ij,ij->i", r, f)
    return Tu + np.sqrt(np.maximum(_mdot(r, r, fr, fr, al, be), 0.0))


def _edge(Tu, Tw, xa, xu, xw, f, al, be):
    """Min over p on segment [x_w, x_u] of T(p) + |x_a - p|_M (interior stationary point only; ends are
    vertex updates). inf / nan where not valid."""
    e, a = xu - xw, xa - xw
    fe, fa = np.einsum("ij,ij->i", e, f), np.einsum("ij,ij->i", a, f)
    q = _mdot(e, e, fe, fe, al, be)
    bb = _mdot(e, a, fe, fa, al, be)
    aMa = _mdot(a, a, fa, fa, al, be)
    t = Tu - Tw
    s = t * t / q
    d = np.sqrt(np.maximum(aMa - bb * bb / q, 0.0) / (1.0 - s))
    lam = (bb - d * t) / q
    T = Tw + lam * t + d
    ok = (s < 1.0) & (lam > 0.0) & (lam < 1.0)
    return np.where(ok, T, np.inf)


def _face(Tb, Tc, Td, xa, xb, xc, xd, f, al, be):
    """Min over p in triangle (x_b, x_c, x_d) of T(p) + |x_a - p|_M, interior stationary point only."""
    e1, e2, a = xb - xd, xc - xd, xa - xd
    f1, f2, fa = (np.einsum("ij,ij->i", v, f) for v in (e1, e2, a))
    Q11, Q12, Q22 = _mdot(e1, e1, f1, f1, al, be), _mdot(e1, e2, f1, f2, al, be), _mdot(e2, e2, f2, f2, al, be)
    b1, b2 = _mdot(e1, a, f1, fa, al, be), _mdot(e2, a, f2, fa, al, be)
    aMa = _mdot(a, a, fa, fa, al, be)
    det = Q11 * Q22 - Q12 * Q12
    t1, t2 = Tb - Td, Tc - Td
    s = (Q22 * t1 * t1 - 2 * Q12 * t1 * t2 + Q11 * t2 * t2) / det
    bQb = (Q22 * b1 * b1 - 2 * Q12 * b1 * b2 + Q11 * b2 * b2) / det
    d = np.sqrt(np.maximum(aMa - bQb, 0.0) / (1.0 - s))
    y1, y2 = b1 - d * t1, b2 - d * t2
    l1, l2 = (Q22 * y1 - Q12 * y2) / det, (Q11 * y2 - Q12 * y1) / det
    T = Td + l1 * t1 + l2 * t2 + d
    ok = (s < 1.0) & (l1 > 0.0) & (l2 > 0.0) & (l1 + l2 < 1.0) & (det > 0)
    return np.where(ok, T, np.inf)


class TetEikonal:
    """Drop-in alternative to eikonal.EdgeGraph (same `solve` signature)."""

    method = "fim"

    def __init__(self, points_m, tets, fibres):
        self.x = np.asarray(points_m, float) * 1e3                       # mm
        self.tets = np.asarray(tets, np.int64)
        f = np.asarray(fibres, float)
        self.f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        self.n = self.x.shape[0]
        self.t_ptr, self.t_eid = _csr(self.tets, self.n)

    # ------------------------------------------------------------------ fast layer elements
    def _fast_elements(self, fast):
        nf = fast[self.tets].sum(1)
        cand = self.tets[nf >= 3]
        tris = []
        for face in _FACES:                                               # faces with 3 fast nodes
            tri = cand[:, face]
            tris.append(tri[fast[tri].all(1)])
        tris = np.unique(np.sort(np.concatenate(tris), axis=1), axis=0) if tris else np.empty((0, 3), np.int64)
        pairs = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        cand = self.tets[nf >= 2]
        edges = cand[:, pairs].reshape(-1, 2)
        edges = edges[fast[edges].all(1)]
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        return tris, edges

    # ------------------------------------------------------------------ solve
    def solve(self, vl_elem, vt_elem, stimuli, blocked_nodes=None, fast_nodes=None, v_fast=None, factor=None,
              tol=None, max_iter=100000, backend="auto"):
        """Activation times (ms) per node; inf where never reached. Same arguments as EdgeGraph.solve;
        `factor` multiplies all velocities (default 1: no graph correction is needed).
        backend: "auto" (C kernel if it compiles, else NumPy), "c" or "numpy"."""
        factor = 1.0 if factor is None else factor
        n = self.n
        vl = np.asarray(vl_elem, float) * factor
        vt = np.asarray(vt_elem, float) * factor
        good = np.isfinite(vl) & np.isfinite(vt) & (vl > 0) & (vt > 0)
        if blocked_nodes is not None:
            good &= ~blocked_nodes[self.tets].any(1)
        al = np.where(good, 1.0 / np.where(good, vt, 1.0) ** 2, np.nan)
        be = np.where(good, 1.0 / np.where(good, vl, 1.0) ** 2, np.nan) - al
        tris = edges = np.empty((0, 3), np.int64)
        if fast_nodes is not None and v_fast:
            fast = np.asarray(fast_nodes, bool)
            if blocked_nodes is not None:
                fast = fast & ~blocked_nodes
            all4 = fast[self.tets].all(1) & good
            al = np.where(all4, 1.0 / (v_fast * factor) ** 2, al)
            be = np.where(all4, 0.0, be)
            tris, edges = self._fast_elements(fast)
            a_fast = 1.0 / (v_fast * factor) ** 2
        T = np.full(n, np.inf)
        for nodes, onset in stimuli:
            nodes = np.asarray(nodes, np.int64)
            if blocked_nodes is not None:
                nodes = nodes[~blocked_nodes[nodes]]
            np.minimum.at(T, nodes, float(onset))
        kern = _load_kernel() if backend in ("auto", "c") else None
        if backend == "c" and kern is None:
            raise RuntimeError("fim: C kernel unavailable")
        if kern is not None:
            tris = np.ascontiguousarray(tris, np.int64).reshape(-1, 3)
            edges = np.ascontiguousarray(edges, np.int64).reshape(-1, 2)
            rp, ri = _csr(tris, n) if tris.size else (np.zeros(n + 1, np.int64), np.zeros(1, np.int64))
            ep, ei = _csr(edges, n) if edges.size else (np.zeros(n + 1, np.int64), np.zeros(1, np.int64))
            af = a_fast if edges.size or tris.size else 0.0
            pops = kern.fim_solve(n, np.ascontiguousarray(self.x), self.tets.shape[0], np.ascontiguousarray(self.tets),
                                  np.ascontiguousarray(al), np.ascontiguousarray(be), np.ascontiguousarray(self.f),
                                  self.t_ptr, self.t_eid,
                                  tris.shape[0], tris if tris.size else np.zeros((1, 3), np.int64), rp, ri,
                                  edges.shape[0], edges if edges.size else np.zeros((1, 2), np.int64), ep, ei,
                                  float(af), T, 1e-9 if tol is None else float(tol))
            if pops < 0:
                raise MemoryError("fim: kernel allocation failed")
            self.iterations = int(pops)
            return T
        return self._solve_numpy(T, al, be, good, tris, edges, a_fast if (tris.size or edges.size) else 0.0,
                                 1e-4 if tol is None else tol, max_iter)

    def _solve_numpy(self, T, al, be, tet_ok, tris, edges, a_fast, tol, max_iter):
        n = self.n
        has_fast = tris.shape[0] > 0 or edges.shape[0] > 0
        if has_fast:
            tr_ptr, tr_eid = _csr(tris, n) if tris.shape[0] else (np.zeros(n + 1, np.int64), np.empty(0, np.int64))
            ed_ptr, ed_eid = _csr(edges, n) if edges.shape[0] else (np.zeros(n + 1, np.int64), np.empty(0, np.int64))
            tr_mark, ed_mark = np.zeros(tris.shape[0], bool), np.zeros(edges.shape[0], bool)
        T = T.copy()
        active = np.flatnonzero(np.isfinite(T))
        mark = np.zeros(self.tets.shape[0], bool)
        x, f = self.x, self.f
        it = 0
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            while active.size and it < max_iter:
                it += 1
                new = T.copy()
                te = _touching(self.t_ptr, self.t_eid, active, mark)
                te = te[tet_ok[te]]
                if te.size:
                    nod = self.tets[te]                                   # (m, 4)
                    X, TT = x[nod], T[nod]
                    F, A, B = f[te], al[te], be[te]
                    for a, (b, c, d) in enumerate(_FACES):
                        xa, xb, xc, xd = X[:, a], X[:, b], X[:, c], X[:, d]
                        Tb, Tc, Td = TT[:, b], TT[:, c], TT[:, d]
                        cand = np.minimum.reduce([
                            _face(Tb, Tc, Td, xa, xb, xc, xd, F, A, B),
                            _edge(Tb, Tc, xa, xb, xc, F, A, B), _edge(Tb, Td, xa, xb, xd, F, A, B),
                            _edge(Tc, Td, xa, xc, xd, F, A, B),
                            _vertex(Tb, xa, xb, F, A, B), _vertex(Tc, xa, xc, F, A, B), _vertex(Td, xa, xd, F, A, B)])
                        cand = np.where(np.isnan(cand), np.inf, cand)
                        np.minimum.at(new, nod[:, a], cand)
                if has_fast:
                    tr = _touching(tr_ptr, tr_eid, active, tr_mark) if tris.shape[0] else np.empty(0, np.int64)
                    if tr.size:
                        nod = tris[tr]
                        X, TT = x[nod], T[nod]
                        F = np.zeros((tr.size, 3)); A = np.full(tr.size, a_fast); B = np.zeros(tr.size)
                        for a, (b, c) in enumerate([(1, 2), (0, 2), (0, 1)]):
                            xa, xb, xc = X[:, a], X[:, b], X[:, c]
                            cand = np.minimum.reduce([_edge(TT[:, b], TT[:, c], xa, xb, xc, F, A, B),
                                                      _vertex(TT[:, b], xa, xb, F, A, B), _vertex(TT[:, c], xa, xc, F, A, B)])
                            np.minimum.at(new, nod[:, a], np.where(np.isnan(cand), np.inf, cand))
                    ed = _touching(ed_ptr, ed_eid, active, ed_mark) if edges.shape[0] else np.empty(0, np.int64)
                    if ed.size:
                        u, w = edges[ed, 0], edges[ed, 1]
                        L = np.linalg.norm(x[u] - x[w], axis=1) * np.sqrt(a_fast)
                        np.minimum.at(new, u, T[w] + L)
                        np.minimum.at(new, w, T[u] + L)
                active = np.flatnonzero(new < T - tol)
                T = new
        self.iterations = it
        return T
