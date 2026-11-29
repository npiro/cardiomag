"""Physics-based inverse solvers: sensor field B (T, S) -> voxel current dipoles X (T, 3Km).

All solvers work on an anatomically constrained source space (the heart's voxels, `mask`) with the
point-dipole gain A (S, 3Km) in pT per nA m, and take the noise standard deviation sigma (pT).

    MNE      min ||A x - b||^2 + lam ||x||^2                       (minimum norm)
    wMNE     min ||A x - b||^2 + lam ||D^-1 x||^2, D = ||A_k||^-gamma (depth weighting)
    LORETA   min ||A x - b||^2 + lam ||(Lap (x) I3) D^-1 x||^2     (smoothest weighted solution)
    sLORETA  wMNE estimate standardised by its resolution (localisation map, rescaled to current)
    LCMV     unit-gain vector beamformer from the beat's data covariance
    L21      min 1/2||A D x - b||^2 + alpha sum_k ||x_k||_2        (group-sparse, FISTA, per frame)
    ECD      single moving equivalent current dipole (exhaustive scan over voxels, linear moment)

Tikhonov solvers share one closed form: with prior covariance C,
    x = C A^T (A C A^T + lam I)^-1 b,
and lam is set by Morozov's discrepancy principle, ||A x - b||^2 = tau * S * T * sigma^2 over the beat,
solved by bisection in the eigenbasis of A C A^T.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .grid import laplacian


def depth_weights(A, gamma=0.8):
    """Per-voxel column scale D_k = ||A_k||_F^-gamma (A: S x 3Km)."""
    n = np.linalg.norm(A.reshape(A.shape[0], -1, 3), axis=(0, 2))
    return np.repeat((n / n.max()) ** -gamma, 3)


def _discrepancy(s, beta, target, tau=1.0):
    """lam with sum_i sum_t (lam/(s_i+lam))^2 beta_it^2 = tau*target (bisection in log lam)."""
    e2 = (beta ** 2).sum(1)
    f = lambda lam: ((lam / (s + lam)) ** 2 * e2).sum()
    if f(1e-12 * s.max()) >= tau * target:
        return 1e-12 * s.max()
    lo, hi = np.log(1e-12 * s.max()), np.log(1e6 * s.max())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(np.exp(mid)) < tau * target else (lo, mid)
    return float(np.exp(0.5 * (lo + hi)))


class Solver:
    name = "base"

    def setup(self, A, centres, mask, grid):
        self.A, self.centres, self.mask, self.grid = A, centres, mask, grid
        return self

    def solve(self, B, sigma):
        raise NotImplementedError


class Tikhonov(Solver):
    """Generic Tikhonov with prior covariance C (dense P x P or diagonal vector)."""
    tau = 1.0

    def prior(self):
        return np.ones(self.A.shape[1])

    def setup(self, A, centres, mask, grid):
        super().setup(A, centres, mask, grid)
        C = self.prior()
        self.CA = (C[:, None] * A.T) if C.ndim == 1 else C @ A.T          # (P, S)
        G = A @ self.CA
        s, U = np.linalg.eigh(0.5 * (G + G.T))
        self.s, self.U = np.clip(s, 0, None), U
        return self

    def solve(self, B, sigma):
        beta = self.U.T @ B.T                                               # (S, T)
        lam = _discrepancy(self.s, beta, B.size * sigma ** 2, self.tau)
        self.lam = lam
        return (self.CA @ (self.U @ (beta / (self.s + lam)[:, None]))).T


class MNE(Tikhonov):
    name = "MNE"


class WMNE(Tikhonov):
    name = "wMNE"
    gamma = 0.8

    def prior(self):
        return depth_weights(self.A, self.gamma) ** 2


class LORETA(Tikhonov):
    name = "LORETA"
    gamma = 0.8
    eps = 1e-2

    def prior(self):
        D = depth_weights(self.A, self.gamma)
        L = sp.kron(laplacian(self.grid, self.mask), sp.eye(3)).toarray()
        Q = L.T @ L
        Q += self.eps * np.trace(Q) / Q.shape[0] * np.eye(Q.shape[0])
        C = np.linalg.inv(Q)
        return D[:, None] * C * D[None, :]


class SLORETA(WMNE):
    """sLORETA (Pascual-Marqui 2002) on the wMNE kernel: each voxel's 3-vector is standardised by its
    resolution block, s_k = R_kk^-1/2 x_k, then the map is rescaled so its total data fit matches the wMNE
    estimate (it is a localisation statistic, not a current; rescaling makes it comparable)."""
    name = "sLORETA"

    def solve(self, B, sigma):
        X = super().solve(B, sigma)
        Kmat = self.CA @ (self.U / (self.s + self.lam)) @ self.U.T             # (P, S)
        R = Kmat @ self.A
        P = R.shape[0] // 3
        Xs = np.empty_like(X)
        for k in range(P):
            blk = R[3 * k:3 * k + 3, 3 * k:3 * k + 3]
            w, V = np.linalg.eigh(0.5 * (blk + blk.T))
            inv_sqrt = V @ np.diag(np.where(w > 1e-9 * max(w.max(), 1e-30), w, np.inf) ** -0.5) @ V.T
            Xs[:, 3 * k:3 * k + 3] = X[:, 3 * k:3 * k + 3] @ inv_sqrt.T
        # least-squares amplitude so A @ Xs fits B as well as possible
        Y = Xs @ self.A.T
        a = (Y * B).sum() / max((Y * Y).sum(), 1e-30)
        return a * Xs


class LCMV(Solver):
    """Unit-gain vector LCMV beamformer; the beat's data covariance plus diagonal loading."""
    name = "LCMV"
    load = 0.05

    def solve(self, B, sigma):
        S = B.shape[1]
        Rd = B.T @ B / B.shape[0]
        Rd += (sigma ** 2 + self.load * np.trace(Rd) / S) * np.eye(S)
        Ri = np.linalg.inv(Rd)
        P = self.A.shape[1] // 3
        L = self.A.reshape(S, P, 3).transpose(1, 0, 2)                      # (P, S, 3)
        RiL = np.einsum("ij,pjc->pic", Ri, L)
        Gm = np.einsum("pic,pid->pcd", L, RiL)                              # (P,3,3), rank 2 for Bz
        Wt = np.einsum("pcd,pid->pci", np.linalg.pinv(Gm, rcond=1e-6), RiL)  # (P,3,S)
        return np.einsum("pci,ti->tpc", Wt, B).reshape(B.shape[0], -1)


class L21(Solver):
    """Group-sparse (one group = one voxel's 3-vector) per frame, depth-weighted, FISTA.
    alpha per frame by the discrepancy principle over a geometric grid of alpha / alpha_max."""
    name = "L21"
    iters = 250
    fracs = (0.6, 0.4, 0.25, 0.15, 0.08, 0.04, 0.02, 0.01)

    def setup(self, A, centres, mask, grid):
        super().setup(A, centres, mask, grid)
        self.D = depth_weights(A, 0.8)
        self.Aw = A * self.D[None, :]
        self.Lc = np.linalg.norm(self.Aw, 2) ** 2
        return self

    def _fista(self, Bm, alpha):
        Aw, P = self.Aw, self.Aw.shape[1]
        X = np.zeros((P, Bm.shape[1])); Y = X.copy(); t = 1.0
        for _ in range(self.iters):
            G = Y - Aw.T @ (Aw @ Y - Bm) / self.Lc
            g = G.reshape(P // 3, 3, -1)
            n = np.linalg.norm(g, axis=1, keepdims=True)
            Xn = (g * np.clip(1 - (alpha[None, None, :] / self.Lc) / np.maximum(n, 1e-30), 0, None)).reshape(P, -1)
            tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            Y = Xn + ((t - 1) / tn) * (Xn - X)
            X, t = Xn, tn
        return X

    def solve(self, B, sigma):
        Bm = B.T                                                            # (S, T)
        T, S = B.shape
        amax = np.linalg.norm((self.Aw.T @ Bm).reshape(-1, 3, T), axis=1).max(0)   # (T,)
        nf = len(self.fracs)
        Xall = self._fista(np.tile(Bm, nf), np.concatenate([f * amax for f in self.fracs]))
        Xall = Xall.reshape(-1, nf, T)
        res = np.linalg.norm((self.Aw @ Xall.reshape(Xall.shape[0], -1)).reshape(S, nf, T) - Bm[:, None, :], axis=0)
        ok = res <= np.sqrt(S) * sigma                                      # (nf, T)
        pick = np.where(ok.any(0), ok.argmax(0), nf - 1)                    # largest alpha that fits
        X = Xall[:, pick, np.arange(T)]
        return (X * self.D[:, None]).T


class ECD(Solver):
    """Single moving equivalent current dipole on the voxel grid (best linear fit per voxel)."""
    name = "ECD"

    def setup(self, A, centres, mask, grid):
        super().setup(A, centres, mask, grid)
        S = A.shape[0]
        P = A.shape[1] // 3
        L = A.reshape(S, P, 3).transpose(1, 0, 2)                           # (P,S,3)
        U, s, Vt = np.linalg.svd(L, full_matrices=False)                    # rank 2 (z silent)
        keep = s > 1e-9 * s.max()
        self.U = U * keep[:, None, :]
        self.pinv = np.einsum("pcj,pj,pij->pci", Vt.transpose(0, 2, 1), np.where(keep, 1 / np.where(keep, s, 1), 0), U)
        return self

    def solve(self, B, sigma):
        proj = np.einsum("psj,ts->tpj", self.U, B)                          # (T,P,3)
        best = (proj ** 2).sum(2).argmax(1)                                 # max explained energy
        X = np.zeros((B.shape[0], self.A.shape[1]))
        for t, k in enumerate(best):
            X[t, 3 * k:3 * k + 3] = self.pinv[k] @ B[t]
        return X


PHYSICS = {c.name: c for c in (MNE, WMNE, LORETA, SLORETA, LCMV, L21, ECD)}
