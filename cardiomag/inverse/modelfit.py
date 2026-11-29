"""Model-based inversion: fit the electrophysiological simulator itself to the measured field.

With the patient's anatomy known (imaging), the current field is parameterised by the activation model
(eikonal + conduction system + APD, cardiomag.sim.whole_heart) instead of free voxel currents. We draw a
library of candidate beats theta_j over the scenario classes and parameter priors, compute each
candidate's voxel currents x_j(t) = M Vm_j(t) and its predicted field A x_j(t) with the voxel gain
(not the exact element model used to make the data), then for each candidate fit a time shift tau and
an amplitude a by least squares:
    r_j = min_{tau, a} || b(t) - a A x_j(t - tau) ||^2
and return the posterior-weighted mean  x = sum_j w_j a_j x_j(t - tau_j),
    w_j ~ exp(-(r_j - r_min) / (2 sigma^2 kappa)),
with kappa = T*S / effective dof (a tempering factor that accounts for model error; see `temper`).

Unlike the linear methods this recovers currents the array cannot see (z components, cancelling
walls) - but only to the extent the simulator's model class contains the true heart. Here the test
beats come from the same simulator family (different random parameters), so the results are an upper
bound for this approach; with real hearts, model mismatch would dominate.
"""
from __future__ import annotations

import numpy as np

from ..physics import leadfield as lf
from ..sim import whole_heart as wh
from .grid import SourceGrid, lumping


class ModelFit:
    name = "ModelFit"

    def __init__(self, per_class=6, classes=None, shifts_ms=(-16, -12, -8, -4, 0, 4, 8, 12, 16), temper=200.0,
                 seed=12345):
        self.per_class, self.classes = per_class, classes or wh.WHOLE_CLASSES
        self.shifts, self.temper, self.seed = shifts_ms, temper, seed

    def build(self, cid, grid: SourceGrid, t_ms, A, mask):
        """Simulate the candidate library for heart `cid` (anatomy assumed known)."""
        h = wh.load_whole_heart("healthy", cid)
        sim = wh.WholeHeartSimulator(h)
        sig = lf.sigma_for(h)
        M, m2, _ = lumping(grid, h.points, h.tets, sig)
        assert (m2 == mask).all()
        keep = np.flatnonzero(np.repeat(mask, 3))
        M = M[keep]
        rng = np.random.default_rng(self.seed + int(cid))
        X, labels = [], []
        for lab in self.classes:
            for _ in range(self.per_class):
                act = sim.sample(lab, rng)
                Mb = M
                if (act.sigma_scale < 1).any():
                    Mb = lumping(grid, h.points, h.tets, lf.sigma_for(h, scale=act.sigma_scale))[0][keep]
                J = np.zeros((t_ms.size, keep.size))
                for i in range(0, t_ms.size, 32):
                    vm = (wh.vm_full(act.at_ms, act.rt_ms, t_ms[i:i + 32]) * 1e-3).astype(np.float64)
                    J[i:i + 32] = (Mb @ vm.T).T * 1e9                         # nA m
                X.append(J.astype(np.float32)); labels.append(lab)
        self.X, self.labels, self.A, self.dt = np.stack(X), labels, A, float(t_ms[1] - t_ms[0])
        self.Bp = np.einsum("jtp,sp->jts", self.X, A)                        # predicted fields (J, T, S)
        return self

    def setup(self, *a, **k):
        return self

    @staticmethod
    def _shift(Y, n):
        if n == 0:
            return Y
        Z = np.zeros_like(Y)
        if n > 0:
            Z[n:] = Y[:-n]
        else:
            Z[:n] = Y[-n:]
        return Z

    def solve(self, B, sigma):
        best = []
        for j in range(self.X.shape[0]):
            for s in self.shifts:
                n = int(round(s / self.dt))
                P = self._shift(self.Bp[j], n)
                a = float((P * B).sum() / max((P * P).sum(), 1e-30))
                a = max(a, 0.0)
                r = float(((B - a * P) ** 2).sum())
                best.append((r, j, n, a))
        best.sort()
        r0 = best[0][0]
        # one entry per candidate (its best shift)
        seen, terms = set(), []
        for r, j, n, a in best:
            if j in seen:
                continue
            seen.add(j)
            terms.append((r, j, n, a))
        w = np.array([np.exp(-(r - r0) / (2 * sigma ** 2 * self.temper)) for r, _, _, _ in terms])
        w /= w.sum()
        X = np.zeros(self.X.shape[1:], np.float64)
        for wi, (r, j, n, a) in zip(w, terms):
            if wi > 1e-4:
                X += wi * a * self._shift(self.X[j], n)
        self.posterior = {self.labels[j]: 0.0 for _, j, _, _ in terms}
        for wi, (_, j, _, _) in zip(w, terms):
            self.posterior[self.labels[j]] += float(wi)
        return X
