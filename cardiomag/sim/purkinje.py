"""Rule-based Purkinje conduction for the ventricles (shared by the whole-heart and ventricles-only models).

The original model ("endo_layer") made the whole endocardium (UVC transmural rho <= 0.05) a fast isotropic
layer started at two mid-septal roots. Its 12-lead ECG had a right-superior-posterior QRS axis and a
discordant T wave: the endocardium activated almost at once, so waves then swept circumferentially around
the LV along the fibres (high intracellular conductivity, strong dipoles), the RV contributed as much as
the LV free wall, and repolarisation ran base -> apex and endo -> epi.

"purkinje" (default since 2026-11):
  - fast endocardial layer (UVC rho <= rho_pk) only up to z_max_lv / z_max_rv (UVC apicobasal 0 = apex,
    1 = base), and on both septal surfaces up to z_max_sept, conducting at v_pk (mm/ms);
  - LV breakthrough sites after Durrer et al. (1970): central left septum, high anterior paraseptal, low
    posterior paraseptal (angles from the septal centre in the UVC rotational coordinate phi); the RV site
    at the anterior papillary muscle insertion, rv_delay later; each site jitters +-1 ms;
  - myocardial conduction velocities scaled by vl_scale / vt_scale;
  - (whole heart) APD = APD0 - apd_rho * rho - apd_z * (z - 0.5) - apd_at * (AT - AT_min): longer at the
    endocardium and the base, shorter for late activation, so repolarisation runs epi -> endo and
    apex -> base and the T wave is concordant.
  LBBB / RBBB remove that side's fast layer and sites.

The defaults were calibrated automatically (cardiomag.sim.calibrate_conduction: separable CMA-ES on six
healthy hearts, normal + LBBB + RBBB beats, against ECG norms, Durrer activation timing and the measured
PTB MCG maps) and checked on 14 more hearts (cardiomag.sim.conduction_check). They assume the tetrahedral
eikonal solver (default since 2026-12; recalibrated from the edge-graph optimum, runs/conduction/calib_fim).
vt_scale sits at its lower search bound (0.9, v_t = 0.18 mm/ms); z_max_sept at its upper bound.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

PK_DEFAULTS = dict(v_pk=2.3, z_max_lv=0.94, z_max_rv=0.81, z_max_sept=0.97, root_r=0.006, rho_pk=0.07,
                   vl_scale=1.42, vt_scale=0.9, apd_rho=10.3, apd_z=-30.7, apd_at=1.4,
                   lv_sites=[(0.0, 0.5, 0.0), (0.7, 0.65, 2.0), (-0.7, 0.33, 3.0)],   # (dphi, z, delay ms)
                   rv_site=(0.35, 8.6))                                               # (z, delay ms)


class PurkinjeMixin:
    """Needs: self.h, self.lv, self.rv (RV-only nodes), self.endo, self.z, self.rho, self.vent, self.cparams."""

    def _ventricle_masks(self):
        h = self.h
        lv_n, rv_only = np.flatnonzero(self.lv), np.flatnonzero(self.rv)
        d_to_rv = np.full(h.n_nodes, np.inf); d_to_rv[lv_n] = cKDTree(h.points[rv_only]).query(h.points[lv_n])[0]
        self.septum_rv = self.lv & (d_to_rv < 0.0025)                     # RV-facing septal surface
        self.septum_lv = self.lv & self.endo & (d_to_rv < 0.015)           # LV septal endocardium
        d_to_lv = np.full(h.n_nodes, np.inf); d_to_lv[rv_only] = cKDTree(h.points[lv_n]).query(h.points[rv_only])[0]
        self.rv_free = self.rv & (d_to_lv > 0.005)

    def _purkinje_setup(self):
        h = self.h
        self.pk = k = dict(PK_DEFAULTS, **self.cparams)
        phi, z = h.node_fields["phi"], self.z
        ps = phi[self.septum_lv]
        phi_s = float(np.arctan2(np.sin(ps).mean(), np.cos(ps).mean()))     # septal centre angle
        lv_endo = np.flatnonzero(self.endo & self.lv)
        dphi = np.angle(np.exp(1j * (phi[lv_endo] - phi_s)))
        mid = np.isfinite(z[lv_endo]) & (np.abs(z[lv_endo] - 0.5) < 0.15)
        plus = mid & (dphi > 0.4) & (dphi < 1.0); minus = mid & (dphi < -0.4) & (dphi > -1.0)
        sgn = 1.0 if h.points[lv_endo[plus], 2].mean() > h.points[lv_endo[minus], 2].mean() else -1.0   # + = anterior
        self.lv_sites = []
        for dp, zz, delay in k["lv_sites"]:
            cost = (np.angle(np.exp(1j * (dphi - sgn * dp))) * 30.0) ** 2 + ((z[lv_endo] - zz) * 80.0) ** 2   # ~mm
            c = h.points[lv_endo[np.nanargmin(cost)]]
            self.lv_sites.append((lv_endo[np.linalg.norm(h.points[lv_endo] - c, axis=1) < k["root_r"]], delay))
        rv_endo = np.flatnonzero(self.endo & self.rv_free)
        band = rv_endo[np.isfinite(z[rv_endo]) & (np.abs(z[rv_endo] - k["rv_site"][0]) < 0.05)]
        c = h.points[band[np.argmax(h.points[band, 2])]]                     # most anterior: papillary insertion
        self.rv_site = (rv_endo[np.linalg.norm(h.points[rv_endo] - c, axis=1) < k["root_r"]], k["rv_site"][1])
        zz = np.nan_to_num(z, nan=2.0)
        endo = self.endo if k["rho_pk"] <= 0.05 else (np.nan_to_num(self.rho, nan=2.0) <= k["rho_pk"]) & self.vent
        self.pk_lv = endo & self.lv & (zz < k["z_max_lv"]) & ~(self.septum_lv & (zz >= k["z_max_sept"]))
        self.pk_rv = (endo & self.rv & (zz < k["z_max_rv"])) | (self.septum_rv & (zz < k["z_max_sept"]))

    def _purkinje_activation(self, rng, t0, sides, vl, vt, vmask):
        """Stimuli, fast-layer mask, Purkinje speed and scaled velocities. sides: "both" | "lv" | "rv"
        (the side(s) whose bundle branch conducts)."""
        k = self.pk
        v_fast = k["v_pk"] * rng.uniform(0.9, 1.1)
        vl = np.where(vmask, vl * k["vl_scale"], vl); vt = np.where(vmask, vt * k["vt_scale"], vt)
        jit = lambda: rng.uniform(-1.0, 1.0)
        lv_roots = [(n, t0 + d + jit()) for n, d in self.lv_sites]
        rv_roots = [(self.rv_site[0], t0 + self.rv_site[1] + jit())]
        none = np.zeros_like(self.pk_lv)
        fast = (self.pk_lv if sides != "rv" else none) | (self.pk_rv if sides != "lv" else none)
        roots = {"both": lv_roots + rv_roots, "rv": rv_roots, "lv": lv_roots}[sides]
        return roots, fast, v_fast, vl, vt
