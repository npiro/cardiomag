"""Build the standalone interactive viewer (single HTML file, no external dependencies).

    cardiomag-viewer --out viewer/cardiomag_viewer.html [--quick]

Embedded per simulated source (gzip + base64, decoded in the browser):
  - display nodes (subsample) with Vm per frame (uint8),
  - current dipole moments lumped into voxels (int16 + scale) -> the browser computes B for ANY
    sensor array the user places (Biot-Savart from the voxel dipoles, normal or tangential component),
  - chest surface (anterior skin height map) for placing the array.
  - anomaly: where the anomaly is (cardiomag.sim.anomaly.describe; null for healthy beats), for the pins and the
    side-by-side comparison with the healthy beat.
Measured sources (PTB 49-ch SQUID, Kiel 36-pos OPM) carry their median beats on their layouts.
Ventricle and whole-heart beats also carry two optional models (switchable in the viewer):
  - the equivalent double layer (EDL, ECGSIM-style, k = 0.4) as voxel dipoles in the same format,
  - the surface potentials of a synthetic torso with lungs (cardiomag.physics.bem / thorax) for both source models,
    as coefficients on one orthonormal basis per heart (DATA.torsos); the browser adds the volume-current field
    (Geselowitz) for any array placement and reads the ECG off the torso surface.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from ..io import hearts as H
from ..io import meshio
from ..io.mcg import load_kiel, load_ptb
from ..physics import bem as BEM
from ..physics import ecg as ECG
from ..physics import edl as EDL
from ..physics import leadfield as lf
from ..physics import thorax as TH
from ..physics.sensors import default_centre_mm, kiel36_layout, ptb49_layout
from ..sim.anomaly import describe
from ..sim.eikonal import vm_from_at
from ..sim.scenarios import AtrialSimulator, VentricularSimulator
from ..sim.whole_heart import WholeHeartSimulator, load_whole_heart, vm_full
from .surface import mesh_surface, strocchi_full_surface

TEMPLATE = Path(__file__).with_name("viewer_template.html")


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(arr).tobytes(), 6)).decode("ascii")


def _surface_nodes(points, n, rng):
    """Random subsample of mesh nodes (whole volume). Only used for sources without a surface mesh."""
    idx = rng.choice(points.shape[0], size=min(n, points.shape[0]), replace=False)
    return idx


def _vertex_nodes(h, surf, max_mm=6.0):
    """For each surface vertex, the nearest mesh node of the same chamber (-1: none, e.g. vessels, or a
    chamber this model does not simulate). Matching by chamber keeps e.g. an atrial vertex at the AV
    junction from picking up the coincident ventricular node copy."""
    from scipy.spatial import cKDTree
    verts, tris, lab, names = surf
    nv = verts.shape[0]
    # vertex label = most frequent label of its faces
    cnt = np.zeros((nv, int(lab.max()) + 1), np.int32)
    np.add.at(cnt, (tris.ravel(), np.repeat(lab, 3)), 1)
    vlab = cnt.argmax(1)
    node_reg = np.full(h.points.shape[0], -1)
    node_reg[h.tets.ravel()] = np.repeat(h.region, 4)
    rid = {v: k for k, v in h.region_names.items()}
    out = np.full(nv, -1, np.int64)
    for L, name in names.items():
        sel = np.flatnonzero(vlab == L)
        if not sel.size or name not in rid:
            continue
        cand = np.flatnonzero(node_reg == rid[name])
        if not cand.size:
            continue
        d, j = cKDTree(h.points[cand]).query(verts[sel])
        ok = d * 1e3 <= max_mm
        out[sel[ok]] = cand[j[ok]]
    return out


def _surface_payload(verts, tris, lab, names):
    return dict(verts=_b64((verts * 1e3).astype(np.float32)), n_verts=int(verts.shape[0]),
                tris=_b64(tris.astype(np.uint32)), n_tris=int(tris.shape[0]), lab=_b64(lab.astype(np.uint8)),
                names={int(k): v for k, v in names.items()})


def _vm(at_ms, t_ms, rt_ms=None):
    """(T, N) mV: template action potentials (whole beats) or depolarisation only."""
    if rt_ms is not None:
        return np.concatenate([vm_full(at_ms, rt_ms, t_ms[i:i + 50]) for i in range(0, t_ms.size, 50)])
    return vm_from_at(at_ms, t_ms).astype(np.float32)


def _source(h, at_ms, sigma_scale, label, title, t_ms, rng, n_disp=4500, voxel=0.008, disp_every=2, rt_ms=None,
            surf=None, vm=None):
    if vm is None:
        vm = _vm(at_ms, t_ms, rt_ms)                             # (T, N) mV
    sig = lf.sigma_for(h, scale=sigma_scale)
    centres, m = lf.voxel_moments(h.points, h.tets, sig, vm * 1e-3, voxel=voxel)
    extra = {}
    if surf is not None:      # Vm on the anatomy surface vertices (255 = no data); no volume dots
        vn = _vertex_nodes(h, surf)
        sv = np.clip((vm[::disp_every][:, np.maximum(vn, 0)] + 90.0) / 120.0 * 254, 0, 254).astype(np.uint8)
        sv[:, vn < 0] = 255
        extra = dict(sv=_b64(sv), n_sv=int(vn.size))
        n_disp = 0
    disp = _surface_nodes(h.points, n_disp, rng)
    vq = np.clip((vm[::disp_every, disp] + 90.0) / 120.0 * 255, 0, 255).astype(np.uint8)
    ms = float(np.abs(m).max()) or 1.0
    mq = np.round(m / ms * 32767).astype(np.int16)
    P = m.sum(axis=1)
    return dict(id=f"{h.name}:{label}", title=title, kind=h.kind, group=h.group, label=label,
                t_ms=t_ms.tolist(), disp_every=disp_every,
                pts=_b64((h.points[disp] * 1e3).astype(np.float32)), n_pts=int(disp.size),
                vm=_b64(vq), vox=_b64((centres * 1e3).astype(np.float32)), n_vox=int(centres.shape[0]),
                m=_b64(mq), m_scale=ms, dipole_uAm=(np.linalg.norm(P, axis=1) * 1e6).round(4).tolist(), **extra)


class _TorsoModels:
    """Synthetic torso with lungs (BEM) around one heart, its EDL operators, and the surface potentials of every
    beat for both source models, packed as coefficients on one orthonormal basis per heart."""
    FINE = 0.003                                                  # m, voxel lumping for the BEM source term
    SKIN = dict(x0=-300.0, y0=-320.0, step=5.0, nx=121, ny=129)  # mm, anterior skin height map of the torso

    def __init__(self, h, voxel_display):
        self.h = h
        self.tri = EDL.boundary_triangles(h.tets, h.points)
        self.surfs, self.skin = TH.synthetic_thorax(h.points[np.unique(self.tri)])
        self.bem = BEM.BEM(self.surfs)
        self.ce_f, self.Pe_f = EDL.edl_operator(h.points, self.tri, voxel=self.FINE)
        self.ce_d, self.Pe_d = EDL.edl_operator(h.points, self.tri, voxel=voxel_display)
        self.el, self.el_names = TH.torso_electrodes(self.bem, self.skin, ECG.ELECTRODES_MM)
        self.phis = []                                            # (source dict, model, phi (N, T) in V)

    def _phi(self, centres, P, vm_V):
        p = P @ vm_V.T.astype(np.float64)                         # (3D, T) A m
        s = np.zeros((self.bem.n, p.shape[1]))
        for i in range(0, centres.shape[0], 1500):
            c = centres[i:i + 1500]
            s += self.bem.dipole_source(c) @ p[3 * i:3 * (i + c.shape[0])]
        return self.bem.solve(s)

    def add(self, src, vm_mV, sigma_scale):
        """Attach the EDL dipoles to `src` and queue both models' torso potentials."""
        vm = vm_mV * 1e-3
        cv, Pv = EDL.volume_operator(self.h.points, self.h.tets, lf.sigma_for(self.h, scale=sigma_scale), voxel=self.FINE)
        self.phis.append((src, "vol", self._phi(cv, Pv, vm)))
        vd = EDL.demean_on_surfaces(vm, self.tri, self.h.points)  # same field, no uniform layer to cancel
        self.phis.append((src, "edl", self._phi(self.ce_f, self.Pe_f, vd)))
        m = (self.Pe_d @ vd.T).T.reshape(vm.shape[0], -1, 3)
        ms = float(np.abs(m).max()) or 1.0
        src["edl"] = dict(vox=_b64((self.ce_d * 1e3).astype(np.float32)), n_vox=int(self.ce_d.shape[0]),
                          m=_b64(np.round(m / ms * 32767).astype(np.int16)), m_scale=ms, k_edl=EDL.K_EDL)

    def finish(self, key, tol=2e-3, r_max=80):
        """Payload of DATA.torsos[key]; every queued beat gets src["phi"][model] (r x T coefficients, V)."""
        A = np.hstack([ph for _, _, ph in self.phis])
        U, _, _ = np.linalg.svd(A, full_matrices=False)
        for r in range(4, min(r_max, U.shape[1]) + 1):
            Ur = U[:, :r]
            if all(np.linalg.norm(ph - Ur @ (Ur.T @ ph)) <= tol * np.linalg.norm(ph) for _, _, ph in self.phis):
                break
        usc = np.abs(Ur).max(0)
        Uq = np.round(Ur / usc * 32767).astype(np.int16)
        Ud = Uq.astype(np.float64) * (usc / 32767)
        worst = 0.0
        for src, model, ph in self.phis:
            C, *_ = np.linalg.lstsq(Ud, ph, rcond=None)
            worst = max(worst, float(np.linalg.norm(ph - Ud @ C) / np.linalg.norm(ph)))
            src.setdefault("phi", {})[model] = _b64(C.astype(np.float32))
            src["phi_r"], src["torso"] = int(r), key
        b = self.bem
        tris = np.vstack(b.tris).astype(np.int32)
        dsig = np.concatenate([np.full(s.tris.shape[0], s.sigma_in - s.sigma_out) for s in self.surfs])
        g = self.SKIN
        X, Y = np.meshgrid(g["x0"] + np.arange(g["nx"]) * g["step"], g["y0"] + np.arange(g["ny"]) * g["step"])
        skin = (self.skin(X * 1e-3, Y * 1e-3) * 1e3).astype(np.float32)
        print(f"    torso {key}: {b.n} vertices, basis rank {r}, worst beat error {worst:.1e}", flush=True)
        return dict(verts=_b64((b.points * 1e3).astype(np.float32)), n_verts=int(b.n),
                    tris=_b64(tris), n_tris=int(tris.shape[0]), dsig=_b64(dsig.astype(np.float32)),
                    U=_b64(Uq), u_scale=(usc / 32767).tolist(), r=int(r),
                    elec={n: int(i) for n, i in zip(self.el_names, self.el)},
                    skin=dict(type="map", grid=_b64(skin), **g),
                    surfaces=[dict(name=s.name, sigma_in=s.sigma_in, sigma_out=s.sigma_out,
                                   n_verts=int(s.points.shape[0])) for s in self.surfs])


def _skin(h):
    if isinstance(h.skin_fn, H.SkinMap):
        g = h.skin_fn
        grid = np.where(np.isfinite(g.grid), g.grid, np.nan) * 1e3
        return dict(type="map", x0=g.x0 * 1e3, y0=g.y0 * 1e3, step=g.step * 1e3, ny=grid.shape[0], nx=grid.shape[1],
                    grid=_b64(np.nan_to_num(grid, nan=-9999).astype(np.float32)))
    return dict(type="flat", z=h.skin_fn.z * 1e3)


def _ecg_spec():
    return dict(sigma=ECG.SIGMA_TORSO, electrodes={k: list(v) for k, v in ECG.ELECTRODES_MM.items()}, leads=ECG.LEADS)


def artifact_body(html: str) -> str:
    """Strip the document skeleton (claude.ai adds its own <!doctype>/<html>/<head>/<body>)."""
    import re
    html = re.sub(r"(?is)<!doctype html>\s*", "", html)
    html = re.sub(r"(?is)</?html[^>]*>|</?head>|</?body>", "", html)
    html = re.sub(r'(?i)<meta charset="utf-8">\s*|<meta name="viewport"[^>]*>\s*', "", html)
    # artifact viewers cannot download files: keep only the clipboard export
    html = re.sub(r"(?s)/\*DOWNLOAD\*/.*?/\*/DOWNLOAD\*/", "", html)
    html = html.replace('<button class="primary" id="export">Download CSV</button>', "")
    html = html.replace('<button id="copycsv">Copy CSV</button>', '<button class="primary" id="copycsv">Copy CSV</button>')
    return html.strip() + "\n"


def build(out: Path, quick=False, seed=0, artifact=False):
    rng = np.random.default_rng(seed)
    sources, skins, surfaces, torsos = [], {}, {}, {}
    t_at = np.arange(-10, 170, 2.0)
    t_v = np.arange(-10, 200, 2.0)
    pts = ["S1"] if quick else ["S1", "S2", "S3", "S4"]
    for p in pts:
        h = H.load_biatrial(p)
        sim = AtrialSimulator(h)
        skins[h.name] = _skin(h)
        surf_raw = mesh_surface(h)
        surfaces[h.name] = _surface_payload(*surf_raw)
        ref = sim.reference()
        sources.append(dict(_source(h, ref.at_ms, ref.sigma_scale, "healthy", f"Atria {p} - healthy (reference)",
                                    t_at, rng, surf=surf_raw), skin=h.name, surface=h.name, anomaly=None))
        if p == "S1":
            for lab, title in (("slow_patch", "fibrotic slow-conduction patch"), ("ia_block", "interatrial block"),
                               ("ectopic", "ectopic focus")):
                a = sim.sample(lab, rng)
                sources.append(dict(_source(h, a.at_ms, a.sigma_scale, lab, f"Atria {p} - {title}", t_at, rng, surf=surf_raw),
                                    skin=h.name, surface=h.name, anomaly=describe(sim, a)))
        print(f"  atria {p} done", flush=True)
    vent = [("healthy", "01", ["normal", "lbbb", "rbbb", "scar"])]
    if not quick:
        vent.append(("hf", "01", ["normal"]))
    for coh, cid, labels in vent:
        if not (H.paths.STROCCHI_HEALTHY.exists() if coh == "healthy" else (H.paths.STROCCHI_HF / cid).exists()):
            continue
        h = H.load_strocchi(coh, cid)
        sim = VentricularSimulator(h)
        skins[h.name] = _skin(h)
        skey = f"anatomy_{coh}_{cid}"
        surf_raw = strocchi_full_surface(h.frame)
        if skey not in surfaces:
            surfaces[skey] = _surface_payload(*surf_raw)
        nice = {"normal": "normal conduction", "lbbb": "left bundle branch block", "rbbb": "right bundle branch block",
                "scar": "LV scar"}
        tm = _TorsoModels(h, voxel_display=0.009)
        for lab in labels:
            a = sim.sample(lab, rng)
            anat = "healthy anatomy" if coh == "healthy" else "heart-failure anatomy"
            vm = _vm(a.at_ms, t_v)
            src = dict(_source(h, a.at_ms, a.sigma_scale, lab, f"Ventricles {cid} ({anat}) - {nice[lab]}",
                               t_v, rng, voxel=0.009, surf=surf_raw, vm=vm), skin=h.name, surface=skey,
                       anomaly=describe(sim, a))
            tm.add(src, vm, a.sigma_scale)
            sources.append(src)
        torsos[f"torso_{h.name}"] = tm.finish(f"torso_{h.name}")
        print(f"  ventricles {coh} {cid} done", flush=True)

    # whole beats (P - QRS - T) on four-chamber anatomies
    t_w = np.arange(-50, 650, 4.0)
    whole = [("healthy", "01", ["normal", "lbbb", "av_block", "long_qt"])]
    if not quick:
        whole.append(("hf", "01", ["normal"]))
    nice_w = {"normal": "normal sinus beat", "lbbb": "left bundle branch block", "av_block": "1st-degree AV block",
              "long_qt": "long QT"}
    for coh, cid, labels in whole:
        try:
            h = load_whole_heart(coh, cid)
        except FileNotFoundError:
            continue
        sim = WholeHeartSimulator(h)
        skins[h.name] = _skin(h)
        skey = f"anatomy_{coh}_{cid}"
        surf_raw = strocchi_full_surface(h.frame)
        if skey not in surfaces:   # same mesh, same canonical frame as the ventricle-only loader
            surfaces[skey] = _surface_payload(*surf_raw)
        anat = "healthy anatomy" if coh == "healthy" else "heart-failure anatomy"
        tm = _TorsoModels(h, voxel_display=0.009)
        for lab in labels:
            a = sim.sample(lab, rng)
            vm = _vm(a.at_ms, t_w, a.rt_ms)
            src = dict(_source(h, a.at_ms, a.sigma_scale, lab, f"Whole heart {cid} ({anat}) - {nice_w[lab]}",
                               t_w, rng, voxel=0.009, disp_every=1, rt_ms=a.rt_ms, surf=surf_raw, vm=vm),
                       skin=h.name, surface=skey, anomaly=describe(sim, a))
            tm.add(src, vm, a.sigma_scale)
            sources.append(src)
        torsos[f"torso_{h.name}"] = tm.finish(f"torso_{h.name}")
        print(f"  whole heart {coh} {cid} done", flush=True)

    measured = []
    try:
        r = load_ptb()
        xy, names = ptb49_layout()
        measured.append(dict(id="ptb", title="Measured - PTB 49-ch SQUID (healthy volunteer)", preset="ptb49",
                             layout=xy.round(2).tolist(), names=names, beat=_b64(r["beat"][:, ::2].astype(np.float32)),
                             n_ch=len(names), t_ms=list(range(-450, 550, 2)), p_onset=r["p_onset"],
                             qrs_onset=r["qrs_onset"], standoff=45, centre=default_centre_mm("atria", "ptb49")))
    except Exception as e:  # noqa: BLE001
        print("  PTB skipped:", e)
    for s in range(1, 8):
        try:
            r = load_kiel(s)
            xy, names = kiel36_layout()
            measured.append(dict(id=f"kiel{s}", title=f"Measured - Kiel OPM subject {s} (healthy)", preset="kiel36",
                                 layout=xy.round(2).tolist(), names=names,
                                 beat=_b64(r["beat"][:, ::2].astype(np.float32)), n_ch=len(names),
                                 t_ms=list(range(-450, 550, 2)), p_onset=r["p_onset"], qrs_onset=r["qrs_onset"],
                                 standoff=20, centre=default_centre_mm("atria", "kiel36")))
        except Exception as e:  # noqa: BLE001
            print(f"  Kiel {s} skipped:", e)
    presets = dict(ptb49=ptb49_layout()[0].round(2).tolist(), kiel36=kiel36_layout()[0].round(2).tolist())
    centres = {f"{k}|{p}": default_centre_mm(k, p) for k in ("atria", "ventricles", "whole")
               for p in ("grid", "ptb49", "kiel36")}
    payload = dict(sources=sources, measured=measured, skins=skins, surfaces=surfaces, presets=presets, centres=centres,
                   k_cal=lf.K_CAL, version="0.2", ecg=_ecg_spec(), torsos=torsos)
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload))
    if artifact:
        html = artifact_body(html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"[viewer] {out} ({out.stat().st_size / 1e6:.1f} MB, {len(sources)} simulated + {len(measured)} measured)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="viewer/cardiomag_viewer.html")
    ap.add_argument("--quick", action="store_true", help="S1 + one ventricle only (fast build)")
    ap.add_argument("--artifact", action="store_true", help="omit the document skeleton (for claude.ai Artifacts)")
    ap.add_argument("--from-html", default=None, help="re-template an existing built viewer (reuse its data)")
    a = ap.parse_args(argv)
    if a.from_html:
        import re
        old = Path(a.from_html).read_text()
        data = re.search(r"const DATA = (\{.*?\});\nconst \$ =", old, re.S).group(1)
        d = json.loads(data)
        d["ecg"] = _ecg_spec()                    # keep the ECG electrode table in sync with physics/ecg.py
        data = json.dumps(d)
        html = TEMPLATE.read_text().replace("/*__DATA__*/null", data)
        Path(a.out).write_text(artifact_body(html) if a.artifact else html)
        print(f"[viewer] {a.out} re-templated from {a.from_html}")
        return
    build(Path(a.out), quick=a.quick, artifact=a.artifact)


if __name__ == "__main__":
    main()
