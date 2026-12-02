"""Compare source and volume-conductor models on one simulated whole-heart beat.

Models (same activation/recovery times, same sensor positions):
  halfspace : cardiomag today - volumetric anisotropic source (calibrated K_CAL, K_VENT), flat half-space chest
  vol_bem   : the same source in a boundary-element torso with lungs (cardiomag.physics.thorax)
  edl_bem   : ECGSIM-style equivalent double layer (k_edl = 0.4, i.e. 40 mV step) in the same torso
  iso_bem   : volumetric source with isotropic intracellular conductivity, one scale per compartment
              (ventricles, atria) fitted to vol_bem - the part of vol_bem an EDL can represent
The anisotropy residual vol_bem - iso_bem is the "EDL-silent" content of cardiomag's source; edl_bem vs iso_bem
measures the numerical (voxel-lumping) error of the comparison.

    python scripts/edl_compare.py --cid 01 --label normal
Outputs in runs/edl_compare/<cohort>_<cid>_<label>/: summary.json, series.npz, *.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cardiomag.physics import bem as B  # noqa: E402
from cardiomag.physics import ecg, edl, thorax  # noqa: E402
from cardiomag.physics import leadfield as lf  # noqa: E402
from cardiomag.physics.sensors import SensorArray  # noqa: E402
from cardiomag.sim import whole_heart as wh  # noqa: E402

ARRAY = dict(preset="grid", nx=8, ny=8, spacing_mm=25.0, centre_mm=(-20.0, 15.0), standoff_mm=10.0)
REPO = Path(__file__).resolve().parents[1]


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="healthy")
    ap.add_argument("--cid", default="01")
    ap.add_argument("--label", default="normal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voxel-mm", type=float, default=3.0)
    ap.add_argument("--dt-ms", type=float, default=2.0)
    ap.add_argument("--torso-level", type=int, default=4)
    ap.add_argument("--noise-bw-hz", type=float, default=40.0)
    ap.add_argument("--out", default=str(REPO / "runs" / "edl_compare"))
    a = ap.parse_args()
    out = Path(a.out) / f"{a.cohort}_{a.cid}_{a.label}"
    out.mkdir(parents=True, exist_ok=True)
    tim, t0 = {}, time.time()

    def tick(name):
        nonlocal t0
        tim[name] = round(time.time() - t0, 1)
        print(f"{name}: {tim[name]} s", flush=True)
        t0 = time.time()

    h = wh.load_whole_heart(a.cohort, a.cid)
    sim = wh.WholeHeartSimulator(h)
    act = sim.sample(a.label, np.random.default_rng(a.seed))
    tick("simulate")

    tri = edl.boundary_triangles(h.tets, h.points)
    surfs, skin = thorax.synthetic_thorax(h.points[np.unique(tri)], torso_level=a.torso_level)
    bem = B.BEM(surfs)
    tick("bem")

    arr = SensorArray(**ARRAY)
    pos, _ = arr.place(skin)
    S = pos.shape[0]
    sens = np.repeat(pos, 3, axis=0)
    dirs = np.tile(np.eye(3), (S, 1))                                          # rows: (s, x/y/z)
    el, names = thorax.torso_electrodes(bem, skin, ecg.ELECTRODES_MM)

    vox = a.voxel_mm * 1e-3
    ce, Pe = edl.edl_operator(h.points, tri, voxel=vox)
    sig = lf.sigma_for(h, scale=act.sigma_scale)
    cv, Pv = edl.volume_operator(h.points, h.tets, sig, voxel=vox)
    vent = np.isin(h.region, [wh.LV, wh.RV])
    iso = edl.isotropic_sigma(h.tets.shape[0]) * act.sigma_scale[:, None, None]
    _, PiV = edl.volume_operator(h.points, h.tets, iso * vent[:, None, None], voxel=vox)
    _, PiA = edl.volume_operator(h.points, h.tets, iso * (~vent)[:, None, None], voxel=vox)
    tick("sources")

    LFe = B.dipole_leadfield(bem, ce, sens, dirs, el)
    LFv = B.dipole_leadfield(bem, cv, sens, dirs, el)
    nrm = np.tile([0.0, 0.0, 1.0], (S, 1))
    Whs = lf.node_leadfield(h.points, h.tets, sig, pos, nrm)                   # Bz, exact half-space
    tick("leadfields")

    t = np.arange(-20.0, 620.0, a.dt_ms)
    Y = {k: np.zeros((LFe.shape[0], t.size)) for k in ("edl_bem", "vol_bem", "isoV", "isoA")}
    Yhs = np.zeros((S, t.size))
    for i in range(0, t.size, 40):
        vm = (wh.vm_full(act.at_ms, act.rt_ms, t[i:i + 40]) * 1e-3).astype(np.float64).T   # (N, tc) V
        sl = slice(i, i + vm.shape[1])
        Y["edl_bem"][:, sl] = LFe @ (Pe @ vm)
        Y["vol_bem"][:, sl] = LFv @ (Pv @ vm)
        Y["isoV"][:, sl] = LFv @ (PiV @ vm)
        Y["isoA"][:, sl] = LFv @ (PiA @ vm)
        Yhs[:, sl] = Whs @ vm
    tick("series")

    mag = slice(0, 3 * S)
    zrows = np.arange(2, 3 * S, 3)
    A = np.column_stack([Y["isoV"][mag].ravel(), Y["isoA"][mag].ravel()])
    coef, *_ = np.linalg.lstsq(A, Y["vol_bem"][mag].ravel(), rcond=None)
    Y["iso_bem"] = coef[0] * Y["isoV"] + coef[1] * Y["isoA"]
    resid = Y["vol_bem"] - Y["iso_bem"]
    edl_iso = edl.K_EDL * edl.SIGMA_HEART * (Y["isoV"] + Y["isoA"])            # the EDL, volumetrically

    qrs0 = act.params.get("qrs_start", 0.0)
    rms_z = np.sqrt((Y["vol_bem"][zrows] ** 2).mean(0))
    wq = (t >= qrs0) & (t <= qrs0 + 130)
    wt = (t >= qrs0 + 150) & (t <= qrs0 + 480)
    iR = np.flatnonzero(wq)[np.argmax(rms_z[wq])]
    iT = np.flatnonzero(wt)[np.argmax(rms_z[wt])]

    def peak(y, w):
        return float(np.abs(y[:, w]).max() * 1e12)

    Bz = {"halfspace": Yhs, **{k: Y[k][zrows] for k in ("vol_bem", "edl_bem", "iso_bem")}}
    resid_z = resid[zrows]
    phi = {k: Y[k][3 * S:].T * 1e3 for k in ("edl_bem", "vol_bem")}            # (T, E) mV
    L = {k: ecg.leads(v, names) for k, v in phi.items()}
    res_rms = float(np.sqrt((resid[mag] ** 2).mean()) * 1e12)
    summary = dict(
        heart=f"{a.cohort}_{a.cid}", label=a.label, seed=a.seed, voxel_mm=a.voxel_mm,
        bem_vertices=int(bem.n), heart_surface_triangles=int(tri.shape[0]),
        dipoles=dict(edl=int(ce.shape[0]), volume=int(cv.shape[0])),
        lungs={s.name: dict(centre_mm=(s.points.mean(0) * 1e3).round(1).tolist(),
                            volume_l=round(B.enclosed_volume(s.points, s.tris) * 1e3, 2)) for s in surfs[1:]},
        sensor_plane_z_mm=round(float(pos[0, 2] * 1e3), 1), skin_at_heart_mm=round(float(skin(0.0, 0.0) * 1e3), 1),
        times_ms=dict(qrs_start=qrs0, R_peak=float(t[iR]), T_peak=float(t[iT])),
        qrs_peak_Bz_pT={k: peak(v, wq) for k, v in Bz.items()},
        t_peak_Bz_pT={k: peak(v, wt) for k, v in Bz.items()},
        R_map_corr={k: corr(v[:, iR], Bz["vol_bem"][:, iR]) for k, v in Bz.items()},
        T_map_corr={k: corr(v[:, iT], Bz["vol_bem"][:, iT]) for k, v in Bz.items()},
        rel_diff_Bz=dict(vol_bem_vs_halfspace=rel(Bz["vol_bem"], Bz["halfspace"]),
                         edl_bem_vs_vol_bem=rel(Bz["edl_bem"], Bz["vol_bem"]),
                         edl_vs_edl_as_isotropic_volume=rel(Y["edl_bem"][mag], edl_iso[mag])),
        iso_fit=dict(sigma_vent=float(coef[0]), sigma_atria=float(coef[1]),
                     edl_equivalent=edl.K_EDL * edl.SIGMA_HEART),
        anisotropy_residual=dict(
            rel_rms_all_components=float(np.linalg.norm(resid[mag]) / np.linalg.norm(Y["vol_bem"][mag])),
            rel_rms_Bz=float(np.linalg.norm(resid_z) / np.linalg.norm(Bz["vol_bem"])),
            rel_rms_ecg=float(np.linalg.norm(resid[3 * S:]) / np.linalg.norm(Y["vol_bem"][3 * S:])),
            peak_Bz_pT=float(np.abs(resid_z).max() * 1e12), rms_pT=res_rms,
            qrs_peak_pT=peak(resid[mag], wq), t_peak_pT=peak(resid[mag], wt),
            white_noise_for_snr1_fT_rtHz=res_rms * 1e3 / np.sqrt(a.noise_bw_hz),
            rel_rms_Bz_qrs=float(np.linalg.norm(resid_z[:, wq]) / np.linalg.norm(Bz["vol_bem"][:, wq])),
            rel_rms_Bz_t=float(np.linalg.norm(resid_z[:, wt]) / np.linalg.norm(Bz["vol_bem"][:, wt])),
            rel_rms_ecg_qrs=float(np.linalg.norm(resid[3 * S:, wq]) / np.linalg.norm(Y["vol_bem"][3 * S:, wq])),
            rel_rms_ecg_t=float(np.linalg.norm(resid[3 * S:, wt]) / np.linalg.norm(Y["vol_bem"][3 * S:, wt]))),
        iso_fit_by_window={w: float(np.linalg.lstsq(Y["isoV"][mag][:, m].reshape(-1, 1),
                                                    Y["vol_bem"][mag][:, m].ravel(), rcond=None)[0][0])
                           for w, m in (("qrs", wq), ("t", wt))},
        ecg_peak_mV={k: {n: float(np.abs(v[n][wq]).max()) for n in ("I", "II", "V1", "V2", "V5")} for k, v in L.items()},
        timings_s=tim,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out / "series.npz", t_ms=t, pos=pos, **{f"Bz_{k}": v for k, v in Bz.items()},
                        resid_xyz=resid[mag].reshape(S, 3, -1), **{f"ecg_{k}": v for k, v in phi.items()})

    # --- figures
    ch = int(np.argmax(np.abs(Bz["vol_bem"][:, wq]).max(1)))
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for k, st in (("halfspace", "k:"), ("vol_bem", "C0-"), ("edl_bem", "C3-"), ("iso_bem", "C2--")):
        ax[0].plot(t, Bz[k][ch] * 1e12, st, lw=1.2, label=k)
    ax[0].set_ylabel(f"Bz ch {ch} (pT)")
    ax[0].legend(fontsize=8)
    ax[1].plot(t, resid_z[ch] * 1e12, "C1", lw=1, label="vol_bem - iso_bem (anisotropy, EDL-silent)")
    ax[1].plot(t, (Y["edl_bem"][zrows][ch] - edl_iso[zrows][ch]) * 1e12, "C7", lw=0.8, label="edl - edl as volume (numerical)")
    ax[1].set_ylabel("pT")
    ax[1].set_xlabel("ms")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "traces.png", dpi=130)

    ny, nx = arr.ny, arr.nx
    keys = ["halfspace", "vol_bem", "edl_bem", "iso_bem"]
    fig, ax = plt.subplots(2, 5, figsize=(15, 6))
    for r, (i, nm) in enumerate(((iR, "R peak"), (iT, "T peak"))):
        for c, k in enumerate(keys):
            m = Bz[k][:, i].reshape(ny, nx) * 1e12
            v = np.abs(m).max()
            im = ax[r, c].imshow(m, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v)
            ax[r, c].set_title(f"{k} {nm}\n{v:.1f} pT", fontsize=9)
            plt.colorbar(im, ax=ax[r, c], fraction=0.046)
        m = resid_z[:, i].reshape(ny, nx) * 1e12
        v = np.abs(m).max()
        im = ax[r, 4].imshow(m, origin="lower", cmap="PuOr_r", vmin=-v, vmax=v)
        ax[r, 4].set_title(f"anisotropy residual {nm}\n{v:.2f} pT", fontsize=9)
        plt.colorbar(im, ax=ax[r, 4], fraction=0.046)
    for x in ax.ravel():
        x.set_xticks([]), x.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "maps.png", dpi=130)

    fig, ax = plt.subplots(3, 4, figsize=(12, 7), sharex=True)
    for x, n in zip(ax.T.ravel(), ecg.LEADS):
        x.plot(t, L["edl_bem"][n], "C3", lw=1, label="edl_bem")
        x.plot(t, L["vol_bem"][n], "C0", lw=0.8, alpha=0.7, label="vol_bem")
        x.set_title(n, fontsize=9)
    ax[0, 0].legend(fontsize=7)
    fig.supylabel("mV")
    fig.tight_layout()
    fig.savefig(out / "ecg.png", dpi=130)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
