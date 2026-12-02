"""Which source model fits measured MCG better: cardiomag's volumetric anisotropic source or an ECGSIM-style
equivalent double layer (EDL)? ("The MCG as an arbiter between cardiac source models", Oostendorp et al. 1990.)

For each heart (normal beat, same activation as scripts/register_array.py) Bz is computed on a dense plane grid
over the chest for three models:
  halfspace : volumetric anisotropic source (calibrated K_CAL, K_VENT), flat half-space chest (cardiomag today)
  vol_bem   : the same source in the boundary-element torso with lungs (cardiomag.physics.thorax)
  edl_bem   : EDL, k_edl = 0.4 (40 mV, no fitted amplitude), in the same torso
Each model's array placement is registered on its own (centre scan, as register_array.py) against the measured
healthy median beats - PTB 49-channel SQUID (1 subject, 45 mm stand-off) and Kiel 36-position OPM (7 subjects,
20 mm) - and scored by R-, T- and P-peak map correlations, plus T/R and P/R amplitude ratios and the absolute
R-peak amplitude. Caveat: the conduction/repolarisation parameters were calibrated with the volumetric source,
partly on the PTB maps (cardiomag.sim.calibrate_conduction), so PTB favours it; Kiel was not used.

    python scripts/edl_vs_measured.py --hearts 01 02 03 04
Outputs in runs/edl_vs_measured/: fields_<cid>.npz (cache), summary.json, placement.png, ratios.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy.interpolate import RegularGridInterpolator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cardiomag.io.mcg import load_kiel, load_ptb  # noqa: E402
from cardiomag.physics import bem as B  # noqa: E402
from cardiomag.physics import edl, thorax  # noqa: E402
from cardiomag.physics import leadfield as lf  # noqa: E402
from cardiomag.physics.sensors import kiel36_layout, ptb49_layout  # noqa: E402
from cardiomag.sim import whole_heart as wh  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
XS = np.arange(-270.0, 301.0, 10.0)            # plane grid, mm (left)
YS = np.arange(-250.0, 251.0, 10.0)            # mm (superior)
TM = np.arange(-150.0, 800.0, 2.0)
MODELS = ("halfspace", "vol_bem", "edl_bem")
FLIPS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]   # layout axis signs (left, superior)
PRESETS = {
    "ptb49": dict(standoff=0.045, cx=np.arange(-150, 61, 10), cy=np.arange(-120, 41, 10), default=(-60, -20)),
    "kiel36": dict(standoff=0.020, cx=np.arange(-60, 161, 10), cy=np.arange(-40, 121, 10), default=(120, 80)),
}


def heart_fields(cid, cache, voxel=0.003):
    f = cache / f"fields_{cid}.npz"
    if f.exists():
        return dict(np.load(f))
    t0 = time.time()
    h = wh.load_whole_heart("healthy", cid)
    sim = wh.WholeHeartSimulator(h)
    act = sim.sample("normal", np.random.default_rng(5))
    av = act.at_ms[sim.vent]
    tri = edl.boundary_triangles(h.tets, h.points)
    surfs, skin = thorax.synthetic_thorax(h.points[np.unique(tri)])
    bem = B.BEM(surfs)
    ridge = float(skin(thorax.MIDLINE_M, thorax.TORSO_Y))                 # highest anterior skin point
    X, Y = np.meshgrid(XS * 1e-3, YS * 1e-3)
    planes = {k: np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, ridge + p["standoff"])])
              for k, p in PRESETS.items()}
    sens = np.vstack(list(planes.values()))
    dirs = np.tile([0.0, 0.0, 1.0], (sens.shape[0], 1))
    Q = B.output_adjoint(bem, sens, dirs)
    print(f"[{cid}] bem + adjoint {time.time() - t0:.0f} s", flush=True)
    ce, Pe = edl.edl_operator(h.points, tri, voxel=voxel)
    cv, Pv = edl.volume_operator(h.points, h.tets, lf.sigma_for(h, scale=act.sigma_scale), voxel=voxel)
    pe = np.zeros((Pe.shape[0], TM.size))
    pv = np.zeros((Pv.shape[0], TM.size))
    for i in range(0, TM.size, 50):
        vm = (wh.vm_full(act.at_ms, act.rt_ms, TM[i:i + 50]) * 1e-3).astype(np.float64).T
        pe[:, i:i + vm.shape[1]] = Pe @ vm
        pv[:, i:i + vm.shape[1]] = Pv @ vm
    out = dict(
        halfspace=B.dipole_series(None, cv, pv, None, sens, dirs),
        vol_bem=B.dipole_series(bem, cv, pv, Q, sens, dirs),
        edl_bem=B.dipole_series(bem, ce, pe, Q, sens, dirs),
    )
    res = {k: v.astype(np.float32) for k, v in out.items()}
    res.update(pr_ms=np.float64(act.params["pr_ms"]), qd_ms=np.float64(np.percentile(av, 98) - av.min()),
               ridge=np.float64(ridge))
    np.savez_compressed(f, **res)
    print(f"[{cid}] fields {time.time() - t0:.0f} s", flush=True)
    return res


def measured_features(rec):
    """R-, T-, P-peak maps (as register_array.peak_maps) and their peak |B| (pT)."""
    tt = np.arange(-450, 550)
    Bm = rec["beat"]
    rms = np.sqrt((Bm ** 2).mean(0))
    iq = 450 + np.argmax(rms[390:510]) - 60
    ts = (tt > 150) & (tt < 450)
    it = np.flatnonzero(ts)[np.argmax(rms[ts])]
    ps = (tt > -300) & (tt < -60)
    ip = np.flatnonzero(ps)[np.argmax(rms[ps])]
    maps = [Bm[:, iq], Bm[:, it], rec["beat_p"][:, ip]]
    return maps, [float(np.abs(m).max()) for m in maps]


def corr_rows(A, b):
    A = A - A.mean(1, keepdims=True)
    b = b - b.mean()
    return (A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b))


def score(field, n_plane, k_plane, pr, qd, layout, centres, refs):
    """Per centre: mean map correlations (R, T, P) over subjects and model peak amplitudes (pT)."""
    # float64 pT: scipy's cubic RegularGridInterpolator returns zeros for float32 values ~1e-11 T
    g = field[k_plane * n_plane:(k_plane + 1) * n_plane].astype(np.float64).reshape(YS.size, XS.size, -1) * 1e12
    itp = RegularGridInterpolator((YS, XS), g, method="cubic")
    pts = (layout[None, :, :] + centres[:, None, :]).reshape(-1, 2)
    Bs = itp(pts[:, ::-1]).reshape(centres.shape[0], layout.shape[0], -1)            # (C, S, T) pT
    rr = np.sqrt((Bs ** 2).mean(1))
    wins = [(TM >= pr) & (TM <= pr + qd), TM > pr + qd + 60, TM < pr]
    maps, amps = [], []
    for w in wins:
        idx = np.flatnonzero(w)[np.argmax(rr[:, w], axis=1)]
        m = Bs[np.arange(centres.shape[0]), :, idx]                                  # (C, S)
        maps.append(m)
        amps.append(np.abs(m).max(1))
    corr = np.array([[corr_rows(maps[k], ref[k]) for k in range(3)] for ref, _ in refs])   # (subj, 3, C)
    return corr.mean(0).T, np.array(amps).T                                           # (C, 3), (C, 3)


def ratio_figure(S, path):
    """T/R and P/R peak ratios: measured subjects vs each model (hearts at their registered placements)."""
    ink, muted, grid, surf = "#1f1f1e", "#6b6a64", "#e4e3de", "#fcfcfb"
    models = [("halfspace", "cardiomag\nflat chest", "#2a78d6", "o"), ("vol_bem", "cardiomag\ntorso", "#eb6834", "s"),
              ("edl_bem", "double layer\ntorso", "#1baf7a", "D")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey="row", facecolor=surf)
    rng = np.random.default_rng(0)
    for c, (preset, title) in enumerate((("ptb49", "PTB, 49-ch SQUID (1 subject)"),
                                         ("kiel36", "Kiel, 36-pos OPM (7 subjects)"))):
        for r, (key, lab) in enumerate((("T_over_R", "T / R peak ratio"), ("P_over_R", "P / R peak ratio"))):
            ax = axes[r, c]
            ax.set_facecolor(surf)
            meas = np.array(S["measured"][preset][key])
            ax.axhspan(meas.min(), meas.max(), color=grid, zorder=0, lw=0)
            ax.axhline(np.median(meas), color=muted, lw=1, ls="--", zorder=1)
            ax.scatter(rng.uniform(-0.12, 0.12, meas.size), meas, s=40, color=ink, zorder=3)
            for i, (m, _, col, mk) in enumerate(models, start=1):
                v = np.array(S[preset][m]["best_free"][key])
                ax.scatter(i + rng.uniform(-0.12, 0.12, v.size), v, s=46, color=col, marker=mk, edgecolor=surf,
                           linewidth=1.5, zorder=3)
            ax.set_xticks(range(4), ["measured"] + [n for _, n, _, _ in models], fontsize=8.5, color=ink)
            ax.set_xlim(-0.6, 3.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(muted)
            ax.tick_params(colors=muted)
            ax.grid(axis="y", color=grid, lw=0.8)
            ax.set_axisbelow(True)
            if c == 0:
                ax.set_ylabel(lab, color=ink)
            if r == 0:
                ax.set_title(title, fontsize=10, color=ink, loc="left")
    fig.text(0.01, 0.005, "Model dots: hearts at their own registered array placement (axis flips and polarity free). "
             "Grey band: measured range; dashed: measured median.", fontsize=8, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=140, facecolor=surf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hearts", nargs="*", default=["01", "02", "03", "04"])
    ap.add_argument("--out", default=str(REPO / "runs" / "edl_vs_measured"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meas = {"ptb49": [measured_features(load_ptb())], "kiel36": [measured_features(load_kiel(s)) for s in range(1, 8)]}
    layouts = {"ptb49": ptb49_layout()[0], "kiel36": kiel36_layout()[0]}
    n_plane = XS.size * YS.size
    per = {}                                                   # (model, preset) -> list over hearts of (C,3),(C,3)
    for cid in a.hearts:
        F = heart_fields(cid, out)
        for k_plane, (preset, P) in enumerate(PRESETS.items()):
            C = np.array([(x, y) for x in P["cx"] for y in P["cy"]], float)
            for m in MODELS:
                for f in FLIPS:
                    c, amp = score(F[m], n_plane, k_plane, float(F["pr_ms"]), float(F["qd_ms"]),
                                   layouts[preset] * np.array(f, float), C, meas[preset])
                    per.setdefault((m, preset, f), []).append((c, amp))
    summary = dict(hearts=a.hearts, measured={})
    for preset, refs in meas.items():
        amps = np.array([r[1] for r in refs])                  # (subj, 3)
        summary["measured"][preset] = dict(
            subjects=len(refs), R_peak_pT=amps[:, 0].round(1).tolist(),
            T_over_R=(amps[:, 1] / amps[:, 0]).round(3).tolist(), P_over_R=(amps[:, 2] / amps[:, 0]).round(3).tolist())
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for (preset, P), axrow in zip(PRESETS.items(), axes):
        C = np.array([(x, y) for x in P["cx"] for y in P["cy"]], float)
        idef = int(np.argmin(np.linalg.norm(C - np.array(P["default"]), axis=1)))
        res = {}
        for m, ax in zip(MODELS, axrow):
            cs = np.array([c for c, _ in per[(m, preset, (1, 1))]])    # (hearts, C, 3), repo conventions
            am = np.array([x for _, x in per[(m, preset, (1, 1))]])    # (hearts, C, 3)
            mean = cs.mean(0)
            tot = mean.sum(1)
            ib = int(np.argmax(tot))

            def at(i):
                return dict(centre_mm=C[i].tolist(), R=float(mean[i, 0]), T=float(mean[i, 1]), P=float(mean[i, 2]),
                            sum=float(tot[i]), per_heart=cs[:, i].round(3).tolist(),
                            R_peak_pT=am[:, i, 0].round(1).tolist(),
                            T_over_R=(am[:, i, 1] / am[:, i, 0]).round(3).tolist(),
                            P_over_R=(am[:, i, 2] / am[:, i, 0]).round(3).tolist())
            res[m] = dict(best=at(ib), at_default=at(idef))
            # equal freedom for every model over the undocumented conventions: axis flips and polarity
            cand = []
            for f in FLIPS:
                cf = np.array([c for c, _ in per[(m, preset, f)]]).mean(0)
                af = np.array([x for _, x in per[(m, preset, f)]])
                for pol in (1, -1):
                    i = int(np.argmax(pol * cf.sum(1)))
                    cand.append((float(pol * cf[i].sum()), f, pol, i, pol * cf[i], af[:, i]))
            tot_f, f, pol, i, cf, af = max(cand, key=lambda z: z[0])
            res[m]["best_free"] = dict(flip=list(f), polarity=pol, centre_mm=C[i].tolist(), R=float(cf[0]),
                                       T=float(cf[1]), P=float(cf[2]), sum=tot_f,
                                       R_peak_pT=af[:, 0].round(1).tolist(),
                                       T_over_R=(af[:, 1] / af[:, 0]).round(3).tolist(),
                                       P_over_R=(af[:, 2] / af[:, 0]).round(3).tolist())
            im = ax.imshow(tot.reshape(len(P["cx"]), len(P["cy"])).T, origin="lower", cmap="viridis",
                           extent=[P["cx"][0] - 5, P["cx"][-1] + 5, P["cy"][0] - 5, P["cy"][-1] + 5], vmin=-1, vmax=3)
            ax.plot(*C[ib], "r*", ms=12)
            ax.set_title(f"{preset} {m}\nbest R {mean[ib, 0]:.2f} T {mean[ib, 1]:.2f} P {mean[ib, 2]:.2f}", fontsize=9)
            ax.set_xlabel("centre left (mm)")
            ax.set_ylabel("centre superior (mm)")
            plt.colorbar(im, ax=ax, fraction=0.046, label="R+T+P corr")
        summary[preset] = res
    fig.tight_layout()
    fig.savefig(out / "placement.png", dpi=130)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    ratio_figure(summary, out / "ratios.png")
    for preset in PRESETS:
        print(f"\n== {preset}: measured T/R {summary['measured'][preset]['T_over_R']} "
              f"P/R {summary['measured'][preset]['P_over_R']} R {summary['measured'][preset]['R_peak_pT']}")
        for m in MODELS:
            for tag in ("best", "at_default", "best_free"):
                d = summary[preset][m][tag]
                cfg = f" flip {d['flip']} pol {d['polarity']}" if tag == "best_free" else ""
                print(f"  {m:9s} {tag:10s} c={d['centre_mm']}{cfg} R {d['R']:.2f} T {d['T']:.2f} P {d['P']:.2f} | "
                      f"R pT {d['R_peak_pT']} T/R {d['T_over_R']} P/R {d['P_over_R']}")


if __name__ == "__main__":
    main()
