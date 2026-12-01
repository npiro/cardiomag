"""Validate the ventricular conduction system against physiology (ECG, activation timing, MCG maps).

    python -m cardiomag.sim.conduction_check --hearts 01-12 --conduction endo_layer --out runs/conduction/baseline

Per heart and scenario (normal, lbbb, rbbb) it simulates one beat on the whole-heart model, lumps the
current dipoles into 10 mm voxels (cardiomag.inverse.grid.lumping, < 3 % error in the field) and reports:

  ECG (cardiomag.physics.ecg): frontal QRS and T axes, QRS-T angle, V1 / V6 R and S, precordial
      transition (first of V1-V6 with R >= S), sign of the T wave in II.
  Activation (Durrer et al. 1970): total ventricular activation time, LV endocardial breakthrough
      (5th percentile of LV endocardial AT), septal direction (LV-side minus RV-side median AT),
      RV-free-wall end vs LV end (95th percentiles), where the last 2 % of tissue lies (UVC z, body frame).
  Amplitude: QRS/P ratio of the peak field rms on the PTB and Kiel layouts, and the K_VENT that would
      bring it to the measured 15.6 (model-free median of PTB + 7 Kiel recordings).
  MCG maps: correlation of simulated R-, T- and P-peak maps with the measured healthy recordings
      (PTB 1 subject, Kiel 7), at the nominal placement and at the best centre of a small grid.

Targets (TARGETS) give the pass/fail summary written to summary.md / summary.json.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

QRS_P_MEASURED = 15.6
SCENARIOS = ["normal", "lbbb", "rbbb"]
TARGETS = {   # (metric, scenario): (lo, hi) - physiological ranges
    ("qrs_axis", "normal"): (-30, 90), ("qrs_ms", "normal"): (60, 95),   # total activation time (Durrer 62-80 ms) ("qrs_t_angle", "normal"): (0, 60),
    ("t_ii_sign", "normal"): (0.5, 1.5), ("v1_rs", "normal"): (0, 1.0), ("v6_rs", "normal"): (1.0, 99),
    ("transition", "normal"): (3, 4), ("lv_breakthrough_ms", "normal"): (0, 5),
    ("septum_lr_ms", "normal"): (-99, 0), ("rv_minus_lv_end_ms", "normal"): (-99, 0),
    ("total_ms", "normal"): (60, 90), ("implied_kvent", "normal"): (0.5, 2.5),
    ("qrs_ms", "lbbb"): (120, 180), ("v1_rs", "lbbb"): (0, 0.5), ("v6_rs", "lbbb"): (1.0, 99),
    ("qrs_ms", "rbbb"): (120, 170), ("v1_rs", "rbbb"): (1.0, 99),
}
PLACE = {"ptb49": dict(centre=(-30.0, 0.0), standoff=45.0, grid=([-120, -60, 0, 60], [-80, -40, 0, 40])),
         "kiel36": dict(centre=(40.0, 50.0), standoff=20.0, grid=([-40, 0, 40, 80], [-20, 20, 50, 80]))}


def _peak_maps(r):
    """Measured R-, T-, P-peak maps (S,) of a median beat sampled 1 ms on -450..549 ms rel. R."""
    tt = np.arange(-450, 550); B = r["beat"]; rms = np.sqrt((B ** 2).mean(0))
    iq = 450 + np.argmax(rms[390:510]) - 60
    ts = (tt > 150) & (tt < 450); it = np.flatnonzero(ts)[np.argmax(rms[ts])]
    ps = (tt > -300) & (tt < -60); ip = np.flatnonzero(ps)[np.argmax(rms[ps])]
    return B[:, iq], B[:, it], r["beat_p"][:, ip]


def _refs():
    from ..io.mcg import load_kiel, load_ptb
    out = {"ptb49": [_peak_maps(load_ptb())]}
    out["kiel36"] = [_peak_maps(load_kiel(s)) for s in range(1, 8)]
    return out


def _sensors(preset, cx, cy, skin_z_m, standoff):
    from ..physics.sensors import kiel36_layout, ptb49_layout
    lay = (ptb49_layout() if preset == "ptb49" else kiel36_layout())[0]
    xy = (lay + np.array([cx, cy])) * 1e-3
    return np.column_stack([xy, np.full(len(xy), skin_z_m + standoff * 1e-3)])


def _axis(a, b):
    return float(np.degrees(np.arctan2(b, a)))


def beat_metrics(h, sim, act, grid, t_ms, refs, k_vent, lump=None, fast=False):
    """All metrics for one simulated beat. lump: cached (M, mask) for this conductivity; fast: MCG maps at
    the nominal placements only (no centre scan)."""
    from ..inverse.grid import gain, lumping
    from ..physics import ecg as E
    from ..physics import leadfield as lf
    from .whole_heart import vm_full
    at = act.at_ms
    vent = sim.vent & np.isfinite(at)
    t0 = float(at[vent].min()); t_end = float(np.percentile(at[vent], 98))
    M, mask = lump if lump is not None else lumping(grid, h.points, h.tets, lf.sigma_for(h, scale=act.sigma_scale))[:2]
    keep = np.flatnonzero(np.repeat(mask, 3))
    M = M[keep]
    c = grid.centres()[mask]
    X = np.zeros((t_ms.size, keep.size))
    for i in range(0, t_ms.size, 40):
        vm = (vm_full(at, act.rt_ms, t_ms[i:i + 40]) * 1e-3).astype(np.float64)
        X[i:i + 40] = (M @ vm.T).T                                   # A m
    m = X.reshape(t_ms.size, -1, 3)
    L = E.ecg12(m, c, h.skin_fn)
    q = (t_ms >= t0) & (t_ms <= t_end + 4)
    tw = (t_ms > t_end + 40) & (t_ms < t_end + 320)
    pw = t_ms < t0 - 10
    out = dict(qrs_ms=t_end - t0, total_ms=t_end - t0)
    out["qrs_axis"] = _axis(L["I"][q].sum(), L["aVF"][q].sum())
    out["t_axis"] = _axis(L["I"][tw].sum(), L["aVF"][tw].sum())
    d = abs(out["qrs_axis"] - out["t_axis"]) % 360
    out["qrs_t_angle"] = min(d, 360 - d)
    out["t_ii_sign"] = float(np.sign(L["II"][tw].sum()))
    rs = {}
    for v in ("V1", "V2", "V3", "V4", "V5", "V6"):
        R, S = max(L[v][q].max(), 0), max(-L[v][q].min(), 1e-9)
        rs[v] = R / S
    out["v1_rs"], out["v6_rs"] = rs["V1"], rs["V6"]
    out["transition"] = next((i + 1 for i, v in enumerate(("V1", "V2", "V3", "V4", "V5", "V6")) if rs[v] >= 1), 7)
    out["ii_qrs_pp_mV"] = float(np.ptp(L["II"][q]))
    # activation timing
    rel = at - t0
    endo = sim.endo & vent
    out["lv_breakthrough_ms"] = float(np.percentile(rel[endo & sim.lv], 5))
    sep_lv, sep_rv = getattr(sim, "septum_lv", None), getattr(sim, "septum_rv", None)
    if sep_lv is not None:
        out["septum_lr_ms"] = float(np.median(rel[sep_lv & vent]) - np.median(rel[sep_rv & vent]))
    rvf = getattr(sim, "rv_free", sim.rv)
    out["rv_minus_lv_end_ms"] = float(np.percentile(rel[rvf & vent], 95) - np.percentile(rel[sim.lv & vent], 95))
    late = vent & (rel >= np.percentile(rel[vent], 98))
    out["late_z_uvc"] = float(np.nanmean(sim.z[late]))
    out["late_body_mm"] = (h.points[late].mean(0) * 1e3).round(1).tolist()
    out["late_lv_frac"] = float(sim.lv[late].mean())
    # amplitude + MCG maps
    skin = float(h.skin_fn(np.zeros(1), np.zeros(1))[0])
    pk = {}
    for preset, P in PLACE.items():
        best = None
        cxs = [P["centre"][0]] if fast else P["grid"][0] + [P["centre"][0]]
        cys = [P["centre"][1]] if fast else P["grid"][1] + [P["centre"][1]]
        for cx in cxs:
            for cy in cys:
                pos = _sensors(preset, cx, cy, skin, P["standoff"])
                A = gain(c, pos, np.tile([0, 0, 1.0], (len(pos), 1)))
                B = X @ A.T                                          # (T, S) T
                rr = np.sqrt((B ** 2).mean(1))
                iq = np.flatnonzero(q)[np.argmax(rr[q])]
                it = np.flatnonzero(tw)[np.argmax(rr[tw])]
                ip = np.flatnonzero(pw)[np.argmax(rr[pw])]
                cc = np.array([[np.corrcoef(ref[k], B[i])[0, 1] for k, i in enumerate((iq, it, ip))] for ref in refs[preset]])
                rec = dict(cx=cx, cy=cy, R=float(cc[:, 0].mean()), T=float(cc[:, 1].mean()), P=float(cc[:, 2].mean()),
                           qrs_p=float(rr[iq] / rr[ip]))
                rec["score"] = rec["R"] + rec["T"] + rec["P"]
                if (cx, cy) == P["centre"]:
                    pk[preset + "_nominal"] = rec
                if best is None or rec["score"] > best["score"]:
                    best = rec
        pk[preset + "_best"] = best
    qp = np.mean([pk["ptb49_nominal"]["qrs_p"], pk["kiel36_nominal"]["qrs_p"]])
    out["qrs_p"] = float(qp)
    out["implied_kvent"] = float(k_vent * QRS_P_MEASURED / qp)
    out["mcg"] = pk
    out["ecg"] = {k: v[::2].round(4).tolist() for k, v in L.items()}       # 8 ms, for figures
    return out


def run_heart(job):
    cid, conduction, params, seed = job
    params = dict(params or {})
    orientation = params.pop("orientation", None)
    from ..inverse.grid import SourceGrid
    from ..physics import leadfield as lf
    from .whole_heart import WholeHeartSimulator, load_whole_heart
    h = load_whole_heart("healthy", cid, orientation=orientation)
    sim = WholeHeartSimulator(h, conduction=conduction, **params)
    refs = _refs()
    grid = SourceGrid()
    t_ms = np.arange(-50, 650, 4.0)
    rows = []
    for lab in SCENARIOS:
        act = sim.sample(lab, np.random.default_rng(seed + int(cid)))
        m = beat_metrics(h, sim, act, grid, t_ms, refs, lf.K_VENT)
        rows.append(dict(heart=cid, scenario=lab, **m))
    return rows


def _hearts(s):
    if "-" in s:
        a, b = s.split("-")
        return [f"{i:02d}" for i in range(int(a), int(b) + 1)]
    return s.split(",")


def summarise(rows, out):
    keys = ["qrs_ms", "qrs_axis", "t_axis", "qrs_t_angle", "t_ii_sign", "v1_rs", "v6_rs", "transition", "ii_qrs_pp_mV",
            "lv_breakthrough_ms", "septum_lr_ms", "rv_minus_lv_end_ms", "late_z_uvc", "late_lv_frac", "qrs_p",
            "implied_kvent"]
    res, lines = {}, ["| metric | " + " | ".join(SCENARIOS) + " | target (scenario) | pass |", "|---|" + "---|" * (len(SCENARIOS) + 2)]
    for k in keys:
        cells, tgt, ok = [], "", ""
        for s in SCENARIOS:
            v = [r[k] for r in rows if r["scenario"] == s and k in r]
            if not v:
                cells.append("–"); continue
            med = float(np.median(v)); res.setdefault(s, {})[k] = dict(median=med, min=float(np.min(v)), max=float(np.max(v)))
            cells.append(f"{med:.3g} [{np.min(v):.3g}, {np.max(v):.3g}]")
            if (k, s) in TARGETS:
                lo, hi = TARGETS[(k, s)]
                frac = float(np.mean([(lo <= x <= hi) for x in v]))
                tgt += f"{s}: {lo}..{hi} "
                ok += f"{s}: {frac:.0%} "
                res[s][k]["pass_frac"] = frac
        lines.append(f"| {k} | " + " | ".join(cells) + f" | {tgt} | {ok} |")
    for preset in ("ptb49", "kiel36"):
        for which in ("nominal", "best"):
            for s in ("normal",):
                rr = [r["mcg"][f"{preset}_{which}"] for r in rows if r["scenario"] == s]
                mean = {m: float(np.mean([x[m] for x in rr])) for m in ("R", "T", "P")}
                cen = [(x["cx"], x["cy"]) for x in rr]
                res.setdefault("mcg", {})[f"{preset}_{which}"] = dict(**mean, centres=cen)
                lines.append(f"| MCG {preset} {which} (normal) | R {mean['R']:.2f} T {mean['T']:.2f} P {mean['P']:.2f} | centres {cen[:6]} | | | |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    passed = [v.get("pass_frac", None) for s in SCENARIOS for v in res.get(s, {}).values() if isinstance(v, dict)]
    passed = [p for p in passed if p is not None]
    return float(np.mean(passed)) if passed else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hearts", default="01-12")
    ap.add_argument("--conduction", default="endo_layer")
    ap.add_argument("--params", default="{}", help="JSON dict of conduction parameters")
    ap.add_argument("--out", default="runs/conduction/baseline")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--eikonal", default=None, help='activation solver: "fim" (default) or "graph"')
    a = ap.parse_args(argv)
    if a.eikonal:                                     # inherited by the worker processes
        import os
        from .eikonal import eikonal_method
        os.environ["CARDIOMAG_EIKONAL"] = eikonal_method(a.eikonal)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    params = json.loads(a.params)
    jobs = [(cid, a.conduction, params, a.seed) for cid in _hearts(a.hearts)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_heart, jobs):
            rows += r
            print(f"  heart {r[0]['heart']} done", flush=True)
    from .eikonal import eikonal_method
    json.dump(dict(conduction=a.conduction, params=params, eikonal=eikonal_method(), rows=rows), open(out / "rows.json", "w"))
    score = summarise(rows, out)
    print((out / "summary.md").read_text())
    print(f"[conduction-check] mean pass fraction {score:.2f} -> {out}")


if __name__ == "__main__":
    main()
