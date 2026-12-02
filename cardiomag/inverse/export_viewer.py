"""Export inverse reconstructions for the viewer's Inverse tab (loaded on demand, not embedded).

    cardiomag-inverse-export --data data/inverse/whole_grid64 --bench runs/inverse/bench --out viewer/inv

For each test heart (17-20) and scenario, the first beat is reconstructed by every method at the
benchmark's first noise level with the benchmark's own noise seed, so the per-beat metrics in
results.csv apply exactly. Writes:
  index.json             hearts (anatomy surface, voxel centres, sensors), beats, methods, per-beat metrics
  <cid>_<label>.bin      gzip of concatenated arrays (layout in index.json): noisy B (float32, T x S),
                         per-frame current scales (float32, T) and int8 currents (T x 3Km) for the truth
                         and each method, per-frame errors (float32, T) for each method.
Each beat in index.json carries `anomaly`, where the anomaly is (cardiomag.sim.anomaly), for the viewer's pins.

    cardiomag-inverse-export --anomaly-only [--data ... --out viewer/inv]

adds only the anomaly descriptors to an existing index.json (no reconstructions are recomputed).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np

from .bench import SPLIT, _device
from .grid import SourceGrid, gain
from .metrics import compare
from .solvers import PHYSICS

METHODS = ["MNE", "wMNE", "LORETA", "sLORETA", "LCMV", "L21", "ECD", "ModelFit", "mlp", "mlp_pi", "mne_unet",
           "unrolled", "mne_unet_ra", "unrolled_ra"]
SHOW = ["rel_err_xy", "cc_xy", "cc_xy_40mm", "loc_err_mm", "dip_ang_deg", "region_cc", "at_err_ms"]


def _q8(X):
    """Per-frame int8 quantisation: X (T, P) -> scales (T,), int8 (T, P)."""
    s = np.abs(X).max(1)
    s[s == 0] = 1.0
    return (s / 127).astype(np.float32), np.round(X / s[:, None] * 127).astype(np.int8)


def _frame_err(X, J):
    """Per-frame (x, y) relative error and uncentred correlation."""
    T = J.shape[0]
    Xa, Ja = X.reshape(T, -1, 3)[..., :2].reshape(T, -1), J.reshape(T, -1, 3)[..., :2].reshape(T, -1)
    nj = np.linalg.norm(Ja, axis=1) + 1e-30
    rel = np.linalg.norm(Xa - Ja, axis=1) / nj
    cc = (Xa * Ja).sum(1) / (np.linalg.norm(Xa, axis=1) * nj + 1e-30)
    return rel.astype(np.float32), cc.astype(np.float32)


def _replay(cid, classes, beats, seed, phases):
    """Anomaly descriptors for a dataset written before simulate.py stored them. The simulator's random draws
    do not depend on the eikonal solution, so replaying sample() with a no-op solver reproduces every beat's
    parameters (scar centre and radius, ectopic focus, AV delay, APD) exactly; see _check for the test."""
    from unittest import mock

    from ..sim import whole_heart as wh
    from ..sim.anomaly import describe

    class _NoSolve:
        def __init__(self, n):
            self.n = n

        def solve(self, *a, **k):
            return np.zeros(self.n)

    h = wh.load_whole_heart("healthy", cid)
    with mock.patch.object(wh, "make_solver", lambda pts, *a, **k: _NoSolve(len(pts))):
        sim = wh.WholeHeartSimulator(h)
    rng = np.random.default_rng(seed + 1000 * int(cid))           # simulate.main: job seed = seed + 1000 * heart
    out, i = [], 0
    for lab in classes:
        for _ in range(beats):
            act = sim.sample(lab, rng)
            out.append(describe(sim, act, phase=phases[i]))
            i += 1
    return out


def _phase_dict(d, b, c_region):
    """Beat windows from the stored phase (P onset, QRS onset, QRS end, T end) + P end from the voxel ATs
    (90th percentile of the atrial voxels: voxels on the AV ring also hold late ventricular nodes)."""
    ph = [float(x) for x in d["phase"][b]]
    vat = d["vat"][b][d["mask"]]
    atr = np.isin(c_region, [2, 3]) & np.isfinite(vat)
    p_end = float(np.percentile(vat[atr], 90)) if atr.any() else ph[1]
    return dict(p_on=ph[0], p_end=min(p_end, ph[1]), qrs_on=ph[1], qrs_end=ph[2], t_end=ph[3])


def _check(d, b, an, centres):
    """Consistency of a replayed descriptor with the stored beat: scar voxels never activate (vat NaN where the
    normal beat has a value), an ectopic focus is the earliest atrial voxel. Returns a note or ''."""
    lab = an["label"] if an else ""
    vat = d["vat"][b][d["mask"]]
    if lab == "scar":
        labels = [str(x) for x in d["label"]]
        ref = d["vat"][labels.index("normal")][d["mask"]]
        dead = np.flatnonzero(~np.isfinite(vat) & np.isfinite(ref))
        if not dead.size:
            return "no silent voxels"
        dist = np.linalg.norm(centres[dead] - np.array(an["centre_mm"]), axis=1)
        frac = float((dist <= an["radius_mm"] + 9).mean())
        return f"{dead.size} silent voxels, {frac:.0%} inside r+9 mm" if frac < 0.9 else ""
    if lab == "ectopic_atrial":
        ok = np.isfinite(vat)
        k = np.flatnonzero(ok)[np.argmin(vat[ok])]
        dist = float(np.linalg.norm(centres[k] - np.array(an["centre_mm"])))
        # 20 mm: a voxel's AT is the mean over its nodes, and a focus voxel can mix in late tissue (other atrium,
        # AV ring); replays checked on the test hearts give 3-16 mm, against 18-85 mm for another beat's focus
        return f"earliest voxel {dist:.0f} mm from the focus" if dist > 20 else ""
    return ""


def anomalies(data_dir, cid, d, centres, region):
    """One descriptor (or None) per beat in the heart's npz: stored by simulate.py, else replayed (and checked)."""
    if "anomaly" in d:
        return [json.loads(str(s)) for s in d["anomaly"]]
    meta = json.load(open(Path(data_dir) / "dataset.json"))
    phases = [_phase_dict(d, b, region) for b in range(len(d["label"]))]
    out = _replay(cid, meta["classes"], int(meta["beats_per_class"]), int(meta.get("seed", 0)), phases)
    labels = [str(x) for x in d["label"]]
    if [a["label"] if a else lab for a, lab in zip(out, labels)] != labels:
        raise RuntimeError(f"heart {cid}: replayed classes do not match the dataset")
    for b, an in enumerate(out):
        note = _check(d, b, an, centres)
        if note:
            raise RuntimeError(f"heart {cid} beat {b} ({labels[b]}): replay does not match the data ({note})")
    return out


def annotate(data_dir, out_dir):
    """Add `anomaly` to every beat of an existing index.json."""
    from .grid import SourceGrid
    out = Path(out_dir)
    index = json.load(open(out / "index.json"))
    grid = SourceGrid.from_dict(json.load(open(Path(data_dir) / "dataset.json"))["grid"])
    for cid, H in index["hearts"].items():
        d = dict(np.load(Path(data_dir) / f"{cid}.npz"))
        c = grid.centres()[d["mask"]] * 1e3
        an = anomalies(data_dir, cid, d, c, d["region"][d["mask"]])
        for beat in H["beats"]:
            beat["anomaly"] = an[beat["beat"]]
            a = beat["anomaly"]
            print(f"  heart {cid} {beat['label']:15s}", (a["kind"], a["centre_mm"], a["window"], a["window_ms"]) if a else "-",
                  flush=True)
    (out / "index.json").write_text(json.dumps(index))
    print(f"[inverse-export] anomaly descriptors added to {out / 'index.json'}")


def main(argv=None):
    from ..sim.whole_heart import load_whole_heart
    from ..viz.build_viewer import _b64, _surface_payload
    from ..viz.surface import strocchi_full_surface

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/inverse/whole_grid64")
    ap.add_argument("--bench", default="runs/inverse/bench")
    ap.add_argument("--out", default="viewer/inv")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--modelfit", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--anomaly-only", action="store_true", help="only add anomaly descriptors to an existing index.json")
    a = ap.parse_args(argv)
    if a.anomaly_only:
        annotate(a.data, a.out)
        return
    out, bench = Path(a.out), Path(a.bench)
    out.mkdir(parents=True, exist_ok=True)
    grid = SourceGrid.from_dict(json.load(open(Path(a.data) / "dataset.json"))["grid"])
    methods = [m for m in a.methods.split(",") if m]
    def _rel(v):                                   # relative noise levels only (physical ones are strings)
        try:
            return float(v)
        except ValueError:
            return None
    noises = sorted({_rel(r["noise"]) for r in csv.DictReader(open(bench / "results.csv"))} - {None})
    nz = noises[0]
    res = {}
    for r in csv.DictReader(open(bench / "results.csv")):
        if _rel(r["noise"]) == nz:
            res[(r["heart"], int(r["beat"]), r["method"])] = {k: float(r[k]) for k in SHOW + ["class_correct"]
                                                               if r.get(k) not in (None, "")}
    nets = {}
    ml = [m for m in methods if (bench / "models" / m / "model.pt").exists()]
    methods = [m for m in methods if m in PHYSICS or m == "ModelFit" or m in ml]
    if ml:
        from . import nets as N
        dev = _device(a.device)
        nets = {m: N.NetSolver(bench / "models" / m / "model.pt", device=dev) for m in ml}

    from .nets import ARRAY_RANGE, DATA_STANDOFF_MM
    from .simulate import ARRAY
    index = dict(noise=nz, methods=methods, metrics=SHOW, hearts={},
                 grid=dict(lo_mm=list(grid.lo_mm), shape=list(grid.shape), spacing_mm=grid.spacing_mm),
                 array=dict(nx=ARRAY["nx"], ny=ARRAY["ny"], spacing_mm=ARRAY["spacing_mm"],
                            standoff_mm=ARRAY["standoff_mm"], centre_mm=list(ARRAY["centre_mm"])),
                 array_range=ARRAY_RANGE)
    for cid in SPLIT["test"]:
        f = Path(a.data) / f"{cid}.npz"
        if not f.exists():
            continue
        d = dict(np.load(f))
        mask = d["mask"]
        c = grid.centres()[mask]
        A = gain(c, d["sensors"], d["normals"]) * 1e3
        solvers = {m: PHYSICS[m]().setup(A, c, mask, grid) for m in methods if m in PHYSICS}
        if "ModelFit" in methods:
            from .modelfit import ModelFit
            t0 = time.time()
            solvers["ModelFit"] = ModelFit(per_class=a.modelfit).build(cid, grid, d["t_ms"], A, mask)
            print(f"  heart {cid}: ModelFit library in {time.time() - t0:.0f}s", flush=True)
        if nets:
            from .nets import HeartOps
            ops = HeartOps(d, grid)
            for m, n in nets.items():
                solvers[m] = n.setup(ops, grid)
        h = load_whole_heart("healthy", cid)
        surf = _surface_payload(*strocchi_full_surface(h.frame))
        beats = []
        labels = [str(x) for x in d["label"]]
        anoms = anomalies(a.data, cid, d, c * 1e3, d["region"][mask])
        for lab in dict.fromkeys(labels):
            b = labels.index(lab)
            B, J = d["B"][b].astype(float), d["J"][b].astype(float)
            rng = np.random.default_rng(int(cid) * 1000 + b * 10 + noises.index(nz))
            sigma = nz * np.abs(B).max()
            Bn = B + rng.normal(0, sigma, B.shape)
            parts, layout, off = [], {}, 0

            def put(name, arr):
                nonlocal off
                arr = np.ascontiguousarray(arr)
                layout[name] = dict(off=off, dtype=str(arr.dtype), shape=list(arr.shape))
                parts.append(arr.tobytes()); off += arr.nbytes
                pad = (-off) % 4                                    # keep typed-array views aligned
                if pad:
                    parts.append(b"\0" * pad); off += pad

            put("B", Bn.astype(np.float32))
            s, q = _q8(J); put("truth.s", s); put("truth.q", q)
            post = None
            for m in methods:
                if m not in solvers:
                    continue
                X = solvers[m].solve(Bn, sigma)
                s, q = _q8(X); put(f"{m}.s", s); put(f"{m}.q", q)
                rel, cc = _frame_err(X, J); put(f"{m}.rel", rel); put(f"{m}.cc", cc)
                if (cid, b, m) not in res:          # not in the benchmark (e.g. the _ra nets): score it here
                    T = J.shape[0]
                    met = compare(X.reshape(T, -1, 3), J.reshape(T, -1, 3), c, d["t_ms"], d["phase"][b],
                                  d["region"][mask], d["vat"][b][mask])
                    res[(cid, b, m)] = {k: float(met[k]) for k in SHOW if k in met}
                if m == "ModelFit":
                    post = {k: round(v, 4) for k, v in solvers[m].posterior.items()}
            fn = f"{cid}_{lab}.bin"
            (out / fn).write_bytes(gzip.compress(b"".join(parts), 6))
            nrm = np.linalg.norm(J.reshape(J.shape[0], -1, 3), axis=2).sum(1)
            beats.append(dict(label=lab, beat=b, file=fn, layout=layout, phase=[float(x) for x in d["phase"][b]],
                              sigma=float(sigma),
                              energy=(nrm / nrm.max()).round(4).tolist(), posterior=post, anomaly=anoms[b],
                              metrics={m: res.get((cid, b, m), {}) for m in methods}))
            print(f"  heart {cid} {lab}: {(out / fn).stat().st_size / 1e6:.2f} MB", flush=True)
        index["hearts"][cid] = dict(surface=surf, vox=_b64((c * 1e3).astype(np.float32)), n_vox=int(c.shape[0]),
                                    sensors=(d["sensors"] * 1e3).round(2).tolist(), t_ms=d["t_ms"].tolist(),
                                    skin_z_mm=float(d["sensors"][0, 2] * 1e3 - DATA_STANDOFF_MM),
                                    region=d["region"][mask].astype(int).tolist(), beats=beats)
    (out / "index.json").write_text(json.dumps(index))
    tot = sum(p.stat().st_size for p in out.iterdir())
    print(f"[inverse-export] {out} ({tot / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
