"""Paired (sensor field, ground-truth current) beats for inverse-problem benchmarks.

    cardiomag-inverse-data --out data/inverse/whole_grid64 [--hearts 01-20] [--beats 2] [--workers 4]

Per heart (whole-heart model, healthy cohort) and per scenario class, `beats` random beats:
    B  (T, S)  pT     normal field at an 8x8 grid (25 mm), computed from the full tetrahedral model
                      (element dipoles, exact Biot-Savart) - NOT from the voxel grid, so inverse methods
                      are not tested on their own forward model ("inverse crime")
    J  (T, 3Km) nA m  ground truth: element current dipoles summed per source voxel (mask voxels only)
    vat (K,)   ms     mean activation time of the voxel's nodes (for activation-mapping metrics)
    phase      ms     P onset, QRS onset (His), QRS end (last ventricular AT), T end (last RT)
    anomaly    JSON   where the beat's anomaly is (cardiomag.sim.anomaly.describe; "null" for normal beats)
Noise is not baked in. Output: one <cid>.npz per heart + dataset.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..physics import leadfield as lf
from ..physics.sensors import SensorArray
from ..sim import whole_heart as wh
from ..sim.anomaly import describe
from .grid import SourceGrid, lumping

ARRAY = dict(preset="grid", nx=8, ny=8, spacing_mm=25.0, centre_mm=(-20.0, 15.0), standoff_mm=10.0)
T_MS = np.arange(-20.0, 620.0, 4.0)


def _parse_hearts(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += [f"{i:02d}" for i in range(int(a), int(b) + 1)]
        else:
            out.append(f"{int(part):02d}")
    return out


def simulate_heart(job):
    cid, beats, classes, seed, out = job["cid"], job["beats"], job["classes"], job["seed"], Path(job["out"])
    t0 = time.time()
    grid = SourceGrid()
    rng = np.random.default_rng(seed)
    h = wh.load_whole_heart("healthy", cid)
    sim = wh.WholeHeartSimulator(h)
    arr = SensorArray.from_dict(ARRAY)
    pos, nrm = arr.place(h.skin_fn)
    sig = lf.sigma_for(h)
    W = lf.node_leadfield(h.points, h.tets, sig, pos, nrm)
    M, mask, reg = lumping(grid, h.points, h.tets, sig, h.region)
    keep = np.flatnonzero(np.repeat(mask, 3))
    M = M[keep]
    nvox = grid.index(h.points)
    vent = sim.vent
    Bs, Js, VAT, PH, LAB, AN = [], [], [], [], [], []
    for lab in classes:
        for _ in range(beats):
            act = sim.sample(lab, rng)
            Wb, Mb = W, M
            if (act.sigma_scale < 1).any():                       # scar: no current in scar elements
                sb = lf.sigma_for(h, scale=act.sigma_scale)
                Wb = lf.node_leadfield(h.points, h.tets, sb, pos, nrm)
                Mb = lumping(grid, h.points, h.tets, sb)[0][keep]
            B = np.zeros((T_MS.size, pos.shape[0]))
            J = np.zeros((T_MS.size, keep.size))
            for i in range(0, T_MS.size, 32):
                vm = (wh.vm_full(act.at_ms, act.rt_ms, T_MS[i:i + 32]) * 1e-3).astype(np.float64)  # (t, N) V
                B[i:i + 32] = (Wb @ vm.T).T
                J[i:i + 32] = (Mb @ vm.T).T
            at = act.at_ms
            fin = np.isfinite(at)
            vat = np.bincount(nvox[fin], weights=at[fin], minlength=grid.n) / \
                np.maximum(np.bincount(nvox[fin], minlength=grid.n), 1)
            vat[np.bincount(nvox[fin], minlength=grid.n) == 0] = np.nan
            p = act.params
            fv = vent & fin                                       # scar nodes never activate (AT = inf)
            PH.append([float(np.min(at[fin])), float(p["pr_ms"]), float(np.max(at[fv])),
                       float(np.max(act.rt_ms[fv]))])
            Bs.append((B * 1e12).astype(np.float32))
            Js.append((J * 1e9).astype(np.float32))
            VAT.append(vat.astype(np.float32))
            LAB.append(lab)
            AN.append(json.dumps(describe(sim, act)))
    np.savez_compressed(out / f"{cid}.npz", B=np.stack(Bs), J=np.stack(Js), vat=np.stack(VAT),
                        phase=np.array(PH, np.float32), label=np.array(LAB), mask=mask, region=reg,
                        sensors=pos, normals=nrm, t_ms=T_MS, anomaly=np.array(AN))
    return cid, len(LAB), int(mask.sum()), time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/inverse/whole_grid64")
    ap.add_argument("--hearts", default="01-20")
    ap.add_argument("--beats", type=int, default=2, help="beats per class per heart")
    ap.add_argument("--classes", default=",".join(wh.WHOLE_CLASSES))
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hearts, classes = _parse_hearts(a.hearts), a.classes.split(",")
    jobs = [dict(cid=c, beats=a.beats, classes=classes, seed=a.seed + 1000 * int(c), out=str(out)) for c in hearts]
    print(f"[inverse-data] {len(hearts)} hearts x {len(classes)} classes x {a.beats} beats -> {out}", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for cid, n, km, s in ex.map(simulate_heart, jobs):
            print(f"  heart {cid}: {n} beats, {km} source voxels, {s:.0f}s", flush=True)
    json.dump(dict(grid=SourceGrid().to_dict(), array=ARRAY, t_ms=T_MS.tolist(), hearts=hearts, classes=classes,
                   beats_per_class=a.beats, seed=a.seed, units=dict(B="pT", J="nA m", vat="ms"),
                   created=time.strftime("%Y-%m-%d %H:%M")), open(out / "dataset.json", "w"), indent=2)


if __name__ == "__main__":
    main()
