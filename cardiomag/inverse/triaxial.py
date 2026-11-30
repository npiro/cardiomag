"""Bz-only vs triaxial (Bx, By, Bz) sensor arrays for the inverse problem.

    python -m cardiomag.inverse.triaxial --out runs/inverse/triaxial

Same held-out hearts and beats as cardiomag.inverse.arrays (17-20, first beat of each scenario). Fields come
from the exact half-space model for every component (grid.gain(model="halfspace"): volume currents
included, so tangential components are correct and dipoles normal to the chest are silent). Both sensor
types get the same white noise per channel, sigma = 0.5 % of the beat's peak |Bz|, so a triaxial array has
three times the channels at equal per-channel noise. Methods: MNE, wMNE, LORETA, sLORETA and the
array-agnostic networks (trained on Bz only; tangential rows enter only through their operators A and Kw).

Information measure: the number of signal modes above the noise, i.e. eigenvalues of the beat's noise-free
data covariance B^T B / T that exceed sigma^2 (averaged over beats).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .bench import SPLIT, _device
from .grid import SourceGrid
from .metrics import compare
from .solvers import PHYSICS

ARRAYS = {
    "8x8 / 25 mm": dict(nx=8, ny=8, spacing_mm=25.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "4x4 / 40 mm": dict(nx=4, ny=4, spacing_mm=40.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "6x6 / 25 mm": dict(nx=6, ny=6, spacing_mm=25.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "12x12 / 25 mm": dict(nx=12, ny=12, spacing_mm=25.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "8x8 / 25 mm, standoff 35 mm": dict(nx=8, ny=8, spacing_mm=25.0, standoff_mm=35.0, centre_mm=(-20.0, 15.0)),
}
KEYS = ["cc_xy", "rel_err_xy", "cc_xy_40mm", "loc_err_mm", "dip_ang_deg"]


def sensors_for(d, spec, mode):
    from .nets import array_sensors
    pos = array_sensors(d, spec)
    if mode == "Bz":
        return pos, np.tile([0.0, 0.0, 1.0], (len(pos), 1))
    return np.repeat(pos, 3, axis=0), np.tile(np.eye(3), (len(pos), 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/inverse/whole_grid64")
    ap.add_argument("--bench", default="runs/inverse/bench")
    ap.add_argument("--out", default="runs/inverse/triaxial")
    ap.add_argument("--noise", type=float, default=0.005)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    from . import nets as N
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    grid = SourceGrid.from_dict(json.load(open(Path(a.data) / "dataset.json"))["grid"])
    dev = _device(a.device)
    nets = {m: N.NetSolver(Path(a.bench) / "models" / m / "model.pt", device=dev)
            for m in ("mne_unet_ra", "unrolled_ra", "mne_unet") if (Path(a.bench) / "models" / m / "model.pt").exists()}
    rows, modes = [], []
    for cid in SPLIT["test"]:
        d = dict(np.load(Path(a.data) / f"{cid}.npz"))
        mask = d["mask"]; c = grid.centres()[mask]; reg = d["region"][mask]
        labels = [str(x) for x in d["label"]]
        beats = [labels.index(l) for l in dict.fromkeys(labels)]
        for aname, spec in ARRAYS.items():
            # noise level from the Bz-only array, shared by both sensor types
            pz, nz = sensors_for(d, spec, "Bz")
            Az = N.HeartOps(d, grid, sensors=pz, normals=nz, model="halfspace").Am
            sig = {b: a.noise * np.abs(d["J"][b].astype(float) @ Az.T).max() for b in beats}
            for mode in ("Bz", "xyz"):
                t0 = time.time()
                pos, nrm = sensors_for(d, spec, mode)
                ops = N.HeartOps(d, grid, sensors=pos, normals=nrm, model="halfspace")
                A = ops.Am
                solvers = {m: PHYSICS[m]().setup(A, c, mask, grid) for m in ("MNE", "wMNE", "LORETA", "sLORETA")}
                for m, n in nets.items():
                    solvers[m] = n.setup(ops, grid)
                for b in beats:
                    J = d["J"][b].astype(float)
                    B = J @ A.T
                    T = B.shape[0]
                    ev = np.linalg.eigvalsh(B.T @ B / T)
                    modes.append(dict(heart=cid, array=aname, mode=mode, n_channels=A.shape[0],
                                      modes_above_noise=int((ev > sig[b] ** 2).sum())))
                    rng = np.random.default_rng(int(cid) * 1000 + b * 10 + (0 if mode == "Bz" else 1))
                    Bn = B + rng.normal(0, sig[b], B.shape)
                    for m, s in solvers.items():
                        X = s.solve(Bn, sig[b])
                        met = compare(X.reshape(T, -1, 3), J.reshape(T, -1, 3), c, d["t_ms"], d["phase"][b], reg,
                                      d["vat"][b][mask])
                        rows.append(dict(heart=cid, beat=b, label=labels[b], array=aname, mode=mode, method=m,
                                         n_channels=A.shape[0], **{k: met[k] for k in KEYS}))
                print(f"  heart {cid} {aname} {mode} ({A.shape[0]} ch): {time.time() - t0:.0f}s", flush=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary(rows, modes, out)


def summary(rows, modes, out):
    arrays = list(dict.fromkeys(r["array"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    res = {}
    lines = ["# Bz-only vs triaxial sensors (held-out hearts 17-20, 32 beats, exact half-space field)", "",
             "Same per-channel noise (0.5 % of the Bz array's peak). Cells: Bz -> xyz.", ""]
    lines += ["## Signal modes above the noise", "", "| array | Bz | xyz |", "|---|---|---|"]
    for ar in arrays:
        v = {md: float(np.mean([x["modes_above_noise"] for x in modes if x["array"] == ar and x["mode"] == md]))
             for md in ("Bz", "xyz")}
        res.setdefault("modes", {})[ar] = v
        lines.append(f"| {ar} | {v['Bz']:.1f} | {v['xyz']:.1f} |")
    for k in KEYS:
        lines += ["", f"## {k}", "", "| method | " + " | ".join(arrays) + " |", "|---|" + "---|" * len(arrays)]
        for m in methods:
            cells = []
            for ar in arrays:
                v = {md: float(np.mean([r[k] for r in rows if r["method"] == m and r["array"] == ar and r["mode"] == md]))
                     for md in ("Bz", "xyz")}
                res.setdefault(k, {}).setdefault(m, {})[ar] = v
                cells.append(f"{v['Bz']:.3g} -> {v['xyz']:.3g}")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    json.dump(res, open(out / "summary.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
