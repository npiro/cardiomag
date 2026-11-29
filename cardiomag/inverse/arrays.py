"""Array-agnostic learned inverses and an array sweep.

    cardiomag-inverse-arrays --bench runs/inverse/bench --out runs/inverse/arrays [--reuse]

1. Trains mne_unet_ra and unrolled_ra (same architectures as mne_unet / unrolled) on random Bz grids
   (nets.ARRAY_RANGE: 4-12 x 4-12 sensors, 10-40 mm pitch, 5-40 mm standoff, centre within +-50 mm of the
   dataset's), with 25 % of batches on the dataset's own 8x8 array and its exact forward model. Models go
   to <bench>/models/<name> so the benchmark and viewer export pick them up.
2. Scores physics methods and both net families on held-out hearts 17-20 (first beat of each scenario,
   noise 0.5 % of peak |B|) for a set of arrays. Except for the dataset array, fields come from the voxel
   (grid) forward model, so those columns are mildly optimistic for every method alike.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .bench import SPLIT, _device
from .grid import SourceGrid, gain
from .metrics import compare
from .solvers import PHYSICS

ARRAYS = {
    "8x8 / 25 mm (dataset, exact)": None,
    "8x8 / 25 mm": dict(nx=8, ny=8, spacing_mm=25.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "4x4 / 40 mm": dict(nx=4, ny=4, spacing_mm=40.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "6x6 / 25 mm": dict(nx=6, ny=6, spacing_mm=25.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "12x12 / 15 mm": dict(nx=12, ny=12, spacing_mm=15.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "12x12 / 25 mm": dict(nx=12, ny=12, spacing_mm=25.0, standoff_mm=10.0, centre_mm=(-20.0, 15.0)),
    "8x8 / 25 mm, standoff 35 mm": dict(nx=8, ny=8, spacing_mm=25.0, standoff_mm=35.0, centre_mm=(-20.0, 15.0)),
    "8x8 / 25 mm, shifted 40 mm": dict(nx=8, ny=8, spacing_mm=25.0, standoff_mm=10.0, centre_mm=(20.0, -25.0)),
}
KEYS = ["cc_xy", "rel_err_xy", "cc_xy_40mm", "loc_err_mm", "dip_ang_deg"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/inverse/whole_grid64")
    ap.add_argument("--bench", default="runs/inverse/bench")
    ap.add_argument("--out", default="runs/inverse/arrays")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--noise", type=float, default=0.005)
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args(argv)
    from . import nets as N
    out, bench = Path(a.out), Path(a.bench)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True); log.write(s + "\n"); log.flush()

    grid = SourceGrid.from_dict(json.load(open(Path(a.data) / "dataset.json"))["grid"])
    dev = _device(a.device)
    ra = ["mne_unet_ra", "unrolled_ra"]
    todo = [m for m in ra if not (a.reuse and (bench / "models" / m / "model.pt").exists())]
    if todo:
        tr = N.load_split(a.data, SPLIT["train"], grid)
        va = N.load_split(a.data, SPLIT["val"], grid)
        for m in todo:
            say(f"[arrays] training {m} on random arrays ({dev})")
            N.train_model(m, tr, va, grid, bench / "models" / m, device=dev, epochs=a.epochs, log=say)
        del tr, va
    nets = {m: N.NetSolver(bench / "models" / m / "model.pt", device=dev)
            for m in ["mne_unet", "unrolled"] + ra if (bench / "models" / m / "model.pt").exists()}
    phys = ["MNE", "wMNE", "LORETA", "sLORETA"]

    rows = []
    for cid in SPLIT["test"]:
        d = dict(np.load(Path(a.data) / f"{cid}.npz"))
        mask = d["mask"]
        c = grid.centres()[mask]
        reg = d["region"][mask]
        labels = [str(x) for x in d["label"]]
        beats = [labels.index(l) for l in dict.fromkeys(labels)]
        for aname, spec in ARRAYS.items():
            t0 = time.time()
            sens = d["sensors"] if spec is None else N.array_sensors(d, spec)
            ops = N.HeartOps(d, grid, sensors=None if spec is None else sens)
            A = ops.Am
            solvers = {m: PHYSICS[m]().setup(A, c, mask, grid) for m in phys}
            for m, n in nets.items():
                solvers[m] = n.setup(ops, grid)
            for b in beats:
                J = d["J"][b].astype(float)
                B = d["B"][b].astype(float) if spec is None else J @ A.T
                rng = np.random.default_rng(int(cid) * 1000 + b * 10)
                sigma = a.noise * np.abs(B).max()
                Bn = B + rng.normal(0, sigma, B.shape)
                T = B.shape[0]
                for m, s in solvers.items():
                    X = s.solve(Bn, sigma)
                    met = compare(X.reshape(T, -1, 3), J.reshape(T, -1, 3), c, d["t_ms"], d["phase"][b], reg,
                                  d["vat"][b][mask])
                    rows.append(dict(array=aname, n_sensors=int(sens.shape[0]), method=m, heart=cid, beat=b,
                                     label=labels[b], **{k: met[k] for k in KEYS}))
            say(f"  heart {cid} array {aname}: {time.time() - t0:.0f}s")
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary(rows, out)
    say(f"[arrays] wrote {out}/results.csv, summary.md, summary.json")


def summary(rows, out):
    arrays = list(dict.fromkeys(r["array"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    res = {}
    lines = ["# Inverse methods across sensor arrays (held-out hearts 17-20, 32 beats, noise 0.5 %)", "",
             "Except for the first column, fields come from the voxel forward model.", ""]
    for k in KEYS:
        lines += [f"## {k}", "", "| method | " + " | ".join(arrays) + " |", "|---|" + "---|" * len(arrays)]
        for m in methods:
            vals = []
            for ar in arrays:
                v = float(np.mean([r[k] for r in rows if r["method"] == m and r["array"] == ar]))
                res.setdefault(m, {}).setdefault(ar, {})[k] = v
                vals.append(f"{v:.3g}")
            lines.append(f"| {m} | " + " | ".join(vals) + " |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines))
    json.dump(dict(arrays=arrays, methods=methods, metrics=KEYS, results=res), open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
