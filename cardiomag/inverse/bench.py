"""Benchmark inverse solvers on held-out hearts.

    cardiomag-inverse-bench --data data/inverse/whole_grid64 --out runs/inverse/bench \
        [--physics MNE,wMNE,LORETA,sLORETA,LCMV,L21,ECD] [--ml mlp,mlp_pi,mne_unet,unrolled] \
        [--epochs 20] [--device auto] [--noise 0.005,0.02,15fT,noise.csv@16] [--modelfit 6] [--reuse]

Hearts 01-12 train, 13-16 validation, 17-20 test (as in the detection datasets). Noise, a comma-separated
list of levels, each evaluated separately with the same realisation for every method:
  0.005            white Gaussian, std = 0.005 x the beat's peak |B| (relative; the original convention)
  15fT             white sensor noise, 15 fT/sqrt(Hz) at the dataset's sample rate (physical units)
  noise.csv[@16]   a measured noise spectrum (cardiomag.physics.noise; @16: 16 averaged beats)
The solvers' noise level (discrepancy / regularisation) is the realisation's per-sample rms. Writes results.csv (one row per
method x beat x noise), summary.md and figures (summary bars, example reconstructions).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .grid import SourceGrid, gain
from .metrics import compare
from .solvers import PHYSICS

SPLIT = dict(train=[f"{i:02d}" for i in range(1, 13)], val=[f"{i:02d}" for i in range(13, 17)],
             test=[f"{i:02d}" for i in range(17, 21)])
KEY = ["rel_err", "rel_err_xy", "cc_xy", "rel_err_xy_40mm", "cc_xy_40mm", "loc_err_mm", "dip_ang_deg", "region_cc",
       "at_err_ms", "rel_err_xy_P", "rel_err_xy_QRS", "rel_err_xy_T"]


def _device(name):
    import torch
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/inverse/whole_grid64")
    ap.add_argument("--out", default="runs/inverse/bench")
    ap.add_argument("--physics", default=",".join(PHYSICS))
    ap.add_argument("--ml", default="mlp,mlp_pi,mne_unet,unrolled")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--noise", default="0.005,0.02",
                    help="comma-separated: fractions of peak |B| (0.005), white fT/sqrt(Hz) (15fT), measured spectrum (noise.csv[@N])")
    ap.add_argument("--modelfit", type=int, default=6, help="model-based inversion: candidates per class (0 = off)")
    ap.add_argument("--reuse", action="store_true", help="reuse trained models in <out>/models/<name>")
    ap.add_argument("--test-beats", type=int, default=0, help="limit beats per test heart (0 = all)")
    ap.add_argument("--figures-only", action="store_true", help="redraw summary + figures from <out>")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.figures_only:
        return redraw(out)
    grid = SourceGrid.from_dict(json.load(open(Path(a.data) / "dataset.json"))["grid"])
    noises = [_noise_entry(x) for x in a.noise.split(",") if x.strip()]
    phys = [m for m in a.physics.split(",") if m]
    mls = [m for m in a.ml.split(",") if m]
    log = open(out / "log.txt", "a")

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True); log.write(s + "\n"); log.flush()

    nets = {}
    if mls:
        from . import nets as N
        dev = _device(a.device)
        say(f"[bench] device {dev}")
        tr = N.load_split(a.data, SPLIT["train"], grid)
        va = N.load_split(a.data, SPLIT["val"], grid)
        for m in mls:
            ck = out / "models" / m / "model.pt"
            if not (a.reuse and ck.exists()):
                say(f"[bench] training {m} on {len(tr)} hearts")
                N.train_model(m, tr, va, grid, ck.parent, device=dev, epochs=a.epochs, log=say)
            nets[m] = N.NetSolver(ck, device=dev)
        del tr, va

    rows = []
    test = [f for f in SPLIT["test"] if (Path(a.data) / f"{f}.npz").exists()]
    examples = {}
    for cid in test:
        d = dict(np.load(Path(a.data) / f"{cid}.npz"))
        mask = d["mask"]
        c = grid.centres()[mask]
        A = gain(c, d["sensors"], d["normals"]) * 1e3
        solvers = {m: PHYSICS[m]().setup(A, c, mask, grid) for m in phys}
        if a.modelfit:
            from .modelfit import ModelFit
            t0 = time.time()
            solvers["ModelFit"] = ModelFit(per_class=a.modelfit).build(cid, grid, d["t_ms"], A, mask)
            say(f"  heart {cid}: model library ({a.modelfit}/class) in {time.time() - t0:.0f}s")
        if nets:
            from .nets import HeartOps
            ops = HeartOps(d, grid)
            for m, n in nets.items():
                solvers[m] = n.setup(ops, grid)
        reg = d["region"][mask]
        nb = d["B"].shape[0] if not a.test_beats else min(a.test_beats, d["B"].shape[0])
        for b in range(nb):
            B, J = d["B"][b].astype(float), d["J"][b].astype(float)
            T = B.shape[0]
            for nz_i, nzm in enumerate(noises):
                rng = np.random.default_rng(int(cid) * 1000 + b * 10 + nz_i)
                Bn, sigma = _add_noise(nzm, B, d["t_ms"], rng)
                nz = _noise_key(nzm)
                for m, s in solvers.items():
                    t0 = time.time()
                    X = s.solve(Bn, sigma)
                    met = compare(X.reshape(T, -1, 3), J.reshape(T, -1, 3), c, d["t_ms"], d["phase"][b], reg,
                                  d["vat"][b][mask])
                    met["resid"] = float(np.linalg.norm(X @ A.T - Bn) / np.linalg.norm(Bn))
                    met["seconds"] = time.time() - t0
                    if m == "ModelFit":
                        post = s.posterior
                        met["class_correct"] = float(max(post, key=post.get) == str(d["label"][b]))
                    rows.append(dict(method=m, heart=cid, beat=b, label=str(d["label"][b]), noise=nz, **met))
                    key = (str(d["label"][b]), nz)
                    if key[0] in ("normal", "lbbb") and nz_i == 0 and (key[0], m) not in examples:
                        examples[(key[0], m)] = dict(X=X.astype(np.float32), J=J.astype(np.float32), c=c,
                                                     t=d["t_ms"], phase=d["phase"][b], heart=cid)
            say(f"  heart {cid} beat {b + 1}/{nb} {d['label'][b]} done")
    keys = sorted({k for r in rows for k in r})
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    np.savez_compressed(out / "examples.npz", **{f"{l}|{m}|{k}": v for (l, m), e in examples.items()
                                                for k, v in e.items() if k in ("X", "J", "c", "t", "phase")})
    keys = [_noise_key(n) for n in noises]
    summary(rows, out, keys)
    figures(rows, out, examples, keys)
    say(f"[bench] wrote {out}/results.csv, summary.md, figures")


def _noise_entry(s):
    """A bare number is a fraction of the beat's peak |B|; anything else a physics.noise.NoiseModel spec."""
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        from ..physics.noise import NoiseModel
        m = NoiseModel.parse(s)
        if m is None:
            raise ValueError(f"noise {s!r}: no noise")
        return m


def _noise_key(nz):
    return nz if isinstance(nz, float) else nz.label()


def _noise_name(key):
    return f"{key * 100:g}% of peak |B|" if isinstance(key, float) else f"sensor noise {key}"


def _add_noise(nz, B, t_ms, rng):
    """Noisy field (T, S) and the solvers' noise level (per-sample std, same units as B: pT)."""
    if isinstance(nz, float):
        sigma = nz * np.abs(B).max()
        return B + rng.normal(0, sigma, B.shape), sigma
    dt = float(t_ms[1] - t_ms[0]) / 1000.0
    return B + nz.sample(B.T.shape, dt, rng).T, nz.sigma(dt)       # independent per sensor, coloured in time


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def redraw(out):
    rows = []
    for r in csv.DictReader(open(out / "results.csv")):
        rows.append({k: (v if k in ("method", "heart", "label") else (_num(v) if v != "" else np.nan))
                     for k, v in r.items()})
    noises = sorted({r["noise"] for r in rows}, key=lambda k: (isinstance(k, str), str(k) if isinstance(k, str) else k))
    ex = {}
    z = np.load(out / "examples.npz")
    for k in z.files:
        lab, m, f = k.split("|")
        ex.setdefault((lab, m), {})[f] = z[k]
    summary(rows, out, noises)
    figures(rows, out, ex, noises)


def summary(rows, out, noises):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    lines = ["# Inverse-solver benchmark (held-out hearts 17-20)", ""]
    for nz in noises:
        lines += [f"## Noise: {_noise_name(nz)}", "",
                  "| method | " + " | ".join(KEY) + " |", "|" + "---|" * (len(KEY) + 1)]
        for m in methods:
            rr = [r for r in rows if r["method"] == m and r["noise"] == nz]
            vals = [np.nanmean([r.get(k, np.nan) for r in rr]) for k in KEY]
            lines.append(f"| {m} | " + " | ".join(f"{v:.3g}" for v in vals) + " |")
        lines.append("")
    o = [r for r in rows if "at_err_oracle_ms" in r]
    if o:
        lines.append(f"Activation-mapping floor (true field, same estimator): {np.nanmean([r['at_err_oracle_ms'] for r in o]):.1f} ms")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    agg = {m: {str(nz): {k: float(np.nanmean([r.get(k, np.nan) for r in rows if r["method"] == m and r["noise"] == nz]))
                         for k in KEY + ["resid", "seconds"]} for nz in noises} for m in methods}
    json.dump(agg, open(out / "summary.json", "w"), indent=2)


def figures(rows, out, examples, noises):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = list(dict.fromkeys(r["method"] for r in rows))
    show = [("cc_xy", "field correlation (xy) ↑"), ("cc_xy_40mm", "correlation, 40 mm blocks ↑"),
            ("loc_err_mm", "centroid error, mm ↓"), ("dip_ang_deg", "heart-vector angle, ° ↓"),
            ("at_err_ms", "activation-time error, ms ↓"), ("region_cc", "chamber energy correlation ↑")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5))
    x = np.arange(len(methods))
    for ax, (k, lab) in zip(axs.ravel(), show):
        for j, nz in enumerate(noises):
            v = [np.nanmean([r.get(k, np.nan) for r in rows if r["method"] == m and r["noise"] == nz]) for m in methods]
            w = 0.76 / len(noises)
            ax.bar(x + (j - (len(noises) - 1) / 2) * w, v, w * 0.95,
                   label=f"noise {nz * 100:g}%" if isinstance(nz, float) else f"noise {nz}",
                   color=["#2563eb", "#93c5fd", "#c2410c", "#fdba74"][j % 4])
        ax.set_xticks(x); ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=9)
        ax.set_title(lab, fontsize=11); ax.grid(axis="y", alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "summary.png", dpi=130); plt.close(fig)
    # example: coronal (x-y) projection of |J_xy| summed over z, at the QRS energy peak
    for lab in ("normal", "lbbb"):
        ms = [m for m in methods if (lab, m) in examples]
        if not ms:
            continue
        e0 = examples[(lab, ms[0])]
        J, c, t, ph = e0["J"], e0["c"], e0["t"], e0["phase"]
        T = J.shape[0]
        Jr = J.reshape(T, -1, 3)
        sel = (t >= ph[1]) & (t <= ph[2] + 10)
        fi = np.flatnonzero(sel)[np.argmax((Jr[sel] ** 2).sum((1, 2)))]
        n = len(ms) + 1
        cols = min(n, 5)
        rows_ = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rows_, cols, figsize=(3.2 * cols, 3.4 * rows_), squeeze=False)
        for ax in axs.ravel()[n:]:
            ax.axis("off")
        axs = axs.ravel()

        def panel(ax, Y, title):
            Y = Y.reshape(T, -1, 3)[fi]
            xy, col = np.unique(np.round(c[:, :2] * 1e3), axis=0, return_inverse=True)   # sum over depth
            col = col.ravel()
            V = np.stack([np.bincount(col, weights=Y[:, k], minlength=len(xy)) for k in range(2)], 1)
            n = np.linalg.norm(V, axis=1)
            V = V / max(n.max(), 1e-30) * 24.0                           # longest arrow = 2.4 voxels
            ax.quiver(xy[:, 0], xy[:, 1], V[:, 0], V[:, 1], n, cmap="magma_r", angles="xy",
                      scale_units="xy", scale=1, width=0.007, headwidth=3.5)
            ax.set_xlim(c[:, 0].min() * 1e3 - 15, c[:, 0].max() * 1e3 + 15)
            ax.set_ylim(c[:, 1].min() * 1e3 - 15, c[:, 1].max() * 1e3 + 15)
            ax.set_title(title, fontsize=9); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        panel(axs[0], J, f"truth ({lab}, t={t[fi]:.0f} ms)")
        for ax, m in zip(axs[1:], ms):
            panel(ax, examples[(lab, m)]["X"], m)
        fig.tight_layout(); fig.savefig(out / f"example_{lab}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
