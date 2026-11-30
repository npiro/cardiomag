"""Validate the activation solvers: edge-graph shortest paths ("graph") vs tetrahedral FIM ("fim").

    python scripts/validate_eikonal.py [--hearts 01,02,03] [--out runs/eikonal]

1. Exact solutions on a jittered cube mesh (1.9 mm): plane wave and point source (exact times seeded within
   3 mm), isotropic and 3:1 anisotropic with an oblique fibre.
2. Reference activation of the biatrial models S1-S4 (DREAM, Gillette et al.): mean absolute error of each
   solver with nominal velocities, sinus onsets and interatrial connections (the setting GRAPH_FACTOR was
   calibrated on), plus the best global velocity factor for each.
3. Whole hearts (normal beat): smoothness of the activation time on the display
   surface (deviation of each vertex from the median of its neighbours: the triangle-scale noise seen in the
   viewer's surface-current arrows), solver time, and the change in activation timing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiomag.io import hearts as H  # noqa: E402
from cardiomag.sim.eikonal import make_solver  # noqa: E402
from cardiomag.sim.scenarios import AtrialSimulator  # noqa: E402


def cube(n=16, L=0.03, jitter=0.25, seed=0):
    g = np.linspace(0, L, n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = np.arange(pts.shape[0]).reshape(n + 1, n + 1, n + 1)
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = [idx[i, j, k], idx[i + 1, j, k], idx[i, j + 1, k], idx[i + 1, j + 1, k],
                     idx[i, j, k + 1], idx[i + 1, j, k + 1], idx[i, j + 1, k + 1], idx[i + 1, j + 1, k + 1]]
                for t in ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)):
                    tets.append([c[q] for q in t])
    h = L / n
    inner = np.all((pts > 1e-12) & (pts < L - 1e-12), axis=1)
    pts = pts.copy()
    pts[inner] += np.random.default_rng(seed).uniform(-jitter, jitter, (inner.sum(), 3)) * h
    return pts, np.array(tets)


def exact_cases():
    pts, tets = cube()
    d = pts * 1e3
    rows = []
    for name, f, vl, vt in [("isotropic", [1, 0, 0], 0.6, 0.6),
                            ("anisotropic 3:1, oblique fibre", list(np.ones(3) / np.sqrt(3)), 0.6, 0.2)]:
        fu = np.array(f, float)
        M = np.eye(3) / vt ** 2 + (1 / vl ** 2 - 1 / vt ** 2) * np.outer(fu, fu)
        dist = lambda r: np.sqrt(np.einsum("ij,jk,ik->i", r, M, r))
        yy, zz = np.meshgrid(np.linspace(0, 30, 121), np.linspace(0, 30, 121))
        fp = np.c_[np.zeros(yy.size), yy.ravel(), zz.ravel()]
        exact_pw = np.array([dist(p - fp).min() for p in d])
        c = np.array([15.0, 15.0, 15.0])
        exact_ps = dist(d - c)
        seed = np.flatnonzero(np.linalg.norm(d - c, axis=1) < 3.0)
        cases = [("plane wave", [(np.flatnonzero(d[:, 0] < 1e-6), 0.0)], exact_pw, d[:, 0] > 5),
                 ("point source", [(np.array([i]), exact_ps[i]) for i in seed], exact_ps, np.linalg.norm(d - c, axis=1) > 6)]
        for case, stim, exact, sel in cases:
            for m in ("graph", "fim"):
                s = make_solver(pts, tets, np.tile(fu, (len(tets), 1)), m)
                at = s.solve(np.full(len(tets), vl), np.full(len(tets), vt), stim)
                e = at[sel] - exact[sel]
                rows.append(dict(medium=name, case=case, solver=m, mean_ms=float(e.mean()), sd_ms=float(e.std()),
                                 max_abs_ms=float(np.abs(e).max()), t_max_ms=float(exact[sel].max())))
    return rows


def atrial_reference():
    rows = []
    for p in ("S1", "S2", "S3", "S4"):
        h = H.load_biatrial(p, with_torso=False)
        ref = h.reference_at - np.nanmin(h.reference_at)
        for m in ("graph", "fim"):
            sim = AtrialSimulator(h, eikonal=m)
            sinus = [(h.sites[k], sim.san_onset[k]) for k in sim.san]
            ok = np.isfinite(ref)

            def run(fac):
                t = time.time()
                at = sim._solve(sim.vl0 * fac, sim.vt0 * fac, sinus, sim.connections, sim.blocked)
                v = ok & np.isfinite(at)
                return float(np.abs(at[v] - ref[v]).mean()), time.time() - t

            mae1, dt = run(1.0)
            lo, hi = 0.85, 1.2                                      # golden-section search for the best factor
            gr = (np.sqrt(5) - 1) / 2
            a, b = hi - gr * (hi - lo), lo + gr * (hi - lo)
            fa, fb = run(a)[0], run(b)[0]
            for _ in range(10):
                if fa < fb:
                    hi, b, fb = b, a, fa
                    a = hi - gr * (hi - lo); fa = run(a)[0]
                else:
                    lo, a, fa = a, b, fb
                    b = lo + gr * (hi - lo); fb = run(b)[0]
            best = (a, fa) if fa < fb else (b, fb)
            rows.append(dict(model=p, solver=m, mae_ms_default=mae1, best_factor=float(best[0]),
                             mae_ms_best=float(best[1]), seconds=dt, n_nodes=int(h.n_nodes)))
            print(f"  atria {p} {m}: MAE {mae1:.2f} ms (default factor), best factor {best[0]:.3f} -> {best[1]:.2f} ms, "
                  f"{dt:.1f}s", flush=True)
    return rows


def whole_hearts(hearts):
    from cardiomag.sim.whole_heart import WholeHeartSimulator, load_whole_heart
    from cardiomag.viz.build_viewer import _vertex_nodes
    from cardiomag.viz.surface import strocchi_full_surface
    rows = []
    for cid in hearts:
        h = load_whole_heart("healthy", cid)
        surf = strocchi_full_surface(h.frame)
        verts, tris = surf[0], surf[1]
        vn = _vertex_nodes(h, surf)
        nb = [set() for _ in range(len(verts))]
        for t in tris:
            for i in t:
                nb[i].update(t)
        res = {}
        for m in ("graph", "fim"):
            sim = WholeHeartSimulator(h, eikonal=m)
            t = time.time()
            a = sim.sample("normal", np.random.default_rng(100 + int(cid)))
            dt = time.time() - t
            A = np.where(vn >= 0, a.at_ms[np.maximum(vn, 0)], np.nan)
            vent = (vn >= 0) & sim.vent[np.maximum(vn, 0)] & np.isfinite(A)
            dev = []
            for i in np.flatnonzero(vent):
                js = [j for j in nb[i] if j != i and vent[j]]
                if js:
                    dev.append(abs(A[i] - np.median(A[js])))
            dev = np.array(dev)
            at_v = a.at_ms[sim.vent & np.isfinite(a.at_ms)]
            res[m] = a.at_ms
            rows.append(dict(heart=cid, solver=m, seconds=dt, surf_dev_median_ms=float(np.median(dev)),
                             surf_dev_p90_ms=float(np.percentile(dev, 90)), surf_dev_frac_gt2ms=float((dev > 2).mean()),
                             vent_activation_ms=float(at_v.max() - at_v.min())))
            print(f"  heart {cid} {m}: {dt:.1f}s, surface jitter median {np.median(dev):.2f} ms p90 "
                  f"{np.percentile(dev, 90):.2f} ms, ventricular activation {at_v.max() - at_v.min():.1f} ms", flush=True)
        v = np.isfinite(res["graph"]) & np.isfinite(res["fim"])
        d = res["fim"][v] - res["graph"][v]
        rows[-1].update(fim_minus_graph_mean_ms=float(d.mean()), fim_minus_graph_sd_ms=float(d.std()))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hearts", default="01,02,03")
    ap.add_argument("--out", default="runs/eikonal")
    ap.add_argument("--skip", default="", help="comma list of: exact,atria,whole")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    skip = set(filter(None, a.skip.split(",")))
    res = {}
    if "exact" not in skip:
        print("[eikonal] exact solutions", flush=True)
        res["exact"] = exact_cases()
        for r in res["exact"]:
            print(f"  {r['medium']:32s} {r['case']:13s} {r['solver']:5s} error mean {r['mean_ms']:+.3f} sd {r['sd_ms']:.3f} "
                  f"max {r['max_abs_ms']:.3f} ms (T up to {r['t_max_ms']:.0f} ms)", flush=True)
    if "atria" not in skip:
        print("[eikonal] biatrial reference activation", flush=True)
        res["atria"] = atrial_reference()
    if "whole" not in skip:
        print("[eikonal] whole hearts", flush=True)
        res["whole"] = whole_hearts(a.hearts.split(","))
    json.dump(res, open(out / "validation.json", "w"), indent=1)
    print(f"[eikonal] wrote {out / 'validation.json'}")


if __name__ == "__main__":
    main()
