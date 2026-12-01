"""Automated calibration of the rule-based Purkinje model ("purkinje" conduction in whole_heart.py).

    python -m cardiomag.sim.calibrate_conduction --hearts 01,03,05,07,09,11 --generations 14 \
        --out runs/conduction/calib

Search: separable CMA-ES (diagonal covariance) in a normalised [0, 1] box over PARAMS, starting from the
hand-tuned 3 m/s setting. Each candidate is scored on the training hearts (normal, LBBB and RBBB beats) by
`loss`: hinge penalties outside physiological ranges (activation timing, ECG axes and R/S pattern, QRS-T
angle) plus a small reward for the agreement of simulated and measured PTB MCG maps at the anatomical
array position (Kiel maps are left out: their channel signs were inferred with the old model).

One persistent worker process per heart keeps the mesh, the simulator and the cached voxel lumping, so an
evaluation is one eikonal solve per beat plus the forward models. Every evaluation is appended to
evals.jsonl; best.json holds the best parameters and their per-term breakdown.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

PARAMS = {                     # name: (lo, hi)
    "v_pk": (1.5, 4.0), "z_max_lv": (0.85, 0.99), "z_max_rv": (0.80, 0.99), "z_max_sept": (0.60, 0.97),
    "rho_pk": (0.05, 0.35), "vl_scale": (0.9, 1.5), "vt_scale": (0.9, 1.6), "rv_delay": (0.0, 15.0),
    "apd_rho": (0.0, 40.0), "apd_z": (-50.0, 10.0), "apd_at": (0.3, 1.5),
}
START = dict(v_pk=3.0, z_max_lv=0.97, z_max_rv=0.95, z_max_sept=0.9, rho_pk=0.2, vl_scale=1.0, vt_scale=1.0,
             rv_delay=6.0, apd_rho=20.0, apd_z=-20.0, apd_at=1.0)
SCEN = ["normal", "lbbb", "rbbb"]


def to_sim_params(p):
    """Search parameters -> WholeHeartSimulator kwargs."""
    q = dict(p)
    rv = q.pop("rv_delay")
    q["rv_site"] = (0.35, rv)
    return q


# ------------------------------------------------------------------------------------------ loss
def _hinge(x, lo, hi, scale):
    return max(lo - x, 0.0, x - hi) / scale


def _axis_hinge(a, lo, hi, scale):
    if lo <= a <= hi:
        return 0.0
    d = min(abs((a - lo + 180) % 360 - 180), abs((a - hi + 180) % 360 - 180))
    return d / scale


def _log_hinge(x, lo, hi):
    lx = np.log(max(x, 1e-6))
    return _hinge(lx, np.log(lo) if lo > 0 else -np.inf, np.log(hi) if np.isfinite(hi) else np.inf, np.log(2.0))


TERMS = {   # scenario: [(name, weight, fn(metrics) -> penalty)]
    "normal": [
        ("qrs_ms", 1.0, lambda m: _hinge(m["qrs_ms"], 62, 85, 10)),
        ("qrs_axis", 1.0, lambda m: _axis_hinge(m["qrs_axis"], 0, 75, 20)),
        ("qrs_t_angle", 1.0, lambda m: _hinge(m["qrs_t_angle"], 0, 45, 20)),
        ("t_ii", 1.0, lambda m: 0.0 if m["t_ii_sign"] > 0 else 1.0),
        ("v1_rs", 1.0, lambda m: _log_hinge(m["v1_rs"], 0, 0.8)),
        ("v6_rs", 1.0, lambda m: _log_hinge(m["v6_rs"], 1.5, np.inf)),
        ("transition", 1.0, lambda m: _hinge(m["transition"], 3, 4, 1)),
        ("septum_lr", 0.5, lambda m: _hinge(m["septum_lr_ms"], -99, 0, 5)),
        ("rv_end", 0.5, lambda m: _hinge(m["rv_minus_lv_end_ms"], -99, 0, 5)),
        ("ptb_maps", 0.5, lambda m: 1.0 - 0.5 * (m["mcg"]["ptb49_nominal"]["R"] + m["mcg"]["ptb49_nominal"]["T"])),
    ],
    "lbbb": [
        ("qrs_ms", 0.7, lambda m: _hinge(m["qrs_ms"], 125, 170, 10)),
        ("v1_rs", 0.7, lambda m: _log_hinge(m["v1_rs"], 0, 0.3)),
        ("v6_rs", 0.7, lambda m: _log_hinge(m["v6_rs"], 2.0, np.inf)),
    ],
    "rbbb": [
        ("qrs_ms", 0.7, lambda m: _hinge(m["qrs_ms"], 120, 160, 10)),
        ("v1_rs", 0.7, lambda m: _log_hinge(m["v1_rs"], 1.5, np.inf)),
    ],
}


def loss(rows):
    """Mean over hearts of the weighted penalties; returns (total, {scenario.term: mean penalty})."""
    br = {}
    for r in rows:
        for name, w, fn in TERMS[r["scenario"]]:
            br.setdefault(f"{r['scenario']}.{name}", []).append(w * fn(r))
    br = {k: float(np.mean(v)) for k, v in br.items()}
    return float(sum(br.values())), br


# ------------------------------------------------------------------------------------------ workers
def _worker(cid, conn):
    from ..inverse.grid import SourceGrid, lumping
    from ..physics import leadfield as lf
    from . import conduction_check as C
    from .whole_heart import WholeHeartSimulator, load_whole_heart
    h = load_whole_heart("healthy", cid)
    sim = WholeHeartSimulator(h, conduction="purkinje", **to_sim_params(START))
    refs, grid, t_ms = C._refs(), SourceGrid(), np.arange(-50, 650, 4.0)
    M, mask, _ = lumping(grid, h.points, h.tets, lf.sigma_for(h))
    lump = (M, mask)
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        try:
            sim.cparams = to_sim_params(msg)
            sim._purkinje_setup()
            rows = []
            for lab in SCEN:
                act = sim.sample(lab, np.random.default_rng(100 + int(cid)))
                m = C.beat_metrics(h, sim, act, grid, t_ms, refs, lf.K_VENT, lump=lump, fast=True)
                m.pop("ecg", None)
                rows.append(dict(heart=cid, scenario=lab, **m))
            conn.send(rows)
        except Exception as e:  # noqa: BLE001
            conn.send(f"error: {e!r}")


class Pool:
    def __init__(self, hearts):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for cid in hearts:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(cid, b), daemon=True)
            p.start()
            self.conns.append(a); self.procs.append(p)
        for c in self.conns:
            assert c.recv() == "ready"

    def evaluate(self, params):
        for c in self.conns:
            c.send(params)
        rows = []
        for c in self.conns:
            r = c.recv()
            if isinstance(r, str):
                raise RuntimeError(r)
            rows += r
        return rows

    def close(self):
        for c in self.conns:
            c.send(None)


# ------------------------------------------------------------------------------------------ search
def _denorm(u):
    return {k: float(lo + np.clip(u[i], 0, 1) * (hi - lo)) for i, (k, (lo, hi)) in enumerate(PARAMS.items())}


def _norm(p):
    return np.array([(p[k] - lo) / (hi - lo) for k, (lo, hi) in PARAMS.items()])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hearts", default="01,03,05,07,09,11")
    ap.add_argument("--generations", type=int, default=14)
    ap.add_argument("--popsize", type=int, default=8)
    ap.add_argument("--sigma0", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/conduction/calib")
    ap.add_argument("--start", default=None, help="JSON file with starting search parameters (default: START)")
    ap.add_argument("--eikonal", choices=("graph", "fim"), default=None,
                    help="activation solver for the workers (default: $CARDIOMAG_EIKONAL, else fim)")
    a = ap.parse_args(argv)
    if a.eikonal:
        import os
        os.environ["CARDIOMAG_EIKONAL"] = a.eikonal                         # inherited by the spawned workers
    start = dict(START, **(json.load(open(a.start)) if a.start else {}))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "evals.jsonl", "a")
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    pool = Pool(a.hearts.split(","))
    from .eikonal import eikonal_method
    print(f"[calib] {len(pool.conns)} workers ready in {time.time() - t0:.0f}s, eikonal {eikonal_method()}, "
          f"start {json.dumps({k: round(v, 3) for k, v in start.items()})}", flush=True)
    n = len(PARAMS)
    lam, mu = a.popsize, a.popsize // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    c_sigma = (mueff + 2) / (n + mueff + 5)
    d_sigma = 1 + c_sigma + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1)
    c_c = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    c_1 = 2 / ((n + 1.3) ** 2 + mueff)
    c_mu = min(1 - c_1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    c_1 *= (n + 2) / 3; c_mu *= (n + 2) / 3                                 # separable-CMA learning rates
    mean, sigma, D2 = np.clip(_norm(start), 0, 1), a.sigma0, np.ones(n)
    p_sigma, p_c = np.zeros(n), np.zeros(n)
    chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    best = None

    def score(u, tag):
        nonlocal best
        p = _denorm(u)
        t1 = time.time()
        rows = pool.evaluate(p)
        L, br = loss(rows)
        rec = dict(tag=tag, loss=L, params=p, breakdown=br, seconds=time.time() - t1)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if best is None or L < best["loss"]:
            best = rec
            json.dump(dict(best, rows=rows), open(out / "best.json", "w"), indent=1)
        return L

    L0 = score(mean, "start")
    print(f"[calib] start loss {L0:.3f}", flush=True)
    for g in range(a.generations):
        z = rng.standard_normal((lam, n))
        y = z * np.sqrt(D2)
        X = mean + sigma * y
        L = np.array([score(x, f"g{g}") for x in X])
        idx = np.argsort(L)[:mu]
        y_w = (w[:, None] * y[idx]).sum(0)
        mean = np.clip(mean + sigma * y_w, 0, 1)
        p_sigma = (1 - c_sigma) * p_sigma + np.sqrt(c_sigma * (2 - c_sigma) * mueff) * y_w / np.sqrt(D2)
        h_sig = np.linalg.norm(p_sigma) / np.sqrt(1 - (1 - c_sigma) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi_n
        p_c = (1 - c_c) * p_c + h_sig * np.sqrt(c_c * (2 - c_c) * mueff) * y_w
        D2 = (1 - c_1 - c_mu) * D2 + c_1 * p_c ** 2 + c_mu * (w[:, None] * y[idx] ** 2).sum(0)
        sigma *= np.exp((c_sigma / d_sigma) * (np.linalg.norm(p_sigma) / chi_n - 1))
        sigma = float(np.clip(sigma, 0.02, 0.4))
        Lm = score(mean, f"g{g}-mean")
        print(f"[calib] gen {g + 1}/{a.generations}: best {L.min():.3f} mean-point {Lm:.3f} overall best {best['loss']:.3f} "
              f"sigma {sigma:.3f} ({time.time() - t0:.0f}s)", flush=True)
    pool.close()
    print("[calib] best params:", json.dumps(best["params"]))
    print("[calib] breakdown:", json.dumps({k: round(v, 3) for k, v in best["breakdown"].items()}))


if __name__ == "__main__":
    main()
