"""Where each simulated anomaly is: a small, JSON-ready descriptor for the viewer's anomaly pins.

    describe(sim, act)            -> dict | None   (None for healthy / normal beats on a healthy anatomy)

The descriptor is ground truth from the simulation, in the heart's body frame (mm; x patient's left,
y superior, z anterior), the same frame as the viewer's surfaces, voxels and sensors:
  kind        "sphere"  lesion with a radius (scar, slow-conduction patch)
              "point"   a site (ectopic focus, AV node, the bundle-branch breakthrough that is missing)
              "points"  several sites (the Bachmann's bundle connections of the biatrial models)
              "region"  a whole compartment (long QT: all ventricular myocardium)
              "anatomy" structural, no single site (heart-failure anatomy)
  centre_mm   pin position (for "points" and "region": the centroid)
  radius_mm   lesion radius ("sphere") or None
  points_mm   the sites for "points"
  window_ms   [t0, t1] when the anomaly acts (P wave, PR interval, QRS or T wave), on the beat's time axis
  window      name of that window ("P", "PR", "QRS", "T")
  title, detail, pin   short texts for the viewer (pin: what the marker itself marks)
"""
from __future__ import annotations

import numpy as np


def _mm(x):
    return [round(float(v) * 1e3, 2) for v in x]


def phases(sim, act) -> dict:
    """P onset / end, QRS onset / end and T end (ms) from the activation (and repolarisation) times."""
    h, at = sim.h, act.at_ms
    fin = np.isfinite(at)
    out = {}
    if h.kind == "atria":
        out.update(p_on=float(at[fin].min()), p_end=float(at[fin].max()))
    elif h.kind == "ventricles":
        out.update(qrs_on=float(at[fin].min()), qrs_end=float(at[fin].max()))
    else:
        vent = sim.vent
        atr = ~vent & fin
        fv = vent & fin
        out.update(p_on=float(at[atr].min()), p_end=float(at[atr].max()), qrs_on=float(at[fv].min()),
                   qrs_end=float(at[fv].max()))
        rt = getattr(act, "rt_ms", None)
        if rt is not None:
            out["t_end"] = float(np.max(rt[fv]))
    return out


def _window(name, ph):
    p_on, qrs_on = ph.get("p_on", 0.0), ph.get("qrs_on", 0.0)
    p_end = ph.get("p_end", qrs_on if "qrs_on" in ph else p_on + 100.0)
    if name == "P":
        return [p_on, p_end]
    if name == "P_onset":
        return [p_on, p_on + 30.0]
    if name == "PR":
        return [p_end, qrs_on]
    if name == "QRS":
        return [qrs_on, ph.get("qrs_end", qrs_on + 100.0)]
    if name == "T":
        q1 = ph.get("qrs_end", qrs_on + 100.0)
        return [q1, ph.get("t_end", q1 + 300.0)]
    raise ValueError(name)


def _centroid(h, nodes):
    return h.points[np.asarray(nodes)].mean(axis=0)


def _lv_breakthrough(sim):
    """Central left-septal breakthrough (first Durrer LV site) - where the left bundle normally arrives."""
    if getattr(sim, "lv_sites", None):
        return _centroid(sim.h, sim.lv_sites[0][0])
    return _centroid(sim.h, sim.lv_root)


def _rv_breakthrough(sim):
    if getattr(sim, "rv_site", None) is not None:
        return _centroid(sim.h, sim.rv_site[0])
    return _centroid(sim.h, sim.rv_root)


def describe(sim, act, phase: dict | None = None) -> dict | None:
    """Anomaly descriptor for one simulated beat (see the module docstring). `phase` overrides the
    windows computed from the activation (keys p_on, p_end, qrs_on, qrs_end, t_end, in ms)."""
    h, lab, p = sim.h, act.label, act.params
    ph = phase if phase is not None else phases(sim, act)
    d = None
    if lab == "scar":
        r = p.get("radius_m")
        d = dict(kind="sphere", centre_mm=_mm(p["centre_m"]), radius_mm=round(r * 1e3, 1), window="QRS",
                 title="LV scar", pin=f"scar, radius {r * 1e3:.0f} mm",
                 detail="Non-conducting, non-current-generating LV tissue: no activation and no current inside "
                        "the sphere; the wavefront detours around it, so the QRS field loses that region's "
                        "contribution.")
    elif lab == "slow_patch":
        r, f = p["radius_m"], p["cv_factor"]
        d = dict(kind="sphere", centre_mm=_mm(p["centre_m"]), radius_mm=round(r * 1e3, 1), window="P",
                 title="Fibrotic slow-conduction patch", pin=f"slow patch, radius {r * 1e3:.0f} mm",
                 detail=f"Conduction velocity × {f:.2f} inside the sphere: the wavefront crawls through it and "
                        f"the tissue behind it activates late, prolonging and reshaping the P wave.")
    elif lab in ("ectopic", "ectopic_atrial"):
        side = p.get("side") or p.get("focus_side", "")
        d = dict(kind="point", centre_mm=_mm(p["focus_m"]), radius_mm=None, window="P_onset",
                 title=f"Ectopic atrial focus ({side})", pin=f"ectopic focus ({side})",
                 detail="The beat starts here instead of at the sinus node, so the atria activate along another "
                        "route and the P-wave axis and field pattern change.")
    elif lab == "ia_block":
        if h.kind == "atria":
            names = [k for k in h.sites if k.startswith("BB")]
            pts = [_centroid(h, h.sites[k]) for k in names]
        else:
            names = ["BB"]
            pts = [0.5 * (_centroid(h, c["la"]) + _centroid(h, c["ra"])) for c in h.connections if c["name"] == "BB"]
        if not pts:
            return None
        c = np.mean(pts, axis=0)
        d = dict(kind="points" if len(pts) > 1 else "point", centre_mm=_mm(c), radius_mm=None,
                 points_mm=[_mm(x) for x in pts], window="P",
                 title="Interatrial block", pin="Bachmann's bundle (blocked)",
                 detail="Bachmann's bundle no longer conducts: the left atrium is reached late, through the "
                        "fossa ovalis / coronary-sinus connections, so the P wave is long and its second half "
                        "(LA) is delayed.")
    elif lab == "lbbb":
        d = dict(kind="point", centre_mm=_mm(_lv_breakthrough(sim)), radius_mm=None, window="QRS",
                 title="Left bundle branch block", pin="left bundle (blocked): no LV septal breakthrough",
                 detail="The left bundle does not conduct: the LV septal breakthrough marked here is missing, so "
                        "the LV is activated late and slowly, through the septum from the RV (wide QRS).")
    elif lab == "rbbb":
        d = dict(kind="point", centre_mm=_mm(_rv_breakthrough(sim)), radius_mm=None, window="QRS",
                 title="Right bundle branch block", pin="right bundle (blocked): no RV breakthrough",
                 detail="The right bundle does not conduct: the RV breakthrough marked here is missing, so the RV "
                        "free wall is activated late from the LV (wide QRS, late RV forces).")
    elif lab == "av_block":
        av = p.get("av_delay")
        d = dict(kind="point", centre_mm=_mm(_centroid(h, h.sites["AVN"])), radius_mm=None, window="PR",
                 title="1st-degree AV block", pin="AV node (slow conduction)",
                 detail=(f"AV-node delay {av:.0f} ms (normal 50–90 ms): " if av else "") +
                        "the PR interval is long and the QRS arrives late; activation inside atria and ventricles "
                        "is normal.")
    elif lab == "long_qt":
        vent = getattr(sim, "vent", None)
        nodes = np.flatnonzero(vent) if vent is not None else np.arange(h.n_nodes)
        apd = p.get("apd_v")
        d = dict(kind="region", centre_mm=_mm(_centroid(h, nodes)), radius_mm=None, window="T",
                 title="Long QT", pin="ventricular myocardium (late repolarisation)",
                 detail=(f"Ventricular action potentials last {apd:.0f} ms (normal 260–300 ms) everywhere, " if apd
                         else "Ventricular action potentials are prolonged everywhere, ") +
                        "so the T wave comes late; depolarisation (QRS) is normal. There is no single site.")
    if d is None and getattr(h, "group", "healthy") not in ("healthy", None) and h.kind != "atria":
        d = dict(kind="anatomy", centre_mm=None, radius_mm=None, window="QRS",
                 title="Heart-failure anatomy", pin="",
                 detail="Structural disease (heart-failure anatomy): dilated, remodelled chambers rather than a "
                        "single lesion; conduction here is " + ("normal." if lab == "normal" else lab + "."))
    if d is None:
        return None
    d["window_ms"] = [round(x, 1) for x in _window(d["window"], ph)]
    d["window"] = d["window"].replace("P_onset", "P onset")
    d["label"] = lab
    return d
