"""12-lead ECG from the simulated current dipoles (same sources as the MCG).

Volume conductor: homogeneous half-space bounded by the chest plane, conductivity SIGMA_TORSO. For a
current dipole p at r' the potential on the insulating boundary is twice the infinite-medium value,
    phi(r) = 2 / (4 pi sigma) * p . (r - r') / |r - r'|^3,
summed over the voxel (or element) dipoles. Electrodes sit on the chest: precordial V1-V6 at their
anatomical positions and the limb electrodes at the Mason-Likar torso positions (infraclavicular RA / LA,
left lower abdomen LL), so every electrode lies on the conductor's boundary. Positions are (left, superior)
in mm relative to the heart (tissue) centroid, for an adult with the heart centroid ~35 mm left of the
midline at the 4th-5th intercostal level; the height comes from the chest surface (skin_fn).

Leads (mV): I = LA - RA, II = LL - RA, III = LL - LA, aVR = RA - (LA + LL)/2, aVL, aVF likewise,
V1..V6 = Vi - WCT with Wilson's central terminal WCT = (RA + LA + LL)/3.

Limitations: no torso shape, lungs or blood (only the half-space), electrode positions are nominal, and
V5 / V6 (axillary) are projected onto the anterior chest. The dipole amplitudes inherit the MCG
calibration (K_CAL, K_VENT), so amplitudes are indicative. See the viewer's Model & methods tab for the
known axis bias of the simplified ventricular conduction system.
"""
from __future__ import annotations

import numpy as np

SIGMA_TORSO = 0.2            # S/m, homogeneous torso
MIDLINE_MM = -35.0           # sternal midline, relative to the heart centroid (x = patient's left)
ELECTRODES_MM = {
    "RA": (MIDLINE_MM - 130.0, 140.0), "LA": (MIDLINE_MM + 130.0, 140.0), "LL": (MIDLINE_MM + 90.0, -220.0),
    "V1": (MIDLINE_MM - 25.0, 20.0), "V2": (MIDLINE_MM + 25.0, 20.0), "V3": (MIDLINE_MM + 60.0, 2.5),
    "V4": (MIDLINE_MM + 95.0, -15.0), "V5": (MIDLINE_MM + 125.0, -15.0), "V6": (MIDLINE_MM + 150.0, -15.0),
}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def electrode_positions(skin_fn):
    """(9, 3) positions in m on the chest surface, in ELECTRODES_MM order, and the names."""
    names = list(ELECTRODES_MM)
    xy = np.array([ELECTRODES_MM[n] for n in names]) * 1e-3
    z = np.asarray(skin_fn(xy[:, 0], xy[:, 1]), float).reshape(-1)
    if z.size == 1:
        z = np.full(len(names), float(z[0]))
    return np.column_stack([xy, z]), names


def potentials(m, centres, pos, sigma=SIGMA_TORSO):
    """Electrode potentials (T, E) in mV from dipoles m (T, V, 3) in A m at centres (V, 3) in m."""
    R = pos[None, :, :] - centres[:, None, :]                              # (V, E, 3)
    G = R / np.linalg.norm(R, axis=2, keepdims=True) ** 3
    return 2.0 / (4 * np.pi * sigma) * np.einsum("tvc,vec->te", m, G) * 1e3


def leads(phi, names):
    """12 standard leads (dict name -> (T,) mV) from electrode potentials (T, E)."""
    e = {n: phi[:, i] for i, n in enumerate(names)}
    ra, la, ll = e["RA"], e["LA"], e["LL"]
    out = {"I": la - ra, "II": ll - ra, "III": ll - la, "aVR": ra - (la + ll) / 2, "aVL": la - (ra + ll) / 2,
           "aVF": ll - (ra + la) / 2}
    wct = (ra + la + ll) / 3
    for v in ("V1", "V2", "V3", "V4", "V5", "V6"):
        out[v] = e[v] - wct
    return out


def ecg12(m, centres, skin_fn, sigma=SIGMA_TORSO):
    """12-lead ECG (dict of (T,) arrays, mV) from voxel or element dipoles m (T, V, 3) in A m."""
    pos, names = electrode_positions(skin_fn)
    return leads(potentials(m, centres, pos, sigma), names)


def frontal_axis_deg(L, t_ms, window):
    """Frontal-plane axis (deg, 0 = leftward, +90 = inferior) of a window from the net areas of I and aVF."""
    s = (t_ms >= window[0]) & (t_ms < window[1])
    return float(np.degrees(np.arctan2(L["aVF"][s].sum(), L["I"][s].sum())))
