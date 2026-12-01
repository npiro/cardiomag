"""12-lead ECG from the simulated current dipoles (same sources as the MCG).

Volume conductor: homogeneous infinite medium, conductivity SIGMA_TORSO (a "pseudo-ECG"). For a current
dipole p at r' the potential is
    phi(r) = 1 / (4 pi sigma) * p . (r - r') / |r - r'|^3,
summed over the voxel (or element) dipoles. Electrodes are at 3D torso positions for an adult with the
heart centroid ~35 mm left of the midline at the 4th-5th intercostal level: V1-V4 on the anterior chest,
V5 on the anterior axillary line, V6 on the mid-axillary line, and the limb electrodes where the limbs join
the torso (right / left shoulder, left hip) in the mid-coronal plane, so the limb leads see the heart from
far away as in the Einthoven triangle. Positions: (left, superior) in mm relative to the heart centroid and
depth in mm below the chest surface (skin_fn). A single dipole's frontal axis is recovered within ~17 deg
(the off-centre heart stretches the limb-lead triangle, as Burger's triangle does in real ECGs), and its
anterior-posterior component (as large as the frontal one) shifts it by < 8 deg.

An earlier version put every electrode on the anterior chest of a half-space (Mason-Likar positions); the
nearby anterior sources (mostly the RV) then dominated the limb leads and rotated the frontal axis by up to
~100 deg, so it was replaced.

Leads (mV): I = LA - RA, II = LL - RA, III = LL - LA, aVR = RA - (LA + LL)/2, aVL, aVF likewise,
V1..V6 = Vi - WCT with Wilson's central terminal WCT = (RA + LA + LL)/3.

Limitations: no torso shape, lungs or blood, electrode positions are nominal, and
the torso boundary is ignored (no factor for the insulating surface). The dipole amplitudes inherit the MCG
calibration (K_CAL, K_VENT), so amplitudes are indicative. See the viewer's Model & methods tab for the
known axis bias of the simplified ventricular conduction system.
"""
from __future__ import annotations

import numpy as np

SIGMA_TORSO = 0.2            # S/m, homogeneous torso
MIDLINE_MM = -35.0           # sternal midline, relative to the heart centroid (x = patient's left)
TORSO_HALF_DEPTH_MM = 110.0  # chest surface to the mid-coronal plane
ELECTRODES_MM = {            # (left, superior, depth below the chest surface)
    "RA": (MIDLINE_MM - 170.0, 170.0, TORSO_HALF_DEPTH_MM), "LA": (MIDLINE_MM + 170.0, 170.0, TORSO_HALF_DEPTH_MM),
    "LL": (MIDLINE_MM + 100.0, -300.0, TORSO_HALF_DEPTH_MM),
    "V1": (MIDLINE_MM - 25.0, 20.0, 0.0), "V2": (MIDLINE_MM + 25.0, 20.0, 0.0), "V3": (MIDLINE_MM + 57.5, 2.5, 5.0),
    "V4": (MIDLINE_MM + 90.0, -15.0, 10.0), "V5": (MIDLINE_MM + 130.0, -15.0, 50.0),
    "V6": (MIDLINE_MM + 160.0, -15.0, TORSO_HALF_DEPTH_MM),
}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def electrode_positions(skin_fn):
    """(9, 3) positions in m on the chest surface, in ELECTRODES_MM order, and the names."""
    names = list(ELECTRODES_MM)
    e = np.array([ELECTRODES_MM[n] for n in names]) * 1e-3
    z = np.asarray(skin_fn(e[:, 0], e[:, 1]), float).reshape(-1)
    if z.size == 1:
        z = np.full(len(names), float(z[0]))
    return np.column_stack([e[:, :2], z - e[:, 2]]), names


def potentials(m, centres, pos, sigma=SIGMA_TORSO):
    """Electrode potentials (T, E) in mV from dipoles m (T, V, 3) in A m at centres (V, 3) in m."""
    R = pos[None, :, :] - centres[:, None, :]                              # (V, E, 3)
    G = R / np.linalg.norm(R, axis=2, keepdims=True) ** 3
    return 1.0 / (4 * np.pi * sigma) * np.einsum("tvc,vec->te", m, G) * 1e3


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
