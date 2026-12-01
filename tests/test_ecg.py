import numpy as np
import pytest

from cardiomag.physics import ecg


class _Flat:
    z = 0.06

    def __call__(self, x, y):
        return np.full(np.shape(x), self.z)


def test_point_dipole_potential():
    p = np.array([[[1e-6, 0.0, 0.0]]])                     # 1 uA m along +x at the origin
    pos = np.array([[0.05, 0.0, 0.0], [-0.05, 0.0, 0.0], [0.0, 0.05, 0.0]])
    phi = ecg.potentials(p, np.zeros((1, 3)), pos, sigma=0.2)[0]
    expect = 1 / (4 * np.pi * 0.2) * 1e-6 / 0.05 ** 2 * 1e3     # mV, in front of the dipole
    assert phi[0] == pytest.approx(expect) and phi[1] == pytest.approx(-expect) and phi[2] == pytest.approx(0)


def test_lead_identities():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(7, 20, 3)) * 1e-6
    c = rng.uniform(-0.04, 0.04, size=(20, 3))
    L = ecg.ecg12(m, c, _Flat())
    assert set(L) == set(ecg.LEADS)
    assert np.allclose(L["I"] + L["III"], L["II"])                       # Einthoven
    assert np.allclose(L["aVR"] + L["aVL"] + L["aVF"], 0, atol=1e-12)    # Goldberger
    pos, names = ecg.electrode_positions(_Flat())
    assert pos.shape == (9, 3) and names[:3] == ["RA", "LA", "LL"]
    assert np.isclose(pos[names.index("V1"), 2], 0.06) and pos[names.index("V6"), 2] < 0.0


def test_frontal_axis():
    t = np.arange(10.0)
    L = {"I": np.ones(10), "aVF": np.ones(10)}
    assert ecg.frontal_axis_deg(L, t, (0, 10)) == pytest.approx(45)


@pytest.mark.parametrize("ang", [-60, -30, 0, 30, 60, 90, 120])
def test_frontal_axis_of_a_dipole_is_recovered(ang):
    a = np.radians(ang)
    got = []
    for post in (0.0, -1.0, 1.0):                           # anterior-posterior components must not leak
        p = np.array([[[np.cos(a), -np.sin(a), post]]]) * 1e-5
        L = ecg.ecg12(p, np.zeros((1, 3)), _Flat())
        got.append(np.degrees(np.arctan2(L["aVF"][0], L["I"][0])))
    err = [abs((g - ang + 180) % 360 - 180) for g in got]
    assert max(err) < 22, (ang, got)                       # Burger-triangle distortion of real limb leads
    assert max(got) - min(got) < 18, (ang, got)              # AP component as large as the frontal one
