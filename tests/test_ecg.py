import numpy as np
import pytest

from cardiomag.physics import ecg


class _Flat:
    z = 0.06

    def __call__(self, x, y):
        return np.full(np.shape(x), self.z)


def test_point_dipole_potential_half_space():
    p = np.array([[[1e-6, 0.0, 0.0]]])                     # 1 uA m along +x at the origin
    pos = np.array([[0.05, 0.0, 0.0], [-0.05, 0.0, 0.0], [0.0, 0.05, 0.0]])
    phi = ecg.potentials(p, np.zeros((1, 3)), pos, sigma=0.2)[0]
    expect = 2 / (4 * np.pi * 0.2) * 1e-6 / 0.05 ** 2 * 1e3     # mV, in front of the dipole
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
    assert pos.shape == (9, 3) and np.allclose(pos[:, 2], 0.06) and names[:3] == ["RA", "LA", "LL"]


def test_frontal_axis():
    t = np.arange(10.0)
    L = {"I": np.ones(10), "aVF": np.ones(10)}
    assert ecg.frontal_axis_deg(L, t, (0, 10)) == pytest.approx(45)
