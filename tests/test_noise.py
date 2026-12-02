"""Sensor noise in physical units (cardiomag.physics.noise) and its use by the detectors and the inverse bench."""
import json
import math

import numpy as np
import pytest

from cardiomag.data.acquisition import Acquisition
from cardiomag.data.dataset import MCGDataset
from cardiomag.physics import snr
from cardiomag.physics.noise import NoiseModel
from tests.test_ml import _fake_dataset

DT = 0.002


def _csv(path, f, *cols, header="frequency_Hz,asd_fT_per_rtHz"):
    lines = [header] + [",".join(f"{v:g}" for v in (fi,) + tuple(c[i] for c in cols)) for i, fi in enumerate(f)]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_parse_forms(tmp_path):
    p = _csv(tmp_path / "n.csv", [1, 10, 100], [30, 20, 20], [60, 40, 40], header="f,a,b")
    assert NoiseModel.parse(None) is None and NoiseModel.parse(0) is None and NoiseModel.parse("off") is None
    assert NoiseModel.parse(20).white == 20 and NoiseModel.parse("20fT").white == 20
    assert NoiseModel.parse("12.5 fT/rtHz@4").beats == 4
    m = NoiseModel.parse(f"{p}@16")
    assert m.measured and m.beats == 16 and np.allclose(m.a, [45, 30, 30])      # median of the two columns
    assert np.allclose(NoiseModel.parse(f"csv:{p}#1").a, [60, 40, 40])
    d = NoiseModel.parse({"csv": str(p), "column": 0, "scale": 2, "beats": 4})
    assert np.allclose(d.a, [60, 40, 40]) and d.beats == 4
    assert NoiseModel.parse({"fT_rtHz": 10, "pink_fraction": 0.2}).pink == 0.2
    assert NoiseModel.parse("n.csv", base_dir=tmp_path).measured                 # relative to a config folder


def test_white_level_and_averaging():
    rng = np.random.default_rng(0)
    m = NoiseModel(white_fT=20)
    sd = m.sigma(DT)
    assert sd == pytest.approx(20e-3 * math.sqrt(0.5 / DT))                       # pT, as the viewer's slider
    assert m.sample((64, 4000), DT, rng).std() == pytest.approx(sd, rel=0.02)
    assert NoiseModel(white_fT=20, beats=16).sigma(DT) == pytest.approx(sd / 4)


def test_white_draws_unchanged_for_the_datasets():
    """The detectors' white + 1/f noise must keep its old random draws (trained runs stay reproducible)."""
    x = np.zeros((5, 50))
    sd = 7 * 1e-3 * np.sqrt((1000.0 / 2.0) / 2.0)
    r = np.random.default_rng(3)
    old = r.normal(0, sd, x.shape)
    rw = np.cumsum(r.normal(0, 1, x.shape), axis=-1)
    rw -= rw.mean(axis=-1, keepdims=True)
    rw /= rw.std(axis=-1, keepdims=True) + 1e-12
    old = np.sqrt(0.7) * old + np.sqrt(0.3) * sd * rw
    new = NoiseModel(white_fT=7, pink_fraction=0.3).sample(x.shape, DT, np.random.default_rng(3))
    assert np.allclose(old, new)


def test_measured_spectrum_is_reproduced(tmp_path):
    f = np.geomspace(0.5, 300, 40)
    asd = 15 * np.sqrt(1 + 10 / f)                                                 # white floor + 1/f corner at 10 Hz
    m = NoiseModel.parse(str(_csv(tmp_path / "opm.csv", f, asd)))
    n = m.sample((40, 4096), DT, np.random.default_rng(1)) * 1e3                   # fT
    ff, a = snr.welch_asd(n[0], DT, nperseg=512)
    est = np.sqrt(np.mean([snr.welch_asd(row, DT, nperseg=512)[1] ** 2 for row in n], axis=0))
    band = (ff > 2) & (ff < 200)
    assert np.allclose(est[band], m.asd(ff[band]), rtol=0.15)
    assert n.std() * 1e-3 == pytest.approx(m.sigma(DT), rel=0.05)
    flat = NoiseModel.parse(str(_csv(tmp_path / "flat.csv", [1, 1000], [20, 20])))
    assert flat.sigma(DT) == pytest.approx(NoiseModel(white_fT=20).sigma(DT), rel=1e-6)


def test_dataset_and_acquisition_use_it(tmp_path):
    root = _fake_dataset(tmp_path / "ds")
    p = _csv(tmp_path / "flat.csv", [1, 1000], [20, 20])
    ds = MCGDataset(root, "train", noise=str(p), normalize=None)
    x, _ = ds[0]
    clean = ds.X[0]
    assert ds.noise.measured and (x.numpy() - clean).std() == pytest.approx(ds.noise.sigma(0.002), rel=0.3)
    assert MCGDataset(root, "train", noise_fT_rtHz=5).noise.pink == 0.3            # old setting, old meaning
    # explicit noise replaces the acquisition model's SNR-matched noise
    ds2 = MCGDataset(root, "train", noise=1e6, acquisition=dict(lowpass_hz=None, snr=[1e9, 1e9], len_ms=60,
                                                                onset_frac=0.1, pre_ms=0))
    assert ds2.acq.noise is ds2.noise and float(ds2[0][0].abs().mean()) > 0
    acq = Acquisition(np.arange(0, 80, 2.0), dict(lowpass_hz=None, len_ms=80, noise="5fT"))
    assert acq.noise.white == 5 and acq.snr is None


def test_bench_noise_entries():
    from cardiomag.inverse import bench
    rng = np.random.default_rng(0)
    B = np.zeros((300, 16)); B[100, 3] = 10.0
    t = np.arange(300) * 4.0
    rel = bench._noise_entry("0.01")
    Bn, s = bench._add_noise(rel, B, t, rng)
    assert rel == 0.01 and s == pytest.approx(0.1) and bench._noise_key(rel) == 0.01
    phys = bench._noise_entry("15fT@4")
    Bn, s = bench._add_noise(phys, B, t, rng)
    assert s == pytest.approx(15e-3 * math.sqrt(0.5 / 0.004) / 2) and (Bn - B).std() == pytest.approx(s, rel=0.05)
    assert bench._noise_key(phys) == "15fT@4"
