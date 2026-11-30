import math

import numpy as np
import pytest

from cardiomag.physics import snr


def _beat(dt=0.002, T=300):
    t = np.arange(T) * dt
    return (2000 * np.exp(-((t - 0.25) / 0.012) ** 2)          # QRS-like spike, fT
            - 300 * np.exp(-((t - 0.1) / 0.03) ** 2)            # P-like
            + 500 * np.exp(-((t - 0.45) / 0.06) ** 2))          # T-like


def test_parseval_one_sided():
    dt = 0.002
    x = _beat(dt)
    f, X = snr.beat_spectrum(x, dt)
    assert f[1] - f[0] == pytest.approx(1 / (snr.nfft_for(x.size) * dt))
    assert snr.energy(f, X) == pytest.approx(np.sum(x ** 2) * dt, rel=1e-10)


def test_signal_asd_matches_periodic_recording():
    # mean power of a periodic train of beats = beat energy * HR/60 = integral of the one-sided PSD
    dt, hr = 0.002, 75.0
    x = _beat(dt)
    f, X = snr.beat_spectrum(x, dt)
    a = snr.signal_asd(X, hr)
    assert np.trapezoid(a ** 2, f) == pytest.approx(np.sum(x ** 2) * dt * hr / 60, rel=1e-10)


def test_white_noise_psd_estimate_recovers_level():
    dt, n = 0.002, 25.0
    rng = np.random.default_rng(0)
    w = rng.standard_normal(200_000) * snr.white_sigma(n, dt)
    f, a = snr.welch_asd(w, dt, 512)
    assert np.median(a[1:-1]) == pytest.approx(n, rel=0.03)
    # band rms of a flat ASD
    assert snr.band_sigma(f, np.full_like(f, n), 1, 101) == pytest.approx(n * 10, rel=0.02)


def test_shaped_noise_follows_target_asd():
    dt, T = 0.002, 1 << 16
    rng = np.random.default_rng(1)
    n = snr.nfft_for(T)
    f = np.fft.rfftfreq(n, dt)
    target = 10 * np.sqrt(1 + (5 / np.maximum(f, 0.1)))       # 1/f corner at 5 Hz, white 10 fT/rtHz
    y = snr.shaped_noise(target, T, dt, rng, n)
    fw, aw = snr.welch_asd(y, dt, 512)
    tw = 10 * np.sqrt(1 + 5 / fw[4:-1])
    assert np.median(aw[4:-1] / tw) == pytest.approx(1, rel=0.05)


def test_white_matched_filter_equals_sum_x2_over_sample_variance():
    dt, n = 0.002, 30.0
    x = snr.remove_baseline(_beat(dt), dt)
    r = snr.feature_snr(x, dt, (0, x.size - 1), (0.5, 100), lambda f: np.full_like(f, n))
    expect = math.sqrt(np.sum(x ** 2) / snr.white_sigma(n, dt) ** 2)
    assert r["snr_mf"] == pytest.approx(expect, rel=1e-9)
    assert r["sigma"] == pytest.approx(n * math.sqrt(99.5), rel=0.01)


def test_matched_filter_monte_carlo():
    # empirical SNR of the correlator x.y over noise-only trials equals the analytic value
    dt, n, T = 0.002, 400.0, 300
    x = snr.remove_baseline(_beat(dt, T), dt)
    d = snr.feature_snr(x, dt, (0, T - 1), (0.5, 100), lambda f: np.full_like(f, n))["snr_mf"]
    rng = np.random.default_rng(2)
    s = snr.white_sigma(n, dt)
    noise = rng.standard_normal((4000, T)) * s
    stat = noise @ x
    assert (x @ x) / stat.std() == pytest.approx(d, rel=0.05)


def test_beats_and_time():
    assert snr.beats_needed(5.0, 5.0) == 1
    assert snr.beats_needed(10.0, 5.0) == 1
    assert snr.beats_needed(1.0, 5.0) == 25
    assert snr.beats_needed(0.7, 5.0) == math.ceil((5 / 0.7) ** 2) == 52
    assert snr.beats_needed(0.0) == math.inf
    assert snr.averaging_time_s(25, 60) == 25.0
    assert snr.averaging_time_s(100, 75) == 80.0
    # averaging N beats of noise really gives sqrt(N)
    rng = np.random.default_rng(3)
    N = snr.beats_needed(0.5, 5.0)
    avg = rng.standard_normal((N, 20000)).mean(0)
    assert 1 / avg.std() == pytest.approx(math.sqrt(N), rel=0.03)


def test_parse_csv_variants_and_interp():
    text = "# my sensor\nfrequency_Hz;ch1 (fT/rtHz);ch2\n1;100;300\n10;10,0;30\n100;10;\n"
    f, A, names = snr.parse_noise_csv(text)
    assert list(f) == [1, 10, 100] and names == ["ch1 (fT/rtHz)", "ch2"]
    assert np.isnan(A[2, 1])
    med = snr.combine_columns(A)
    assert list(med) == [200, 20, 10]
    a, lo, hi = snr.interp_loglog(f, A[:, 0], [0.5, 1, np.sqrt(10), 10, 1000])
    assert np.allclose(a, [100, 100, np.sqrt(1000), 10, 10]) and lo and hi
    f2, A2, _ = snr.parse_noise_csv("0.5\t2e1\n5 \t 4\n")          # no header, tab
    assert list(f2) == [0.5, 5] and A2[:, 0].tolist() == [20, 4]
    f3, A3, _ = snr.parse_noise_csv("f,asd_pT\n1,0.01\n2,0.02\n")   # pT header -> fT
    assert A3[:, 0].tolist() == [10, 20]
    with pytest.raises(ValueError):
        snr.parse_noise_csv("# nothing\n")


def test_feature_windows_whole_beat():
    dt = 4.0
    t = np.arange(-50, 650, dt)
    env = (0.15 * np.exp(-((t - 50) / 30) ** 2) + np.exp(-((t - 200) / 12) ** 2)
           + 0.3 * np.exp(-((t - 450) / 50) ** 2))
    w = snr.feature_windows(env, t, "whole")
    assert set(w) == {"beat", "P", "QRS", "T"}
    assert t[w["QRS"][0]] < 200 < t[w["QRS"][1]]
    assert t[w["P"][0]] <= 50 <= t[w["P"][1]] < t[w["QRS"][0]]
    assert t[w["T"][0]] < 450 < t[w["T"][1]]
    assert set(snr.feature_windows(env, t, "atria")) == {"beat", "P"}
