"""Signal spectra, noise spectra, SNR and averaging time for MCG features.

Reference implementation of what the viewer's "Spectra and SNR" card computes in the browser
(``viz/viewer_template.html``: ``snrBeatSpectrum``, ``snrFeature`` ...). Keep the two in step.

Conventions
-----------
* Field in fT, time in s, frequency in Hz. Noise is given as a **one-sided** amplitude spectral
  density ASD(f) in fT/sqrt(Hz); its PSD is ``S_n = ASD**2`` and white noise of level ``n`` has
  per-sample standard deviation ``n * sqrt(fs / 2)`` (as in the viewer's noise slider).
* A simulated source is one beat ``x[k]``. Its Fourier transform is ``X(f) = dt * sum_k x[k]
  exp(-2 pi i f k dt)``, evaluated on the zero-padded FFT grid (``nfft_for``: next power of two
  >= 4 T, which only interpolates the spectrum). No taper: a beat is a transient that starts and
  ends at baseline; a constant baseline (mean of the first and last 10 ms) is removed first.
* Parseval (one-sided, trapezoid on the FFT grid is exact): ``sum x**2 dt = trapz(2 |X|**2, f)``.
* A continuous recording of identical beats at heart rate HR (bpm) has the average one-sided PSD
  ``S_x(f) = 2 |X(f)|**2 * HR / 60`` (the envelope of its line spectrum at multiples of HR/60).
* Single-beat peak SNR of a feature: peak |x| in the feature window over the noise rms in the
  feature band, ``sigma**2 = int_{f1}^{f2} S_n df``.
* Matched-filter SNR of a feature (the best any linear filter can do on one beat):
  ``d**2 = 4 int_0^{fs/2} |X_w(f)|**2 / S_n(f) df`` with ``X_w`` the transform of the beat
  restricted to the feature window and one-sided ``S_n`` (equivalently ``2 int_0 |X_w|**2 / S_n2``
  with the two-sided ``S_n2 = S_n / 2``). For white noise ``d**2 = 2 E / n**2 = sum x**2 / sigma_s**2``.
* Averaging N aligned, identical beats in stationary noise improves either SNR by sqrt(N):
  ``N = ceil((target / SNR_1)**2)`` beats, i.e. ``N * 60 / HR`` seconds of recording.
"""
from __future__ import annotations

import math
import re

import numpy as np

FEATURE_BANDS = {"P": (0.5, 40.0), "QRS": (1.0, 100.0), "T": (0.5, 20.0), "beat": (0.5, 100.0)}


# ------------------------------------------------------------------------------------ spectra
def _round(v: float) -> int:
    """Round half up, like JavaScript's Math.round (Python's round() rounds half to even)."""
    return math.floor(v + 0.5)


def nfft_for(T: int) -> int:
    return 1 << math.ceil(math.log2(max(2, 4 * T)))


def remove_baseline(x, dt_s: float) -> np.ndarray:
    x = np.asarray(x, float)
    k = max(1, _round(0.010 / dt_s))
    return x - 0.5 * (x[:k].mean() + x[-k:].mean())


def beat_spectrum(x, dt_s: float, nfft: int | None = None):
    """(f, X): one-sided frequency grid and the beat's Fourier transform (units of x times s)."""
    x = np.asarray(x, float)
    n = nfft or nfft_for(x.size)
    X = dt_s * np.fft.rfft(x, n)
    return np.fft.rfftfreq(n, dt_s), X


def energy(f, X) -> float:
    """Beat energy from the one-sided spectrum, equal to sum x**2 dt (Parseval)."""
    return float(np.trapezoid(2 * np.abs(X) ** 2, f))


def signal_asd(X, hr_bpm: float) -> np.ndarray:
    """Equivalent one-sided ASD of a continuous recording of this beat at HR bpm."""
    return np.sqrt(2 * np.abs(X) ** 2 * hr_bpm / 60.0)


# ------------------------------------------------------------------------------------ noise
def white_sigma(n_fT_rtHz: float, dt_s: float) -> float:
    return n_fT_rtHz * math.sqrt(1.0 / (2 * dt_s))


def welch_asd(x, dt_s: float, nperseg: int = 256):
    """One-sided ASD estimate (Hann window, 50 % overlap); recovers the level of white noise."""
    x = np.asarray(x, float)
    w = np.hanning(nperseg)
    step = nperseg // 2
    segs = [x[i:i + nperseg] for i in range(0, x.size - nperseg + 1, step)]
    P = np.mean([np.abs(np.fft.rfft(w * (s - s.mean()))) ** 2 for s in segs], axis=0)
    P *= dt_s / np.sum(w ** 2)
    P[1:-1] *= 2
    return np.fft.rfftfreq(nperseg, dt_s), np.sqrt(P)


def band_sigma(f, asd, f1: float, f2: float) -> float:
    """Noise rms in [f1, f2]: sqrt of the trapezoid of ASD**2 over the grid points inside the band."""
    f = np.asarray(f, float)
    m = (f >= f1) & (f <= f2)
    if m.sum() < 2:
        return float("nan")
    return float(math.sqrt(np.trapezoid(np.asarray(asd, float)[m] ** 2, f[m])))


def shaped_noise(asd, T: int, dt_s: float, rng: np.random.Generator, nfft: int | None = None):
    """Gaussian noise of T samples whose one-sided PSD is asd**2 (asd on the rfft grid of nfft)."""
    n = nfft or nfft_for(T)
    w = rng.standard_normal(n)                      # unit variance: one-sided PSD 2 dt
    Y = np.fft.rfft(w) * np.asarray(asd, float) / math.sqrt(2 * dt_s)
    return np.fft.irfft(Y, n)[:T]


def interp_loglog(f_src, a_src, f_dst):
    """Log-log interpolation of an ASD; flat extrapolation outside [f_src.min, f_src.max].

    Returns (a_dst, extrapolated_below, extrapolated_above)."""
    f_src = np.asarray(f_src, float)
    a_src = np.asarray(a_src, float)
    o = np.argsort(f_src)
    lf, la = np.log(f_src[o]), np.log(a_src[o])
    f_dst = np.asarray(f_dst, float)
    q = np.log(np.clip(f_dst, f_src[o][0], f_src[o][-1]))
    a = np.exp(np.interp(q, lf, la))
    return a, bool((f_dst < f_src.min()).any()), bool((f_dst > f_src.max()).any())


_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def parse_noise_csv(text: str):
    """Parse ``frequency_Hz, asd_fT_per_rtHz[, more ASD columns]``.

    Comma, semicolon, tab or whitespace separated; ``#``, ``%`` and ``//`` comments; optional header;
    with ``;`` or tab separators a decimal comma is accepted. A header mentioning ``pT`` scales the
    ASD columns by 1000. Rows with a non-positive or non-numeric frequency are dropped; non-positive
    ASD values are treated as missing. Returns (f, A (rows x cols, nan = missing), names)."""
    names, rows = None, []
    for raw in text.splitlines():
        line = raw.strip().lstrip("﻿")
        if not line or line[0] in "#%" or line.startswith("//"):
            continue
        if ";" in line or "\t" in line:
            parts = [p.strip().replace(",", ".") for p in re.split(r"[;\t]", line)]
        elif "," in line:
            parts = [p.strip() for p in line.split(",")]
        else:
            parts = line.split()
        parts = [p.strip('"\'') for p in parts]
        if not _NUM.match(parts[0]):
            if names is None and not rows:
                names = parts
            continue
        if float(parts[0]) <= 0:
            continue
        rows.append([float(p) if _NUM.match(p) else math.nan for p in parts])
    if not rows:
        raise ValueError("no numeric rows")
    nc = max(len(r) for r in rows)
    if nc < 2:
        raise ValueError("need a frequency column and at least one ASD column")
    M = np.full((len(rows), nc), math.nan)
    for i, r in enumerate(rows):
        M[i, :len(r)] = r
    M = M[np.argsort(M[:, 0])]
    f, A = M[:, 0], M[:, 1:]
    A[~(A > 0)] = math.nan
    if names is None or len(names) < nc:
        names = ["frequency_Hz"] + [f"asd_{i + 1}" for i in range(nc - 1)]
    if any("pt" in n.lower() for n in names[1:]):
        A = A * 1e3
    return f, A, [n or f"asd_{i}" for i, n in enumerate(names[1:nc], 1)]


def combine_columns(A, mode="median"):
    """Median over the ASD columns (ignoring missing values), or one column by index."""
    A = np.asarray(A, float)
    return np.nanmedian(A, axis=1) if mode == "median" else A[:, int(mode)]


# ------------------------------------------------------------------------------------ features
def feature_windows(env, t_ms, kind: str, p_onset=None, qrs_onset=None):
    """Index windows (i0, i1 inclusive) of the P wave, QRS and T wave from the rms envelope.

    ``kind``: "atria" (P only), "ventricles" (QRS only), "whole" (simulated P-QRS-T) or "meas".
    Heuristics (envelope = rms over sensors, smoothed over 10 ms): QRS around the global maximum,
    extended while the envelope stays above 10 % of it (20-70 ms before, 20-90 ms after); P from
    250 ms before the QRS onset to 10 ms before it (measured: p_onset .. qrs_onset); T from 60 ms to
    450 ms after the QRS end. A feature is kept if its window is >= 40 ms long and its envelope
    reaches 2 % of the maximum. "beat" is always the whole record."""
    t = np.asarray(t_ms, float)
    e = np.asarray(env, float)
    T, dt = t.size, t[1] - t[0]
    k = max(1, _round(10 / dt)) | 1
    es = np.convolve(np.pad(e, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    out = {"beat": (0, T - 1)}
    if kind == "atria":
        out["P"] = (0, T - 1)
        return out
    if kind == "ventricles":
        out["QRS"] = (0, T - 1)
        return out
    ms = lambda v: _round(v / dt)                     # noqa: E731
    clampi = lambda i: int(min(T - 1, max(0, i)))    # noqa: E731
    iR = int(np.argmax(es))
    pk = es[iR]
    a = iR
    while a > 0 and es[a - 1] > 0.1 * pk and iR - a < ms(70):
        a -= 1
    b = iR
    while b < T - 1 and es[b + 1] > 0.1 * pk and b - iR < ms(90):
        b += 1
    a, b = min(a, iR - ms(20)), max(b, iR + ms(20))
    if kind == "meas" and qrs_onset is not None:
        a = int(np.argmin(np.abs(t - qrs_onset)))
    a, b = clampi(a), clampi(b)
    out["QRS"] = (a, b)
    if kind == "meas" and p_onset is not None:
        P = (clampi(int(np.argmin(np.abs(t - p_onset)))), clampi(a - 1))
    else:
        P = (clampi(a - ms(250)), clampi(a - ms(10)))
    Tw = (clampi(b + ms(60)), clampi(b + ms(450)))
    for name, (i0, i1) in (("P", P), ("T", Tw)):
        if (i1 - i0) * dt >= 40 and es[i0:i1 + 1].max() >= 0.02 * pk:
            out[name] = (i0, i1)
    return out


def feature_snr(x_fT, dt_s: float, win, band, asd_fn):
    """Single-beat SNRs of one feature of one sensor.

    x_fT: baseline-corrected beat (fT); win: (i0, i1); band: (f1, f2) Hz, capped at Nyquist;
    asd_fn: callable f -> noise ASD (fT/sqrt(Hz)). Returns dict(peak, sigma, snr_peak, snr_mf)."""
    x = np.asarray(x_fT, float)
    i0, i1 = win
    xw = np.zeros_like(x)
    xw[i0:i1 + 1] = x[i0:i1 + 1]
    f, X = beat_spectrum(xw, dt_s)
    S = np.asarray(asd_fn(f), float) ** 2
    f2 = min(band[1], 0.5 / dt_s)
    sigma = band_sigma(f, np.sqrt(S), band[0], f2)
    peak = float(np.abs(x[i0:i1 + 1]).max())
    mf = math.sqrt(4 * np.trapezoid(np.abs(X) ** 2 / S, f))
    return dict(peak=peak, sigma=sigma, snr_peak=peak / sigma, snr_mf=mf)


def beats_needed(snr1: float, target: float = 5.0) -> float:
    """Beats to average for ``target`` SNR (white-noise sqrt(N) gain, aligned stationary beats)."""
    if not snr1 > 0:
        return math.inf
    return max(1, math.ceil((target / snr1) ** 2))


def averaging_time_s(n_beats: float, hr_bpm: float = 60.0) -> float:
    return n_beats * 60.0 / hr_bpm
