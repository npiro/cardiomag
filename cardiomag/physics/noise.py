"""Sensor noise in physical units, shared by every algorithm that sees sensor data: the ML anomaly
detectors (cardiomag.data), the inverse benchmark (cardiomag.inverse.bench) and, mirrored in JavaScript,
the viewer. Either a manual level or a measured noise spectrum.

    m = NoiseModel.parse(spec)
    n = m.sample((S, T), dt_s, rng)     # pT, Gaussian, one-sided PSD = ASD**2 / beats
    m.sigma(dt_s)                       # per-sample rms (pT) over 0 .. fs/2
    m.asd(f)                            # fT/sqrt(Hz) after averaging

Spec forms (YAML value, CLI string or Python):
    20, "20", "20fT", "20 fT/rtHz"            white noise, 20 fT/sqrt(Hz)
    {fT_rtHz: 20, pink_fraction: 0.3}         white + a 1/f (random-walk) share of the same rms
    "noise.csv", "csv:noise.csv#2"            measured one-sided ASD, file format of physics.snr.parse_noise_csv
    {csv: noise.csv, column: median, scale: 1}  (``frequency_Hz, asd_fT_per_rtHz[, more columns]``; median of
                                              the ASD columns by default, or one column by index)
    any of the above + "@N" / {beats: N}      N aligned beats averaged: ASD / sqrt(N)
The measured spectrum is interpolated log-log and held flat outside its frequency range, as in the viewer.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .snr import combine_columns, interp_loglog, nfft_for, parse_noise_csv, white_sigma

_WHITE = re.compile(r"^([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)\s*(?:fT(?:\s*/\s*\S*)?)?$", re.I)


class NoiseModel:
    def __init__(self, white_fT=0.0, pink_fraction=None, f=None, asd=None, beats=1, name=""):
        self.white = float(white_fT)
        self.pink = pink_fraction                      # None: not set (callers may supply a default)
        self.f = None if f is None else np.asarray(f, float)
        self.a = None if asd is None else np.asarray(asd, float)
        self.beats = max(1, int(beats))
        self.name = name

    # ------------------------------------------------------------------ construction
    @classmethod
    def parse(cls, spec, base_dir=None):
        """NoiseModel or None (no noise) from any spec form (see the module docstring)."""
        if spec is None or spec is False or isinstance(spec, NoiseModel):
            return spec or None
        if isinstance(spec, bool):
            return None
        if isinstance(spec, (int, float)):
            return cls(white_fT=spec) if spec > 0 else None
        if isinstance(spec, dict):
            beats = spec.get("beats", 1)
            if spec.get("csv"):
                return cls.from_csv(spec["csv"], column=spec.get("column", "median"), scale=spec.get("scale", 1.0),
                                    beats=beats, base_dir=base_dir)
            lvl = float(spec.get("fT_rtHz", spec.get("white_fT_rtHz", 0.0)))
            return cls(white_fT=lvl, pink_fraction=spec.get("pink_fraction"), beats=beats) if lvl > 0 else None
        if isinstance(spec, str):
            s, beats = spec.strip(), 1
            m = re.match(r"^(.*?)\s*@\s*(\d+)$", s)
            if m:
                s, beats = m.group(1).strip(), int(m.group(2))
            if not s or s.lower() in ("0", "none", "off", "false"):
                return None
            m = _WHITE.match(s)
            if m:
                lvl = float(m.group(1))
                return cls(white_fT=lvl, beats=beats) if lvl > 0 else None
            if s.lower().startswith("csv:"):
                s = s[4:]
            col = "median"
            if "#" in s:
                s, col = s.rsplit("#", 1)
            return cls.from_csv(s, column=col, beats=beats, base_dir=base_dir)
        raise TypeError(f"noise spec {spec!r}: expected a number, a string or a mapping")

    @classmethod
    def from_csv(cls, path, column="median", scale=1.0, beats=1, base_dir=None):
        p = Path(path)
        if not p.is_absolute() and base_dir is not None and not p.exists():
            p = Path(base_dir) / p
        f, A, names = parse_noise_csv(p.read_text())
        col = "median" if str(column) == "median" else int(column)
        if col != "median" and not 0 <= col < A.shape[1]:
            raise ValueError(f"{p}: no ASD column {col} (it has {A.shape[1]})")
        a = combine_columns(A, col) * float(scale)
        ok = np.isfinite(a) & (a > 0)
        if ok.sum() < 1:
            raise ValueError(f"{p}: no usable ASD values")
        which = (f"median of {A.shape[1]} columns" if A.shape[1] > 1 else names[0]) if str(col) == "median" \
            else names[int(col)]
        return cls(f=f[ok], asd=a[ok], beats=beats, name=f"{p.name} ({which})")

    # ------------------------------------------------------------------ properties
    @property
    def measured(self) -> bool:
        return self.f is not None

    def asd(self, f) -> np.ndarray:
        """One-sided ASD (fT/sqrt(Hz)) at frequencies f, after averaging over `beats`."""
        f = np.asarray(f, float)
        a = interp_loglog(self.f, self.a, f)[0] if self.measured else np.full(f.shape, self.white)
        return a / math.sqrt(self.beats)

    def sigma(self, dt_s: float) -> float:
        """Per-sample rms (pT) at sampling interval dt_s: the noise power over 0 .. fs/2."""
        if not self.measured:
            return white_sigma(self.white, dt_s) * 1e-3 / math.sqrt(self.beats)
        f = np.linspace(0.0, 0.5 / dt_s, 4097)
        return float(math.sqrt(np.trapezoid(self.asd(f) ** 2, f))) * 1e-3

    def describe(self) -> str:
        s = f"measured {self.name}" if self.measured else f"white {self.white:g} fT/√Hz" + (
            f" (+{self.pink:.0%} 1/f)" if self.pink else "")
        return s + (f", {self.beats} beats averaged" if self.beats > 1 else "")

    def label(self) -> str:
        """Short tag for tables and file names."""
        s = ("csv:" + Path(re.sub(r"\s*\(.*\)$", "", self.name)).stem) if self.measured else f"{self.white:g}fT"
        return s + (f"@{self.beats}" if self.beats > 1 else "")

    # ------------------------------------------------------------------ sampling
    def sample(self, shape, dt_s: float, rng: np.random.Generator) -> np.ndarray:
        """Noise realisation (pT), independent along all but the last (time) axis."""
        shape = tuple(shape)
        if not self.measured:
            # same draws, in the same order, as cardiomag.data.dataset always used for white + 1/f noise
            sd = self.sigma(dt_s)
            n = rng.normal(0, sd, shape)
            p = self.pink or 0.0
            if p > 0:
                rw = np.cumsum(rng.normal(0, 1, shape), axis=-1)
                rw -= rw.mean(axis=-1, keepdims=True)
                rw /= rw.std(axis=-1, keepdims=True) + 1e-12
                n = np.sqrt(1 - p) * n + np.sqrt(p) * sd * rw
            return n
        T = shape[-1]
        nfft = nfft_for(T)
        a = self.asd(np.fft.rfftfreq(nfft, dt_s))                     # fT/sqrt(Hz) on the rfft grid
        w = rng.standard_normal(shape[:-1] + (nfft,))                 # unit variance: one-sided PSD 2 dt
        y = np.fft.irfft(np.fft.rfft(w, axis=-1) * (a / math.sqrt(2 * dt_s)), nfft, axis=-1)
        return y[..., :T] * 1e-3
