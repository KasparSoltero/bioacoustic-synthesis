"""
Simple test signals, generated at any sample rate, for scenes that need a
known sound rather than a recorded call (render_scene in scene.py).

Every generator returns a float64 mono array with peak amplitude 1, with short
raised-cosine fades so it starts and ends at zero. A signal is described by a
dict, so it can come from YAML or JSON:

    {type: sweep, f0_hz: 6000, f1_hz: 1500, duration_s: 2.0, shape: linear|log}
    {type: tone, freq_hz: 4000, duration_s: 0.5}
    {type: click, duration_ms: 1.0}                   # Gaussian-windowed impulse
    {type: noise, duration_s: 0.5, low_hz: 1000, high_hz: 4000}   # band optional
    {type: file, path: calls/kiwi/k1.wav, normalise: true}

Common keys: fade_ms (edge fades, default 5 ms; click ignores it). A file is
mixed to mono and resampled to the requested rate; normalise (default true)
scales it to peak 1.
"""

import math
from typing import Any, Dict

import numpy as np

SIGNAL_TYPES = ('sweep', 'tone', 'click', 'noise', 'file')


def _fade(x: np.ndarray, sample_rate: int, fade_ms: float) -> np.ndarray:
    n = min(len(x) // 2, int(round(fade_ms / 1000.0 * sample_rate)))
    if n > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def _peak1(x: np.ndarray) -> np.ndarray:
    p = float(np.max(np.abs(x))) if len(x) else 0.0
    return x / p if p > 0 else x


def _samples(duration_s: float, sample_rate: int) -> int:
    n = int(round(float(duration_s) * sample_rate))
    if n < 1:
        raise ValueError(f"signal duration {duration_s} s is shorter than one sample")
    return n


def sweep(sample_rate: int, f0_hz: float, f1_hz: float, duration_s: float, shape: str = 'linear',
          fade_ms: float = 5.0) -> np.ndarray:
    """Frequency sweep from f0 to f1 (either direction), linear or logarithmic in frequency."""
    n = _samples(duration_s, sample_rate)
    t = np.arange(n) / sample_rate
    T = float(duration_s)
    f0, f1 = float(f0_hz), float(f1_hz)
    if shape == 'linear':
        phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / T * t * t)
    elif shape == 'log':
        if f0 <= 0 or f1 <= 0:
            raise ValueError("a log sweep needs positive frequencies")
        if f0 == f1:
            phase = 2 * np.pi * f0 * t
        else:
            k = math.log(f1 / f0) / T
            phase = 2 * np.pi * f0 * (np.exp(k * t) - 1.0) / k
    else:
        raise ValueError(f"sweep shape must be 'linear' or 'log', got {shape!r}")
    return _fade(np.sin(phase), sample_rate, fade_ms)


def tone(sample_rate: int, freq_hz: float, duration_s: float, fade_ms: float = 5.0) -> np.ndarray:
    n = _samples(duration_s, sample_rate)
    return _fade(np.sin(2 * np.pi * float(freq_hz) * np.arange(n) / sample_rate), sample_rate, fade_ms)


def click(sample_rate: int, duration_ms: float = 1.0) -> np.ndarray:
    """A short broadband click: an impulse shaped by a Gaussian window whose
    width (+-3 sigma) is duration_ms, differentiated so it has no DC."""
    n = max(3, int(round(float(duration_ms) / 1000.0 * sample_rate)) | 1)
    k = np.arange(n) - n // 2
    g = np.exp(-0.5 * (k / max(n / 6.0, 0.5)) ** 2)
    x = np.diff(np.concatenate([[0.0], g]))
    return _peak1(x - x.mean())


def noise(sample_rate: int, duration_s: float, low_hz: float = None, high_hz: float = None,
          seed: int = 0, fade_ms: float = 5.0) -> np.ndarray:
    """White noise, optionally band-limited to [low_hz, high_hz] (FFT mask)."""
    n = _samples(duration_s, sample_rate)
    x = np.random.default_rng(seed).standard_normal(n)
    if low_hz is not None or high_hz is not None:
        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, 1.0 / sample_rate)
        keep = np.ones_like(f, dtype=bool)
        if low_hz is not None:
            keep &= f >= float(low_hz)
        if high_hz is not None:
            keep &= f <= float(high_hz)
        x = np.fft.irfft(X * keep, n=n)
    return _peak1(_fade(x, sample_rate, fade_ms))


def from_file(sample_rate: int, path: str, normalise: bool = True, fade_ms: float = 5.0) -> np.ndarray:
    """An audio file as mono at `sample_rate` (polyphase resampling)."""
    from fractions import Fraction
    from scipy.signal import resample_poly
    from bioacoustic_synthesis.io import load_audio
    t, sr = load_audio(path)
    x = t.double().numpy().mean(axis=0)
    if sr != sample_rate:
        r = Fraction(int(sample_rate), int(sr)).limit_denominator(1000)
        x = resample_poly(x, r.numerator, r.denominator)
    x = _fade(x, sample_rate, fade_ms)
    return _peak1(x) if normalise else x


def generate(spec: Dict[str, Any], sample_rate: int) -> np.ndarray:
    """The signal a spec dict describes, at `sample_rate` (see module docstring)."""
    spec = dict(spec)
    kind = spec.pop('type', None)
    if kind == 'sweep':
        return sweep(sample_rate, **spec)
    if kind == 'tone':
        return tone(sample_rate, **spec)
    if kind == 'click':
        spec.pop('fade_ms', None)
        return click(sample_rate, **spec)
    if kind == 'noise':
        return noise(sample_rate, **spec)
    if kind == 'file':
        return from_file(sample_rate, **spec)
    raise ValueError(f"signal type must be one of {', '.join(SIGNAL_TYPES)}, got {kind!r}")
