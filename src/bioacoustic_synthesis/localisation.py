"""
Geometry of a multi-microphone scene: where a source is, and what each
microphone hears of it.

A source at distance d from a microphone arrives d / c seconds after it was
emitted and with its power reduced by spherical spreading, 20*log10(d / 1 m) dB.
Source level is defined at 1 m, and distances under 1 m are clamped there so a
source on top of a microphone does not get unbounded gain. Delays use the true
distance. Emission time is arbitrary, so delays are relative to the nearest
microphone, the first to hear the event.

Optionally (localisation.atmosphere) the air also absorbs sound, more at high
frequencies, by alpha(f) dB per metre from ISO 9613-1. It applies to the path
beyond the 1 m reference, as a zero-phase filter, so it changes the spectrum and
level of the call but not its arrival time.
"""

import math
import random
from dataclasses import dataclass
from typing import List

import numpy as np

import torch

from bioacoustic_synthesis.config import AtmosphereConfig, LocalisationConfig

REFERENCE_DISTANCE_M = 1.0


def air_absorption_db_per_m(freq_hz, temperature_c: float = 20.0, relative_humidity: float = 70.0,
                            pressure_kpa: float = 101.325) -> np.ndarray:
    """Pure-tone atmospheric absorption coefficient in dB/m, ISO 9613-1:1993
    (equations 1-5 and B.1): classical and rotational absorption plus the
    vibrational relaxation of oxygen and nitrogen. The standard quotes +-10 %
    accuracy from 50 Hz to 10 kHz; above that the same formula is the usual
    model (e.g. for bat echolocation, 20-100 kHz)."""
    f = np.asarray(freq_hz, dtype=np.float64)
    T = temperature_c + 273.15
    T0, T01, pr = 293.15, 273.16, 101.325
    pa = pressure_kpa
    psat_rel = 10.0 ** (-6.8346 * (T01 / T) ** 1.261 + 4.6151)     # saturation pressure / pr
    h = relative_humidity * psat_rel * pr / pa                        # molar concentration of water vapour, %
    fr_o = (pa / pr) * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    fr_n = (pa / pr) * (T / T0) ** -0.5 * (9.0 + 280.0 * h * math.exp(-4.170 * ((T / T0) ** (-1.0 / 3.0) - 1.0)))
    f2 = f * f
    return 8.686 * f2 * (1.84e-11 * (pr / pa) * (T / T0) ** 0.5
                         + (T / T0) ** -2.5 * (0.01275 * math.exp(-2239.1 / T) / (fr_o + f2 / fr_o)
                                               + 0.1068 * math.exp(-3352.0 / T) / (fr_n + f2 / fr_n)))


def absorb(tensor: torch.Tensor, sample_rate: int, distance_m: float, atm: AtmosphereConfig) -> torch.Tensor:
    """`tensor` (channels, samples) after travelling `distance_m` beyond the
    reference distance through `atm`: a zero-phase FFT filter, padded so its
    (short, symmetric) impulse response does not wrap round."""
    if distance_m <= 0.0:
        return tensor
    n = tensor.shape[-1]
    pad = min(n, sample_rate // 50)                     # 20 ms each side
    x = torch.nn.functional.pad(tensor, (pad, pad))
    m = x.shape[-1]
    freqs = np.fft.rfftfreq(m, d=1.0 / sample_rate)
    gain_db = -air_absorption_db_per_m(freqs, atm.temperature_c, atm.relative_humidity, atm.pressure_kpa) * distance_m
    gain = torch.from_numpy(10.0 ** (gain_db / 20.0)).to(dtype=x.dtype, device=x.device)
    y = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * gain, n=m, dim=-1)
    return y[..., pad:pad + n]


@dataclass
class Propagation:
    position: np.ndarray
    distances: np.ndarray    # metres, per microphone
    ref: int                 # nearest microphone
    delays: List[int]        # samples after the nearest microphone's arrival
    loss_db: List[float]     # spherical-spreading loss re 1 m


class Geometry:
    def __init__(self, cfg: LocalisationConfig, sample_rate: int):
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.mics = np.asarray(cfg.mics, dtype=np.float64)
        self.centroid = self.mics.mean(axis=0)

    def sample_source(self) -> np.ndarray:
        """A source position: fixed, or uniform over a disc around the
        microphone centroid with z uniform in the configured range."""
        src = self.cfg.source
        if src.mode == 'fixed':
            return np.asarray(src.position, dtype=np.float64)
        r = src.max_radius_m * math.sqrt(random.random())
        theta = random.uniform(0.0, 2.0 * math.pi)
        return np.array([self.centroid[0] + r * math.cos(theta),
                         self.centroid[1] + r * math.sin(theta),
                         random.uniform(*src.z)])

    def propagate(self, position: np.ndarray) -> Propagation:
        d = np.linalg.norm(self.mics - position, axis=1)
        ref = int(np.argmin(d))
        delays = [int(round((di - d[ref]) / self.cfg.speed_of_sound * self.sample_rate)) for di in d]
        loss = [20.0 * math.log10(max(di, REFERENCE_DISTANCE_M) / REFERENCE_DISTANCE_M) for di in d]
        return Propagation(position, d, ref, delays, loss)

    def absorb(self, tensor: torch.Tensor, distance_m: float) -> torch.Tensor:
        """Atmospheric absorption over the path beyond the 1 m reference;
        unchanged when no atmosphere is configured."""
        atm = self.cfg.atmosphere
        if atm is None:
            return tensor
        return absorb(tensor, self.sample_rate, max(distance_m, REFERENCE_DISTANCE_M) - REFERENCE_DISTANCE_M, atm)
