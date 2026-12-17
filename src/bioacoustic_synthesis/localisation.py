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

Optionally (localisation.source.motion) the source moves in a straight line at
constant velocity. Each microphone's copy is then rendered sample by sample:
for every output sample the emission time is solved from
t = t_e + |r(t_e) - mic| / c, the call is read at t_e by windowed-sinc
interpolation, and spreading uses the distance at t_e. Doppler shift, a delay
that changes during the call and fractional delays all follow from this.
Absorption is applied in short overlapping blocks at each block's distance.

The speed of sound can be derived from the same atmosphere (speed_of_sound,
Cramer 1993): localisation.speed_of_sound: atmosphere.
"""

import math
import random
from dataclasses import dataclass
from typing import List

import numpy as np

import torch

from bioacoustic_synthesis.config import AtmosphereConfig, LocalisationConfig

REFERENCE_DISTANCE_M = 1.0
SINC_HALF_TAPS = 16              # windowed-sinc interpolation: 32 taps
SINC_KAISER_BETA = 8.0
ABSORB_BLOCK_S = 0.02            # time-varying absorption: 20 ms hop, 40 ms Hann blocks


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


def _water_vapour_fraction(temperature_c: float, relative_humidity: float, pressure_kpa: float) -> float:
    """Molar fraction of water vapour (0..1), from the ISO 9613-1 saturation
    pressure (as air_absorption_db_per_m uses)."""
    T = temperature_c + 273.15
    psat_rel = 10.0 ** (-6.8346 * (273.16 / T) ** 1.261 + 4.6151)
    return relative_humidity / 100.0 * psat_rel * 101.325 / pressure_kpa


def speed_of_sound(temperature_c: float = 20.0, relative_humidity: float = 70.0,
                   pressure_kpa: float = 101.325, co2_fraction: float = 0.0004) -> float:
    """Zero-frequency speed of sound in air, m/s: Cramer (1993), J. Acoust.
    Soc. Am. 93(5), 2510-2516, valid 0-30 C, 75-102 kPa, up to 6 % water
    vapour. Dry air at 20 C and 101.325 kPa gives 343.4 m/s; 70 % humidity adds
    about 0.8 m/s, each degree about 0.6 m/s."""
    t = float(temperature_c)
    p = float(pressure_kpa) * 1000.0
    xw = _water_vapour_fraction(temperature_c, relative_humidity, pressure_kpa)
    xc = float(co2_fraction)
    a = (331.5024, 0.603055, -0.000528, 51.471935, 0.1495874, -0.000782, -1.82e-7, 3.73e-8, -2.93e-10,
         -85.20931, -0.228525, 5.91e-5, -2.835149, -2.15e-13, 29.179762, 0.000486)
    return (a[0] + a[1] * t + a[2] * t * t
            + (a[3] + a[4] * t + a[5] * t * t) * xw
            + (a[6] + a[7] * t + a[8] * t * t) * p
            + (a[9] + a[10] * t + a[11] * t * t) * xc
            + a[12] * xw * xw + a[13] * p * p + a[14] * xc * xc + a[15] * xw * p * xc)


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


@dataclass
class Trajectory:
    """Straight-line motion: position(t) = start + velocity * (t - t0), with t
    in seconds on the scene's timeline (t = 0 at the first sample of every
    stream)."""
    start: np.ndarray        # metres
    velocity: np.ndarray     # m/s
    t0: float                # s

    def position(self, t):
        t = np.asarray(t, dtype=np.float64)
        return self.start + np.multiply.outer(t - self.t0, self.velocity)


def emission_times(arrival_s: np.ndarray, traj: Trajectory, mic: np.ndarray, c: float) -> np.ndarray:
    """Emission time of the sound heard at `mic` at each of `arrival_s`:
    solves t = t_e + |r(t_e) - mic| / c by fixed-point iteration, which
    converges by a factor |v| / c per step (< 1e-12 relative after 6)."""
    t = np.asarray(arrival_s, dtype=np.float64)
    te = t - np.linalg.norm(traj.position(t) - mic, axis=-1) / c
    for _ in range(6):
        te = t - np.linalg.norm(traj.position(te) - mic, axis=-1) / c
    return te


_SINC_PHASES = 1024
_sinc_table = None


def _kernel_table() -> np.ndarray:
    """Kaiser-windowed sinc taps for fractional offsets 0, 1/P, ..., 1 (P + 1
    rows of 2 * SINC_HALF_TAPS), built once."""
    global _sinc_table
    if _sinc_table is None:
        h = SINC_HALF_TAPS
        k = np.arange(-h + 1, h + 1)
        u = np.linspace(0.0, 1.0, _SINC_PHASES + 1)[:, None] - k[None, :]
        _sinc_table = (np.sinc(u) * np.i0(SINC_KAISER_BETA * np.sqrt(np.clip(1.0 - (u / h) ** 2, 0.0, 1.0)))
                       / np.i0(SINC_KAISER_BETA))
    return _sinc_table


def sinc_interpolate(x: np.ndarray, pos: np.ndarray, chunk: int = 1 << 16) -> np.ndarray:
    """x read at fractional sample positions `pos` (zero outside x), with a
    Kaiser-windowed sinc of 2 * SINC_HALF_TAPS taps, from a table of 1024
    phases interpolated linearly."""
    h = SINC_HALF_TAPS
    table = _kernel_table()
    xp = np.concatenate([np.zeros(h + 1), np.asarray(x, dtype=np.float64), np.zeros(h + 1)])
    k = np.arange(-h + 1, h + 1)
    out = np.empty(len(pos))
    for a in range(0, len(pos), chunk):
        p = pos[a:a + chunk]
        base = np.floor(p).astype(np.int64)
        ph = (p - base) * _SINC_PHASES
        i0 = np.minimum(ph.astype(np.int64), _SINC_PHASES - 1)
        f = (ph - i0)[:, None]
        w = table[i0] * (1.0 - f) + table[i0 + 1] * f
        idx = np.clip(base[:, None] + k[None, :] + h + 1, 0, len(xp) - 1)
        out[a:a + chunk] = np.einsum('ij,ij->i', xp[idx], w)
    return out


def absorb_varying(y: np.ndarray, sample_rate: int, distance_m: np.ndarray, atm: AtmosphereConfig) -> np.ndarray:
    """Absorption for a path whose length changes: 40 ms Hann blocks at 50 %
    overlap (they sum to one), each filtered at its centre's excess distance
    beyond the reference, then overlap-added."""
    n = len(y)
    hop = max(1, int(ABSORB_BLOCK_S * sample_rate))
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(2 * hop) / (2 * hop))      # periodic Hann
    excess = np.maximum(distance_m, REFERENCE_DISTANCE_M) - REFERENCE_DISTANCE_M
    pad = np.concatenate([np.zeros(hop), y, np.zeros(2 * hop)])
    dpad = np.concatenate([np.full(hop, excess[0]), excess, np.full(2 * hop, excess[-1])])
    out = np.zeros_like(pad)
    for a in range(0, n + hop, hop):
        blk = pad[a:a + 2 * hop] * win
        if not blk.any():
            continue
        d = float(dpad[a + hop])
        out[a:a + 2 * hop] += absorb(torch.from_numpy(blk[None]), sample_rate, d, atm)[0].numpy()
    return out[hop:hop + n]


def render_path(x: np.ndarray, traj: Trajectory, mic: np.ndarray, t_emit: float, sample_rate: int, c: float):
    """What a microphone at `mic` hears of call `x` (one channel at
    `sample_rate`) emitted from `traj` starting at scene time `t_emit`:
    Doppler-shifted, delayed by the changing path, at unit level (no
    spreading). Returns (samples, index of the first one on the scene
    timeline, distance in metres at each sample's emission)."""
    sr = sample_rate
    mic = np.asarray(mic, dtype=np.float64)
    te_last = t_emit + (len(x) - 1) / sr
    arr = [te + float(np.linalg.norm(traj.position(te) - mic)) / c for te in (t_emit, te_last)]
    n0 = int(math.floor(arr[0] * sr)) - SINC_HALF_TAPS
    n1 = int(math.ceil(arr[1] * sr)) + SINC_HALF_TAPS
    t = np.arange(n0, n1 + 1) / sr
    te = emission_times(t, traj, mic, c)
    y = sinc_interpolate(x, (te - t_emit) * sr)
    dist = np.linalg.norm(traj.position(te) - mic, axis=-1)
    return y, n0, dist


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

    @property
    def moving(self) -> bool:
        return self.cfg.source.motion is not None

    def sample_velocity(self) -> np.ndarray:
        """A source velocity from the motion config (only called when moving,
        so still-source scenes draw the same random numbers as before)."""
        m = self.cfg.source.motion
        if m.velocity is not None:
            v = np.asarray(m.velocity, dtype=np.float64)
        else:
            speed = random.uniform(*m.speed_m_s)
            heading = math.radians(m.heading_deg) if m.heading_deg is not None else random.uniform(0.0, 2.0 * math.pi)
            v = np.array([speed * math.cos(heading), speed * math.sin(heading), random.uniform(*m.climb_m_s)])
        if np.linalg.norm(v) >= 0.5 * self.cfg.speed_of_sound:
            raise ValueError(f"source speed {np.linalg.norm(v):.0f} m/s is too close to the speed of sound")
        return v

    def emission_start(self, traj: Trajectory, mic_index: int, arrival_s: float) -> float:
        """When the sound heard at `mic_index` at `arrival_s` left the source."""
        return float(emission_times(np.array([arrival_s]), traj, self.mics[mic_index], self.cfg.speed_of_sound)[0])

    def render_moving(self, x: np.ndarray, traj: Trajectory, mic_index: int, t_emit: float):
        """What `mic_index` hears of call `x` (one channel, at the scene rate)
        emitted from `traj` starting at scene time `t_emit`: Doppler-shifted,
        delayed by the changing path, at unit level (no spreading). Returns
        (samples, index of the first one on the scene timeline, distance in
        metres at each sample's emission)."""
        return render_path(x, traj, self.mics[mic_index], t_emit, self.sample_rate, self.cfg.speed_of_sound)

    def absorb(self, tensor: torch.Tensor, distance_m: float) -> torch.Tensor:
        """Atmospheric absorption over the path beyond the 1 m reference;
        unchanged when no atmosphere is configured."""
        atm = self.cfg.atmosphere
        if atm is None:
            return tensor
        return absorb(tensor, self.sample_rate, max(distance_m, REFERENCE_DISTANCE_M) - REFERENCE_DISTANCE_M, atm)
