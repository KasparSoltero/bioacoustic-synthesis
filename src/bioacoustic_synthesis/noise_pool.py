"""
Backgrounds drawn from a pool of noise clips, optionally composed from several.

Every background file is described by a spectral band-energy profile
(`spectral_profile`: mean and spread of log band energies); clips are compared
by cosine similarity of those profiles.

  * Seed: a uniformly random clip, independent of every previous draw, so each
    clip is the seed equally often.
  * Neighbours (`synthesis.background_mixing.enabled`): clips are added nearest
    first until their combined duration reaches `min_total_s` (or `max_clips`).
    A seed already that long is used alone. Each clip is cropped, or looped with
    equal-power crossfades, to the window length, normalised to unit RMS, and
    the layers are summed with power weights, so the result's spectrum is the
    weighted mean of the clips' spectra: an interpolation between neighbouring
    noises rather than any one recording.
  * Several streams (`localisation`): the first stream's seed is random; every
    further stream's seed is drawn from the `background_spread` clips nearest to
    it, so microphones hear similar, but not identical, background noise.

Weights favour the seed and its closest, longest neighbours:
w_i ∝ min(duration_i, window) · exp((cos_sim_i − 1) / temperature); a clip
longer than the window contributes at most one window's worth, so one long
recording doesn't drown the neighbours it was mixed with.
"""

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from bioacoustic_synthesis.catalog import AudioRecord
from bioacoustic_synthesis.io import load_audio
from bioacoustic_synthesis.waveform import Waveform

CROSSFADE_S = 0.05


@dataclass
class BackgroundBed(AudioRecord):
    """A composed background: `path` is the seed clip, `components` every clip
    mixed in with its power weight (seed first)."""
    components: List[Tuple[AudioRecord, float]] = field(default_factory=list)

    def render(self, sample_rate: int, seconds: float) -> Waveform:
        n = int(seconds * sample_rate)
        bed = torch.zeros(1, n)
        for record, weight in self.components:
            x = Waveform.load(str(record.path), target_sr=sample_rate).tensor[0].numpy()
            layer = loop_to_length(x, n, int(CROSSFADE_S * sample_rate))
            rms = float(np.sqrt(np.mean(layer ** 2)))
            if rms <= 0:
                continue
            bed += math.sqrt(weight) * torch.from_numpy(layer / rms).float().unsqueeze(0)
        return Waveform(bed, sample_rate)


def loop_to_length(x: np.ndarray, n: int, xf: int) -> np.ndarray:
    """`n` samples of `x`: a random crop when it is long enough, else `x`
    repeated with equal-power crossfades at the seams and cropped at a random
    phase, so the seams don't line up across layers."""
    if len(x) >= n:
        start = random.randint(0, len(x) - n)
        return x[start:start + n].copy()
    xf = min(xf, len(x) // 4)
    hop = len(x) - xf
    reps = math.ceil((n + len(x)) / hop) + 1
    out = np.zeros(hop * reps + xf, dtype=np.float32)
    t = np.linspace(0, math.pi / 2, xf, dtype=np.float32) if xf else None
    for r in range(reps):
        seg = x.astype(np.float32, copy=True)
        if xf:
            seg[:xf] *= np.sin(t)
            seg[-xf:] *= np.cos(t)
        out[r * hop:r * hop + len(x)] += seg
    # Skip the first fade-in, then crop at a random phase.
    start = xf + random.randint(0, len(x) - 1)
    return out[start:start + n]


def spectral_profile(path: Path, sample_rate: int, n_bands: int = 32) -> np.ndarray:
    """Clip descriptor: mean and std of log band energies over ~23 ms frames,
    on log-spaced bands."""
    tensor, sr = load_audio(path)
    x = tensor.mean(dim=0).numpy()
    n_fft = 1024
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::n_fft // 2]
    power = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=-1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    edges = np.geomspace(50, min(sr, sample_rate) / 2, n_bands + 1)
    bands = np.stack([power[:, (freqs >= lo) & (freqs < hi)].sum(-1)
                      for lo, hi in zip(edges[:-1], edges[1:])], axis=-1)
    db = 10 * np.log10(bands + 1e-12)
    return np.concatenate([db.mean(0), db.std(0)]).astype(np.float32)


class NoisePool:
    def __init__(self, records: List[AudioRecord], durations: List[float], config):
        self.records = records
        self.durations = np.asarray(durations, dtype=np.float64)
        self.cfg = config.synthesis.background_mixing
        length_s = float(config.synthesis.length_seconds)
        self.length_s = length_s
        self.min_total_s = self.cfg.min_total_s or length_s

        E = np.stack([spectral_profile(r.path, config.synthesis.sample_rate) for r in records])
        self.E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        mode = (f"composing to >= {self.min_total_s:.1f} s from at most {self.cfg.max_clips} clips"
                if self.cfg.enabled else "single clips")
        print(f"   [NoisePool] {len(records)} clips ({self.durations.sum():.1f} s); {mode}")

    def sample(self, n_streams: int = 1, spread: int = 5) -> List[AudioRecord]:
        """One background per stream. The first seed is uniformly random; the
        others are random picks among the `spread` clips nearest to it."""
        n = len(self.records)
        seeds = [random.randrange(n)]
        if n_streams > 1:
            near = [int(j) for j in np.argsort(-(self.E @ self.E[seeds[0]])) if j != seeds[0]][:spread]
            if near:
                seeds += random.sample(near, min(n_streams - 1, len(near)))
            seeds += random.choices(near or seeds, k=n_streams - len(seeds))
        return [self._background(s) for s in seeds]

    def _background(self, seed: int) -> AudioRecord:
        if not self.cfg.enabled:
            return self.records[seed]
        sims = self.E @ self.E[seed]
        chosen, total = [seed], self.durations[seed]
        for j in np.argsort(-sims):
            if total >= self.min_total_s or len(chosen) >= self.cfg.max_clips:
                break
            if j != seed:
                chosen.append(int(j))
                total += self.durations[j]

        w = np.minimum(self.durations[chosen], self.length_s) * np.exp((sims[chosen] - 1.0) / self.cfg.temperature)
        w = w / w.sum()
        comps = [(self.records[j], float(wj)) for j, wj in zip(chosen, w)]
        hps = [r.highpass_hz for r, _ in comps]
        lps = [r.lowpass_hz for r, _ in comps if r.lowpass_hz]
        s = self.records[seed]
        return BackgroundBed(path=s.path, label='background',
                             highpass_hz=max(hps), lowpass_hz=min(lps) if lps else 0,
                             components=comps)
