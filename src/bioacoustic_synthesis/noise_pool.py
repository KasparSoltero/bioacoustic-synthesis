"""
Backgrounds composed from a pool of noise clips of any length.

Field-verified noise rarely comes as clean, window-length recordings: what a
person can vouch for is usually a second or two between calls. With
`synthesis.background_mixing.enabled`, every background file is kept whatever
its length, and each soundscape's background is composed rather than cropped:

1. Every clip is described by a spectral band-energy profile (`spectral_profile`)
   and the pool is split into regions of profile space with k-means.
2. Each soundscape draws its seed clip from the next region in a shuffled
   rotation, so consecutive soundscapes cover different kinds of noise instead
   of re-drawing whatever the pool has most of.
3. Clips nearest the seed are added, closest first, until their combined
   duration reaches `min_total_s` (or `max_clips`). A seed already that long
   is used alone, exactly as a cropped background was before.
4. Each clip is cropped, or looped with equal-power crossfades, to the window
   length, normalised to unit RMS, and the layers are summed with power
   weights. Uncorrelated layers add in power, so the result's spectrum is the
   weighted mean of the clips' spectra: an interpolation between neighbouring
   noises rather than any one recording, with no single short clip's loop
   period dominating.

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


def kmeans(X: np.ndarray, k: int, iters: int = 50, seed: int = 0) -> np.ndarray:
    """Cluster labels for rows of X (k-means++ init, Lloyd iterations)."""
    rng = np.random.default_rng(seed)
    centres = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = np.min([((X - c) ** 2).sum(-1) for c in centres], axis=0)
        if d.sum() <= 0:
            break
        centres.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.stack(centres)
    labels = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        labels = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        new = np.stack([X[labels == j].mean(0) if (labels == j).any() else C[j]
                        for j in range(len(C))])
        if np.allclose(new, C):
            break
        C = new
    return labels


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
        k = self.cfg.n_regions or max(1, round(math.sqrt(len(records))))
        k = min(k, len(records))
        labels = kmeans(self.E, k)
        self.regions = [np.flatnonzero(labels == j) for j in np.unique(labels)]
        self._rotation: List[int] = []
        print(f"   [NoisePool] {len(records)} clips ({self.durations.sum():.1f} s) in "
              f"{len(self.regions)} regions; composing to >= {self.min_total_s:.1f} s "
              f"from at most {self.cfg.max_clips} clips")

    def compose(self) -> BackgroundBed:
        if not self._rotation:
            self._rotation = list(range(len(self.regions)))
            random.shuffle(self._rotation)
        region = self.regions[self._rotation.pop()]
        seed = int(random.choice(list(region)))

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
