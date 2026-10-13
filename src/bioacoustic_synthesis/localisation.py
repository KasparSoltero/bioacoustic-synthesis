"""
Geometry of a multi-microphone scene: where a source is, and what each
microphone hears of it.

A source at distance d from a microphone arrives d / c seconds after it was
emitted and with its power reduced by spherical spreading, 20*log10(d / 1 m) dB.
Source level is defined at 1 m, and distances under 1 m are clamped there so a
source on top of a microphone does not get unbounded gain. Delays use the true
distance. Emission time is arbitrary, so delays are relative to the nearest
microphone, the first to hear the event.
"""

import math
import random
from dataclasses import dataclass
from typing import List

import numpy as np

from bioacoustic_synthesis.config import LocalisationConfig

REFERENCE_DISTANCE_M = 1.0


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
