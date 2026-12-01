"""
A small synthetic dataset, so the demos run without any recordings: a few
bird-like calls (one folder per call type, as the catalog expects) and some
field-like backgrounds of shaped noise. It is not meant to train on.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

SAMPLE_RATE = 32000
LENGTH_S = 10


def _tone(freq: np.ndarray, harmonics=(1.0, 0.3, 0.1)) -> np.ndarray:
    """A harmonic tone following the instantaneous frequency `freq` (Hz per sample)."""
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    return sum(a * np.sin((k + 1) * phase) for k, a in enumerate(harmonics))


def _env(n: int, attack: float = 0.15) -> np.ndarray:
    """Raised-cosine attack and release over `attack` of the note at each end."""
    a = max(1, int(n * attack))
    e = np.ones(n)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a))
    e[:a], e[-a:] = ramp, ramp[::-1]
    return e


def _notes(notes, gap_s: float) -> np.ndarray:
    gap = np.zeros(int(gap_s * SAMPLE_RATE))
    out = []
    for f0, f1, dur in notes:
        n = int(dur * SAMPLE_RATE)
        out += [_tone(np.linspace(f0, f1, n)) * _env(n), gap]
    return np.concatenate(out[:-1])


def _calls() -> dict:
    t = lambda d: np.arange(int(d * SAMPLE_RATE)) / SAMPLE_RATE
    w = t(1.0)
    warble = t(1.2)
    return {
        'whistle': _tone(3800 - 1200 * w ** 0.7, (1.0, 0.25)) * _env(len(w), 0.1),
        'trill': _notes([(4400, 3900, 0.05)] * 12, 0.03),
        'upsweep': _notes([(1800, 5000, 0.15)] * 4, 0.12),
        'warble': _tone(3000 + 600 * np.sin(2 * np.pi * 9 * warble), (1.0, 0.4, 0.15)) * _env(len(warble), 0.1),
    }


def _background(rng: np.random.Generator, seconds: float) -> np.ndarray:
    """Pink noise with a white floor and slow 'wind' swells, sometimes with an
    insect-like band; every clip covers the full band."""
    n = int(seconds * SAMPLE_RATE)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    tilt = rng.uniform(0.8, 1.2)
    pink = np.fft.irfft(spec / np.maximum(f, 20) ** (tilt / 2), n)
    pink /= pink.std()
    swell = 1 + rng.uniform(0.2, 0.6) * np.sin(2 * np.pi * rng.uniform(0.05, 0.3) * np.arange(n) / SAMPLE_RATE
                                               + rng.uniform(0, 2 * np.pi))
    x = pink * swell + 0.05 * rng.standard_normal(n)
    if rng.random() < 0.5:
        fc = rng.uniform(5500, 8000)
        am = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(15, 40) * np.arange(n) / SAMPLE_RATE)
        x += 0.15 * _tone(np.full(n, fc), (1.0,)) * am
    return 0.03 * x / x.std()


def write_example_dataset(root: Path, n_backgrounds: int = 6, seed: int = 0) -> Path:
    """Writes the dataset and a matching config under `root`; returns the config path."""
    root = Path(root)
    voc, noise = root / 'vocalisations', root / 'backgrounds'
    for name, x in _calls().items():
        (voc / name).mkdir(parents=True, exist_ok=True)
        sf.write(voc / name / f'{name}.wav', 0.5 * x / np.abs(x).max(), SAMPLE_RATE)
    noise.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for k in range(n_backgrounds):
        sf.write(noise / f'background_{k}.wav', _background(rng, LENGTH_S + 2), SAMPLE_RATE)

    config = {
        'paths': {'vocalisations': [str(voc)], 'negative': [], 'noise': [str(noise)],
                  'output': str(root / 'output')},
        'synthesis': {'n_soundscapes': 1, 'length_seconds': LENGTH_S, 'sample_rate': SAMPLE_RATE,
                      'positive_overlay_range': [1, 1], 'negative_overlay_range': [0, 0],
                      'repetitions': [1, 1], 'snr_db_range': [0, 25], 'negative_snr_db_range': [0, 10],
                      'mask_threshold_db': 1, 'minimum_mask_area_px': 200, 'edge_fade_ms': 50,
                      'synthetic_noise': {'probability': 0.0}},
        'spectrogram': {'n_fft': 2048, 'win_length': 2048, 'hop_length': 512},
        'output': {'include_audio': True, 'include_spectrogram': True, 'include_masks': True,
                   'include_boxes': True, 'overwrite': True, 'color_mode': 'L'},
    }
    path = root / 'config.yaml'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path
