"""
Direct rendering of one fully specified scene: what each microphone hears of
known sources, with no catalog, backgrounds or SNR placement. For interactive
tools and tests where every input is chosen by hand (generate_dataset is for
drawing many random scenes).

A scene is microphones and sources in one frame (metres, seconds, t = 0 at
the first sample of every stream):

* a source moves in a straight line, `position` at t = 0 plus `velocity`
  (default still), and emits `signal` (a signals.py spec) at `start_s`, then
  every `repeat_s` seconds (`count` times, or until the scene ends);
* `level_db` is the signal's peak level 1 m from the source, in dB re full
  scale (signals have peak 1); spherical spreading then scales it by
  1 / distance (distances under 1 m count as 1 m);
* a microphone has its own `sample_rate` (default the scene's), `gain_db`,
  and optional white self-noise at `noise_db` (RMS, dB re full scale);
* `atmosphere` (temperature, humidity, pressure) adds ISO 9613-1 air
  absorption and sets the speed of sound (Cramer 1993) unless `speed_of_sound`
  is given; with neither, c = 343 m/s and no absorption.

Each copy is rendered sample by sample as for moving sources in
generate_dataset (localisation.render_path): exact fractional delays,
Doppler shift, and spreading and absorption at the distance at emission.

    from bioacoustic_synthesis.scene import Scene, render_scene
    result = render_scene(Scene.from_dict(yaml.safe_load(open('scene.yaml'))))
    result.write('out/')      # mic_<i>.wav (float32) + truth.json

From the command line: bioacoustic-synthesis render-scene scene.yaml -o out/
"""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from bioacoustic_synthesis.config import AtmosphereConfig
from bioacoustic_synthesis.localisation import (REFERENCE_DISTANCE_M, Trajectory, absorb_varying,
                                                render_path, speed_of_sound)
from bioacoustic_synthesis.signals import generate

Vec3 = Tuple[float, float, float]
DEFAULT_SPEED_OF_SOUND = 343.0


def _vec3(v, what: str) -> Vec3:
    if v is None or len(v) not in (2, 3):
        raise ValueError(f"{what} must be [x, y] or [x, y, z], got {v!r}")
    v = [float(a) for a in v]
    return (v[0], v[1], v[2] if len(v) == 3 else 0.0)


@dataclass
class SceneMic:
    name: str
    position: Vec3
    sample_rate: Optional[int] = None       # None = the scene's
    gain_db: float = 0.0
    noise_db: Optional[float] = None        # white self-noise, RMS dB re full scale


@dataclass
class SceneSource:
    name: str
    position: Vec3                          # at t = 0
    signal: Dict[str, Any]
    velocity: Vec3 = (0.0, 0.0, 0.0)
    level_db: float = 0.0                   # peak at 1 m, dB re full scale
    start_s: float = 0.0
    repeat_s: Optional[float] = None
    count: Optional[int] = None

    @property
    def trajectory(self) -> Trajectory:
        return Trajectory(np.asarray(self.position, dtype=np.float64),
                          np.asarray(self.velocity, dtype=np.float64), 0.0)

    def emission_starts(self, duration_s: float) -> List[float]:
        if not self.repeat_s:
            return [self.start_s] if self.start_s < duration_s else []
        out, t = [], self.start_s
        while t < duration_s and (self.count is None or len(out) < self.count):
            out.append(t)
            t += self.repeat_s
        return out


@dataclass
class Scene:
    mics: List[SceneMic]
    sources: List[SceneSource]
    duration_s: float
    sample_rate: int = 48000
    atmosphere: Optional[AtmosphereConfig] = None
    speed_of_sound: Optional[float] = None  # None = from the atmosphere, else 343 m/s
    seed: int = 0

    @property
    def c(self) -> float:
        if self.speed_of_sound is not None:
            return float(self.speed_of_sound)
        if self.atmosphere is not None:
            a = self.atmosphere
            return speed_of_sound(a.temperature_c, a.relative_humidity, a.pressure_kpa)
        return DEFAULT_SPEED_OF_SOUND

    def mic_rate(self, mic: SceneMic) -> int:
        return int(mic.sample_rate or self.sample_rate)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], base_dir: Optional[Path] = None) -> 'Scene':
        """From a YAML/JSON-style dict. Relative signal file paths are taken
        from `base_dir` when given."""
        if not raw.get('mics'):
            raise ValueError("scene.mics: at least one microphone is required")
        mics = []
        for i, m in enumerate(raw['mics']):
            if not isinstance(m, dict):
                m = {'position': m}
            mics.append(SceneMic(name=str(m.get('name', f'mic_{i}')),
                                 position=_vec3(m.get('position'), f"mics[{i}].position"),
                                 sample_rate=int(m['sample_rate']) if m.get('sample_rate') else None,
                                 gain_db=float(m.get('gain_db', 0.0)),
                                 noise_db=float(m['noise_db']) if m.get('noise_db') is not None else None))
        sources = []
        for i, s in enumerate(raw.get('sources') or []):
            sig = dict(s.get('signal') or {})
            if not sig.get('type'):
                raise ValueError(f"sources[{i}].signal.type is required")
            if sig['type'] == 'file' and base_dir is not None and not Path(sig['path']).is_absolute():
                sig['path'] = str(Path(base_dir) / sig['path'])
            sources.append(SceneSource(name=str(s.get('name', f'source_{i}')),
                                       position=_vec3(s.get('position'), f"sources[{i}].position"),
                                       signal=sig,
                                       velocity=_vec3(s.get('velocity', (0, 0, 0)), f"sources[{i}].velocity"),
                                       level_db=float(s.get('level_db', 0.0)),
                                       start_s=float(s.get('start_s', 0.0)),
                                       repeat_s=float(s['repeat_s']) if s.get('repeat_s') else None,
                                       count=int(s['count']) if s.get('count') is not None else None))
        atm = raw.get('atmosphere')
        if atm is True:
            atm = AtmosphereConfig()
        elif isinstance(atm, dict):
            atm = AtmosphereConfig(**{k: float(v) for k, v in atm.items()})
        elif atm not in (None, False):
            raise ValueError("scene.atmosphere must be a mapping, true, or absent")
        else:
            atm = None
        scene = cls(mics=mics, sources=sources, duration_s=float(raw['duration_s']),
                    sample_rate=int(raw.get('sample_rate', 48000)), atmosphere=atm,
                    speed_of_sound=float(raw['speed_of_sound']) if raw.get('speed_of_sound') else None,
                    seed=int(raw.get('seed', 0)))
        scene.validate()
        return scene

    def validate(self):
        if self.duration_s <= 0:
            raise ValueError("scene.duration_s must be positive")
        if self.c <= 0:
            raise ValueError("speed of sound must be positive")
        for s in self.sources:
            speed = float(np.linalg.norm(s.velocity))
            if speed >= 0.5 * self.c:
                raise ValueError(f"source {s.name!r}: speed {speed:.0f} m/s is too close to the speed of sound")
            if s.repeat_s is not None and s.repeat_s <= 0:
                raise ValueError(f"source {s.name!r}: repeat_s must be positive")


@dataclass
class Arrival:
    mic: int
    start_s: float              # when the emission's first sample reaches the mic
    end_s: float                # and its last
    distance_m: float           # path length at the start of the emission


@dataclass
class Emission:
    source: int
    index: int                  # repetition number
    emit_start_s: float
    emit_end_s: float
    position: Vec3              # source position at emit_start_s
    arrivals: List[Arrival] = field(default_factory=list)


@dataclass
class SceneResult:
    scene: Scene
    audio: List[np.ndarray]     # per mic, float32, at that mic's rate
    sample_rates: List[int]
    speed_of_sound: float
    emissions: List[Emission]

    def truth(self) -> Dict[str, Any]:
        return {
            'speed_of_sound_m_s': self.speed_of_sound,
            'duration_s': self.scene.duration_s,
            'mics': [{'name': m.name, 'position': list(m.position), 'sample_rate': sr,
                      'file': f'mic_{i}.wav'}
                     for i, (m, sr) in enumerate(zip(self.scene.mics, self.sample_rates))],
            'sources': [{'name': s.name, 'position': list(s.position), 'velocity': list(s.velocity)}
                        for s in self.scene.sources],
            'emissions': [asdict(e) for e in self.emissions],
        }

    def write(self, out_dir) -> Path:
        """mic_<i>.wav (float32) per microphone and truth.json."""
        import soundfile as sf
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for i, (y, sr) in enumerate(zip(self.audio, self.sample_rates)):
            sf.write(str(out / f'mic_{i}.wav'), y, sr, subtype='FLOAT')
        (out / 'truth.json').write_text(json.dumps(self.truth(), indent=1))
        return out


def render_scene(scene: Scene) -> SceneResult:
    scene.validate()
    c = scene.c
    signals: Dict[Tuple[int, int], np.ndarray] = {}
    audio, rates = [], []

    emissions: List[Emission] = []
    for si, src in enumerate(scene.sources):
        traj = src.trajectory
        for k, t0 in enumerate(src.emission_starts(scene.duration_s)):
            emissions.append(Emission(si, k, t0, t0, tuple(float(v) for v in traj.position(t0))))

    for mi, mic in enumerate(scene.mics):
        sr = scene.mic_rate(mic)
        n = int(round(scene.duration_s * sr))
        buf = np.zeros(n)
        mpos = np.asarray(mic.position, dtype=np.float64)
        for em in emissions:
            src = scene.sources[em.source]
            key = (em.source, sr)
            if key not in signals:
                signals[key] = generate(src.signal, sr)
            x = signals[key]
            traj = src.trajectory
            end_te = em.emit_start_s + (len(x) - 1) / sr
            if mi == 0:
                em.emit_end_s = end_te
            d0 = float(np.linalg.norm(traj.position(em.emit_start_s) - mpos))
            d1 = float(np.linalg.norm(traj.position(end_te) - mpos))
            em.arrivals.append(Arrival(mi, em.emit_start_s + d0 / c, end_te + d1 / c, d0))

            y, n0, dist = render_path(x, traj, mpos, em.emit_start_s, sr, c)
            if n0 >= n or n0 + len(y) <= 0:
                continue
            y = y * (10.0 ** (src.level_db / 20.0)) * (REFERENCE_DISTANCE_M / np.maximum(dist, REFERENCE_DISTANCE_M))
            if scene.atmosphere is not None:
                y = absorb_varying(y, sr, dist, scene.atmosphere)
            a, b = max(0, n0), min(n, n0 + len(y))
            buf[a:b] += y[a - n0:b - n0]
        buf *= 10.0 ** (mic.gain_db / 20.0)
        if mic.noise_db is not None:
            rng = np.random.default_rng([scene.seed, mi])
            buf += rng.standard_normal(n) * 10.0 ** (mic.noise_db / 20.0)
        audio.append(buf.astype(np.float32))
        rates.append(sr)
    return SceneResult(scene, audio, rates, c, emissions)


def main(argv=None):
    import argparse
    import yaml
    p = argparse.ArgumentParser(prog='bioacoustic-synthesis render-scene',
                                description="Render one fully specified scene (YAML or JSON): "
                                            "mic_<i>.wav per microphone and truth.json.")
    p.add_argument('scene', help="scene file (.yaml, .yml or .json)")
    p.add_argument('-o', '--out', default='scene_out', help="output folder")
    args = p.parse_args(argv)
    path = Path(args.scene)
    raw = json.loads(path.read_text()) if path.suffix == '.json' else yaml.safe_load(path.read_text())
    result = render_scene(Scene.from_dict(raw, base_dir=path.parent))
    out = result.write(args.out)
    print(f"[scene] {len(result.audio)} mics, {len(result.emissions)} emissions, "
          f"c = {result.speed_of_sound:.2f} m/s -> {out}")


if __name__ == '__main__':
    main()
