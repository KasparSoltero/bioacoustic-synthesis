import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

@dataclass
class PathsConfig:
    vocalisations: List[str]
    negative: List[str]
    noise: List[str]
    output: str
    vocalisations_raw: List[str] = field(default_factory=list)

@dataclass
class SyntheticNoiseConfig:
    white: bool = True
    pink: bool = True
    brown: bool = True
    probability: float = 0.5
    db_range: Tuple[float, float] = (-46.0, -30.0)

@dataclass
class BackgroundMixingConfig:
    """Compose each background from the seed clip's nearest neighbours, of any
    length, instead of cropping one window-length file (noise_pool.py)."""
    enabled: bool = False
    # Combined clip duration to gather per background; 0 = length_seconds.
    min_total_s: float = 0.0
    max_clips: int = 8
    # Softness of the similarity weighting, in cosine-similarity units.
    temperature: float = 0.1
    # Clips shorter than this are dropped as unusable.
    min_clip_s: float = 0.25

@dataclass
class SynthesisConfig:
    n_soundscapes: int
    length_seconds: int
    sample_rate: int
    positive_overlay_range: Tuple[int, int]
    negative_overlay_range: Tuple[int, int]
    negative_snr_db_range: Tuple[float, float]
    repetitions: Tuple[int, int]
    repetitions_spacing_s: Tuple[float, float]
    snr_db_range: Tuple[float, float]
    minimum_mask_area_px: int = 50
    mask_threshold_db: float = 5.0
    edge_fade_ms: int = 20
    allow_bandpass: bool = True
    bandpass_tolerance_hz: int = 500
    synthetic_noise: SyntheticNoiseConfig = field(default_factory=SyntheticNoiseConfig)
    background_mixing: BackgroundMixingConfig = field(default_factory=BackgroundMixingConfig)

@dataclass
class ProportionsConfig:
    species: Dict[str, float] = field(default_factory=dict)
    noise: Dict[str, float] = field(default_factory=dict)

@dataclass
class OutputConfig:
    include_audio: bool
    include_spectrogram: bool
    include_masks: bool
    include_boxes: bool
    overwrite: bool
    color_mode: str
    include_presence: bool = False
    include_simple_labels: bool = True
    generate_raw_dataset: bool = False
    include_classes: List[str] = field(default_factory=list)
    ignore_classes: List[str] = field(default_factory=list)
    target_db: float = -10.0

@dataclass
class SpectrogramConfig:
    n_fft: int
    win_length: int
    hop_length: int
    log_base: float = 10.0

@dataclass
class MotionConfig:
    """A source moving in a straight line at constant velocity. Either an
    explicit `velocity` (m/s, [vx, vy, vz]) or a speed drawn from `speed_m_s`
    in the horizontal plane, heading `heading_deg` (counter-clockwise from +x;
    None = uniform at random), plus a vertical speed from `climb_m_s`."""
    velocity: Optional[Tuple[float, float, float]] = None
    speed_m_s: Tuple[float, float] = (0.0, 0.0)
    heading_deg: Optional[float] = None
    climb_m_s: Tuple[float, float] = (0.0, 0.0)

@dataclass
class SourceConfig:
    """Where the vocalising source is. `random` draws each source in a disc of
    `max_radius_m` around the centroid of the microphones, with z drawn from
    `z`; `fixed` puts every source at `position`. With `motion` the position
    is where the source is when its first call starts, and it keeps moving
    through all its calls."""
    mode: str = 'random'
    max_radius_m: float = 0.0
    z: Optional[Tuple[float, float]] = None
    position: Optional[Tuple[float, float, float]] = None
    motion: Optional[MotionConfig] = None

@dataclass
class AtmosphereConfig:
    """Air the sound travels through, for frequency-dependent atmospheric
    absorption (ISO 9613-1). Absorption rises steeply with frequency and depends
    on temperature and humidity: at 40 kHz about 0.6 dB/m at 0 C / 80 % RH and
    1.3 dB/m at 20 C / 70 % RH; at 4 kHz 0.02-0.05 dB/m."""
    temperature_c: float = 20.0
    relative_humidity: float = 70.0     # percent
    pressure_kpa: float = 101.325

@dataclass
class LocalisationConfig:
    """Several microphones hearing the same events (localisation.py). Positions
    are metres in one shared frame."""
    mics: List[Tuple[float, float, float]]
    source: SourceConfig
    # SNR of a source measured 1 m from a microphone, against that stream's own
    # background; spherical spreading takes off 20*log10(distance_m) from it.
    source_snr_db_range: Tuple[float, float]
    speed_of_sound: float = 343.0
    # Each extra microphone's background seed is drawn from this many clips
    # nearest to the first microphone's seed.
    background_spread: int = 5
    # Atmospheric absorption along each path, beyond the 1 m reference. None
    # (the default) = spherical spreading only.
    atmosphere: Optional[AtmosphereConfig] = None

@dataclass
class Config:
    paths: PathsConfig
    synthesis: SynthesisConfig
    proportions: ProportionsConfig
    output: OutputConfig
    spectrogram: SpectrogramConfig
    localisation: Optional[LocalisationConfig] = None

    @property
    def multi_stream(self) -> bool:
        return self.localisation is not None and len(self.localisation.mics) >= 2

    def validate(self):
        species_sum = sum(self.proportions.species.values())
        if species_sum > 1.0:
            raise ValueError(f"Species proportions sum to {species_sum}, which is > 1.0")
            
        noise_sum = sum(self.proportions.noise.values())
        if noise_sum > 1.0:
            raise ValueError(f"Noise proportions sum to {noise_sum}, which is > 1.0")

        if self.synthesis.positive_overlay_range[0] > self.synthesis.positive_overlay_range[1]:
            raise ValueError("positive_overlay_range min cannot be greater than max.")

        if self.synthesis.snr_db_range[0] > self.synthesis.snr_db_range[1]:
            raise ValueError("snr_db_range min cannot be greater than max.")

        if self.synthesis.negative_snr_db_range[0] > self.synthesis.negative_snr_db_range[1]:
            raise ValueError("negative_snr_db_range min cannot be greater than max.")

def _vec3(val, what: str) -> Tuple[float, float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{what} must be [x, y, z] in metres (use 0 for z in a 2D layout), got {val!r}")
    return tuple(float(v) for v in val)

def _parse_localisation(raw: Optional[dict]) -> Optional[LocalisationConfig]:
    """None when no localisation is configured, or when one microphone is
    given without source motion or an atmosphere (nothing to simulate); a
    malformed block is an error. One microphone with motion or an atmosphere
    simulates the source's distance, movement and air absorption for that
    single recording."""
    if not raw or not raw.get('mics'):
        return None
    mics = [_vec3(m, f"localisation.mics[{i}]") for i, m in enumerate(raw['mics'])]
    propagation = bool((raw.get('source') or {}).get('motion')) or raw.get('atmosphere') not in (None, False)
    if len(mics) < 2 and not propagation:
        print("[Config] localisation has fewer than two microphones and no source motion or atmosphere: "
              "no localisation simulation.")
        return None

    src_raw = dict(raw.get('source') or {})
    mode = src_raw.get('mode', 'random')
    if mode == 'random':
        if not src_raw.get('max_radius_m', 0) > 0:
            raise ValueError("localisation.source.max_radius_m must be > 0 for mode 'random'")
        if 'z' not in src_raw:
            raise ValueError("localisation.source.z is required for mode 'random': a height in metres "
                             "(e.g. 0 for 2D) or a [min, max] range (e.g. [-2, 30])")
        z = src_raw['z']
        z = (float(z), float(z)) if isinstance(z, (int, float)) else tuple(float(v) for v in z)
        if len(z) != 2 or z[0] > z[1]:
            raise ValueError(f"localisation.source.z must be a number or [min, max], got {src_raw['z']!r}")
        source = SourceConfig('random', float(src_raw['max_radius_m']), z)
    elif mode == 'fixed':
        source = SourceConfig('fixed', position=_vec3(src_raw.get('position'), "localisation.source.position"))
    else:
        raise ValueError(f"localisation.source.mode must be 'random' or 'fixed', got {mode!r}")
    source.motion = _parse_motion(src_raw.get('motion'))

    if 'source_snr_db_range' not in raw:
        raise ValueError("localisation.source_snr_db_range is required: the SNR in dB of a source 1 m "
                         "from a microphone, e.g. [20, 90]")
    snr = tuple(float(v) for v in raw['source_snr_db_range'])
    if len(snr) != 2 or snr[0] > snr[1]:
        raise ValueError("localisation.source_snr_db_range must be [min, max]")
    c_raw = raw.get('speed_of_sound', 343.0)
    c_from_atmosphere = isinstance(c_raw, str) and c_raw.strip().lower() == 'atmosphere'
    loc = LocalisationConfig(mics=mics, source=source, source_snr_db_range=snr,
                             speed_of_sound=343.0 if c_from_atmosphere else float(c_raw),
                             background_spread=int(raw.get('background_spread', 5)))
    if loc.speed_of_sound <= 0 or loc.background_spread < 1:
        raise ValueError("localisation.speed_of_sound and background_spread must be positive")
    loc.atmosphere = _parse_atmosphere(raw.get('atmosphere'))
    if c_from_atmosphere:
        # speed_of_sound: atmosphere = derive it from the air (Cramer 1993) instead of a fixed value
        if loc.atmosphere is None:
            raise ValueError("localisation.speed_of_sound: atmosphere needs an atmosphere block")
        from bioacoustic_synthesis.localisation import speed_of_sound
        atm = loc.atmosphere
        loc.speed_of_sound = speed_of_sound(atm.temperature_c, atm.relative_humidity, atm.pressure_kpa)
    return loc


def _range(val, what: str) -> Tuple[float, float]:
    """A number or [min, max]."""
    r = (float(val), float(val)) if isinstance(val, (int, float)) else tuple(float(v) for v in val)
    if len(r) != 2 or r[0] > r[1]:
        raise ValueError(f"{what} must be a number or [min, max], got {val!r}")
    return r


def _parse_motion(raw) -> Optional[MotionConfig]:
    """Absent, null or false: a still source. A mapping with `velocity`
    ([vx, vy, vz] m/s), or with `speed_m_s` (number or [min, max]) and
    optionally `heading_deg` and `climb_m_s` (number or [min, max])."""
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("localisation.source.motion must be a mapping with velocity, or with speed_m_s "
                         f"(and optionally heading_deg, climb_m_s); got {raw!r}")
    unknown = set(raw) - {'velocity', 'speed_m_s', 'heading_deg', 'climb_m_s'}
    if unknown:
        raise ValueError(f"localisation.source.motion: unknown key(s) {sorted(unknown)}")
    if 'velocity' in raw:
        if set(raw) - {'velocity'}:
            raise ValueError("localisation.source.motion: give either velocity, or speed_m_s / heading_deg / "
                             "climb_m_s, not both")
        return MotionConfig(velocity=_vec3(raw['velocity'], "localisation.source.motion.velocity"))
    if 'speed_m_s' not in raw:
        raise ValueError("localisation.source.motion needs velocity or speed_m_s")
    m = MotionConfig(speed_m_s=_range(raw['speed_m_s'], "localisation.source.motion.speed_m_s"),
                     heading_deg=None if raw.get('heading_deg') is None else float(raw['heading_deg']),
                     climb_m_s=_range(raw.get('climb_m_s', 0.0), "localisation.source.motion.climb_m_s"))
    if m.speed_m_s[0] < 0:
        raise ValueError("localisation.source.motion.speed_m_s must be >= 0")
    return m


def _parse_atmosphere(raw) -> Optional[AtmosphereConfig]:
    """Absent, null or false: no absorption. true or {}: the defaults (20 C,
    70 % RH, 101.325 kPa). A mapping overrides any of them."""
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("localisation.atmosphere must be true, or a mapping of temperature_c, "
                         f"relative_humidity and pressure_kpa; got {raw!r}")
    unknown = set(raw) - {'temperature_c', 'relative_humidity', 'pressure_kpa'}
    if unknown:
        raise ValueError(f"localisation.atmosphere: unknown key(s) {sorted(unknown)}")
    atm = AtmosphereConfig(**{k: float(v) for k, v in raw.items()})
    if not -50.0 <= atm.temperature_c <= 60.0:
        raise ValueError("localisation.atmosphere.temperature_c must be within -50..60")
    if not 0.0 < atm.relative_humidity <= 100.0:
        raise ValueError("localisation.atmosphere.relative_humidity must be in (0, 100] percent")
    if not atm.pressure_kpa > 0.0:
        raise ValueError("localisation.atmosphere.pressure_kpa must be positive")
    return atm

def _ensure_list(val) -> List[str]:
    if isinstance(val, str):
        return [val]
    elif isinstance(val, list):
        return [str(v) for v in val]
    return []

def load_config(yaml_path: str = "config.yaml") -> Config:
    with open(yaml_path, 'r') as f:
        raw = yaml.safe_load(f)

    synth_raw = raw.get('synthesis', {})
    synth_raw['positive_overlay_range'] = tuple(synth_raw.get('positive_overlay_range', [1, 1]))
    synth_raw['negative_overlay_range'] = tuple(synth_raw.get('negative_overlay_range', [0, 0]))
    synth_raw['repetitions'] = tuple(synth_raw.get('repetitions', [1, 1]))
    synth_raw['repetitions_spacing_s'] = tuple(synth_raw.get('repetitions_spacing_s', [0.5, 3.0]))

    # SNR is a true dB power ratio now. The old linear `snr_range` was multiplied
    # into a mismatched unit, so a silent default here would produce
    # plausible-looking but wrong audio. Fail loudly instead.
    for old, new in (('snr_range', 'snr_db_range'),
                     ('negative_snr_range', 'negative_snr_db_range')):
        if old in synth_raw:
            raise ValueError(f"synthesis.{old} has been replaced by {new}, in dB.")
        if new not in synth_raw:
            raise ValueError(f"config is missing synthesis.{new} (dB, e.g. [0, 25])")
        synth_raw[new] = tuple(synth_raw[new])
    
    noise_raw = synth_raw.pop('synthetic_noise', {})
    if 'db_range' in noise_raw:
        noise_raw['db_range'] = tuple(noise_raw['db_range'])
    synth_noise_config = SyntheticNoiseConfig(**noise_raw)
    synth_raw['synthetic_noise'] = synth_noise_config
    synth_raw['background_mixing'] = BackgroundMixingConfig(**(synth_raw.pop('background_mixing', None) or {}))

    prop_raw = raw.get('proportions', {})
    species_props = prop_raw.get('species') or {}
    noise_props = prop_raw.get('noise') or {}

    raw_paths = raw.get('paths', {})
    paths_config = PathsConfig(
        vocalisations=_ensure_list(raw_paths.get('vocalisations')),
        vocalisations_raw=_ensure_list(raw_paths.get('vocalisations_raw')),
        negative=_ensure_list(raw_paths.get('negative')),
        noise=_ensure_list(raw_paths.get('noise')),
        output=raw_paths.get('output', 'output')
    )

    raw_output = raw.get('output', {})
    if 'val_ratio' in raw_output:
        raise ValueError("output.val_ratio has been removed — the synthesiser no "
                         "longer splits train/val; downstream training does.")
    if 'ignore_classes' in raw_output:
        raw_output['ignore_classes'] = _ensure_list(raw_output['ignore_classes'])
    if 'include_classes' in raw_output:
        raw_output['include_classes'] = _ensure_list(raw_output['include_classes'])
    elif 'include_species' in raw_output:
        raw_output['include_classes'] = _ensure_list(raw_output.pop('include_species'))

    config = Config(
        paths=paths_config,
        synthesis=SynthesisConfig(**synth_raw),
        proportions=ProportionsConfig(species=species_props, noise=noise_props),
        output=OutputConfig(**raw_output),
        spectrogram=SpectrogramConfig(**raw.get('spectrogram', {})),
        localisation=_parse_localisation(raw.get('localisation')),
    )

    config.validate()
    return config