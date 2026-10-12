import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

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
    """Compose each background from neighbouring noise clips of any length
    instead of cropping one window-length file (noise_pool.py)."""
    enabled: bool = False
    # Combined clip duration to gather per background; 0 = length_seconds.
    min_total_s: float = 0.0
    max_clips: int = 8
    # k-means regions the seed clip rotates through; 0 = sqrt(n clips).
    n_regions: int = 0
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
class Config:
    paths: PathsConfig
    synthesis: SynthesisConfig
    proportions: ProportionsConfig
    output: OutputConfig
    spectrogram: SpectrogramConfig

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
        spectrogram=SpectrogramConfig(**raw.get('spectrogram', {}))
    )

    config.validate()
    return config