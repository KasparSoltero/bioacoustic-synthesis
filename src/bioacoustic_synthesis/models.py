# bioacoustic_synthesis/models.py
"""
Download and run the models published alongside this package.

Which weights belong to this release is recorded in `models.toml`; nothing
here hard-codes a repo or version. Needs the optional extra:

    pip install "bioacoustic-synthesis[models]"

    from bioacoustic_synthesis.models import Isolator
    iso = Isolator.load("/path/to/model")      # a local folder; or a models.toml name
    for det in iso.detect("recording.wav"):
        print(det.start_s + det.t0_s, det.score)
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, List, Optional, Union

import numpy as np
import yaml

from bioacoustic_synthesis.inference import WindowRenderer

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

__all__ = ["ModelSpec", "available_models", "download_model", "Detection", "Isolator"]

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

_MODELS_TOML = Path(__file__).with_name("models.toml")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    kind: str
    license: str = ""
    description: str = ""


def available_models() -> dict:
    """name -> ModelSpec for every model this package release knows about."""
    with open(_MODELS_TOML, "rb") as f:
        raw = tomllib.load(f)
    return {name: ModelSpec(name=name, **fields) for name, fields in raw.items()}


def _need_hub():
    try:
        import huggingface_hub
    except ImportError as e:
        raise ImportError('Models need the optional extra: '
                          'pip install "bioacoustic-synthesis[models]"') from e
    return huggingface_hub


def download_model(name: str, revision: Optional[str] = None,
                   cache_dir: Optional[PathLike] = None) -> Path:
    """Fetch (or reuse the cached copy of) a model and return its local folder.

    `revision` overrides the one pinned in models.toml: a tag, branch
    (`"main"` for the newest upload) or commit SHA.
    """
    specs = available_models()
    if name not in specs:
        if not specs:
            raise KeyError(f"no models are published yet, so {name!r} cannot be "
                           "downloaded. To use weights you already have, pass their "
                           "local folder, e.g. Isolator.load('/path/to/folder').")
        raise KeyError(f"unknown model {name!r}; available: {sorted(specs)}")
    spec = specs[name]
    rev = revision or spec.revision
    path = _need_hub().snapshot_download(spec.repo, revision=rev,
                                         cache_dir=str(cache_dir) if cache_dir else None)
    log.info("%s @ %s from %s (licence: %s)", name, rev, spec.repo, spec.license or "see model card")
    return Path(path)


@dataclass
class Detection:
    """One segmented vocalisation in one window.

    `mask` and `box` are in the model's image pixels (origin top-left,
    frequency increasing upwards, log-frequency axis). Time is linear, so
    `t0_s`/`t1_s` are seconds from the start of the window; add `start_s` for
    seconds from the start of the file.
    """
    window_index: int
    start_s: float
    score: float
    mask: np.ndarray                  # (H, W) bool
    box: tuple                        # (x0, y0, x1, y1), pixels
    t0_s: float
    t1_s: float


class Isolator:
    """Species-agnostic vocalisation segmenter (Mask2Former on spectrograms)."""

    def __init__(self, model, processor, renderer: WindowRenderer, device: str):
        self.model, self.processor, self.renderer, self.device = model, processor, renderer, device

    @classmethod
    def load(cls, name_or_path: PathLike = "isolator", revision: Optional[str] = None,
             device: Optional[str] = None, cache_dir: Optional[PathLike] = None) -> "Isolator":
        """`name_or_path` is a models.toml name or a local model folder."""
        import torch
        try:
            from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        except ImportError as e:
            raise ImportError('Models need the optional extra: '
                              'pip install "bioacoustic-synthesis[models]"') from e

        path = Path(name_or_path)
        if not path.is_dir():
            path = download_model(str(name_or_path), revision, cache_dir)
        if device is None:
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
        model = Mask2FormerForUniversalSegmentation.from_pretrained(path).to(device).eval()
        processor = AutoImageProcessor.from_pretrained(path)
        return cls(model, processor, _renderer_from(path / "render_config.yaml"), device)

    def predict_image(self, image, threshold: float = 0.5, window_index: int = 0,
                      start_s: float = 0.0) -> List[Detection]:
        """Segment one already-rendered spectrogram image (PIL, as `renderer` makes)."""
        import torch
        image = image.convert("RGB")
        inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_instance_segmentation(
            outputs, threshold=threshold, target_sizes=[image.size[::-1]])[0]
        seg = res["segmentation"].cpu().numpy()
        w = image.size[0]
        length = self.renderer.length_seconds
        dets = []
        for info in res["segments_info"]:
            mask = seg == info["id"]
            if not mask.any():
                continue
            ys, xs = np.where(mask)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            dets.append(Detection(window_index, start_s, float(info["score"]), mask,
                                  (x0, int(ys.min()), x1, int(ys.max()) + 1),
                                  x0 / w * length, x1 / w * length))
        return dets

    def detect(self, audio_path: PathLike, threshold: float = 0.5) -> Iterator[Detection]:
        """Segment a file in non-overlapping windows (a short tail is dropped)."""
        for win in self.renderer.windows(audio_path):
            yield from self.predict_image(win.image, threshold, win.index, win.start_s)


def _renderer_from(path: Path) -> WindowRenderer:
    """WindowRenderer from a model's render_config.yaml (see inference.py for
    why rendering parameters travel with the weights)."""
    with open(path) as f:
        r = yaml.safe_load(f)
    cfg = SimpleNamespace(
        synthesis=SimpleNamespace(sample_rate=r["sample_rate"], length_seconds=r["length_seconds"]),
        output=SimpleNamespace(target_db=r["target_db"], color_mode=r["color_mode"]),
        spectrogram=SimpleNamespace(**r["spectrogram"]))
    return WindowRenderer(cfg, resize=r.get("resize", 640))
