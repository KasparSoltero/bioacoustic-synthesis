# bioacoustic_synthesis/inference.py
"""
Render arbitrary audio into the exact image a detector was trained on.

Preprocessing parity is the highest-risk item in any train-on-synthetic /
test-on-real evaluation: a detector trained on PCEN images of dB-normalised
windows sees a different distribution if inference re-derives any step even
slightly differently, and nothing raises — AP just quietly drops, and the
result reads as a domain-transfer failure.

So parity here is structural rather than transcribed. This reads the dataset's
own generation_config.yaml (written next to the images by dataset.py) and
re-calls the same Spectrogram and spec_to_pil code the synthesiser used. No
constant is copied by hand, and any future change to the rendering chain moves
training and inference together.

The chain, matching dataset.py exactly:

    load -> mono -> DC removal -> (resample) -> crop to length_seconds
      -> set_db(output.target_db)
      -> Spectrogram(n_fft, win_length, hop_length, log_base)
      -> to_real(power=2.0) -> to_logscale()
      -> spec_to_pil(resize=(640, 640), normalise='power_to_PCEN',
                     color_mode=output.color_mode)

Deliberately absent: bandpass. The synthesiser's bandpass is the *background's*
detected band, which has no counterpart on real audio, and the R1 configs set
allow_bandpass: false in any case.

Known non-identity, stated rather than hidden: DC offset is removed per file
here, but per source clip and background at synthesis time. Both are a mean
subtraction over a signal whose mean is ~0.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Union

import torch

from bioacoustic_synthesis.config import Config, load_config
from bioacoustic_synthesis.spectrogram import Spectrogram, spec_to_pil
from bioacoustic_synthesis.waveform import Waveform

PathLike = Union[str, Path]


@dataclass
class Window:
    """One model input. `start_s` is relative to the start of the source file."""
    index: int
    start_s: float
    image: object          # PIL.Image


class WindowRenderer:
    """Audio -> the image the detector was trained on.

    Construct with `from_generation_config(<dataset>/generation_config.yaml)`;
    the dataset directory that produced the weights is the only authoritative
    record of how its images were made.
    """

    def __init__(self, config: Config, hop_seconds: Optional[float] = None,
                 resize: int = 640):
        self.config = config
        self.sample_rate = int(config.synthesis.sample_rate)
        self.length_seconds = float(config.synthesis.length_seconds)
        # Default hop == window: non-overlapping, per the R2 marking protocol,
        # where the 10 s window is the review unit and no cross-boundary
        # stitching is applied.
        self.hop_seconds = float(hop_seconds if hop_seconds is not None
                                 else config.synthesis.length_seconds)
        self.target_db = float(config.output.target_db)
        self.color_mode = config.output.color_mode
        # resize=None renders at native STFT resolution — used only by the
        # parity check's NEAREST-vs-LANCZOS sensitivity control.
        self.resize = int(resize) if resize else None

    @classmethod
    def from_generation_config(cls, path: PathLike, **kwargs) -> "WindowRenderer":
        return cls(load_config(str(path)), **kwargs)

    def describe(self) -> str:
        s = self.config.spectrogram
        return (f"WindowRenderer(sr={self.sample_rate}, "
                f"window={self.length_seconds}s, hop={self.hop_seconds}s, "
                f"target_db={self.target_db}, color_mode={self.color_mode}, "
                f"n_fft={s.n_fft}, win={s.win_length}, hop_length={s.hop_length}, "
                f"log_base={s.log_base}, resize={self.resize})")

    # -- core -------------------------------------------------------------

    def render_tensor(self, samples: torch.Tensor, apply_target_db: bool = True):
        """(1, N) or (N,) float32 at self.sample_rate -> PIL image.

        `apply_target_db=False` exists only as a negative control for the
        parity check — it is never the right setting for inference.
        """
        if samples.ndim == 1:
            samples = samples.unsqueeze(0)
        wf = Waveform(samples.clone(), self.sample_rate)
        if apply_target_db:
            wf.set_db(self.target_db)

        s = self.config.spectrogram
        spec = Spectrogram(wf.tensor, wf.sample_rate,
                           n_fft=s.n_fft, hop_length=s.hop_length,
                           win_length=s.win_length, log_base=s.log_base)
        spec.to_real(power=2.0)
        spec.to_logscale()
        return spec_to_pil(spec.values.cpu(),
                           resize=(self.resize, self.resize) if self.resize else None,
                           iscomplex=False,
                           normalise='power_to_PCEN',
                           color_mode=self.color_mode)

    # -- file iteration ---------------------------------------------------

    def windows(self, path: PathLike, **kwargs) -> Iterator[Window]:
        """Non-overlapping windows over a file. A tail shorter than one full
        window is DROPPED, never zero-padded — a padded tail is an artefact
        the detector was never trained on. On both R2 corpora the file
        duration is an exact multiple of the window, so nothing is lost."""
        wf = Waveform.load(str(path), target_sr=self.sample_rate)
        n = int(round(self.length_seconds * self.sample_rate))
        hop = int(round(self.hop_seconds * self.sample_rate))
        total = wf.tensor.shape[1]
        for i, start in enumerate(range(0, max(total - n + 1, 0), hop)):
            yield Window(index=i,
                         start_s=start / self.sample_rate,
                         image=self.render_tensor(wf.tensor[:, start:start + n],
                                                  **kwargs))

    def n_windows(self, path: PathLike) -> int:
        from bioacoustic_synthesis.io import audio_info
        info = audio_info(str(path))
        total = int(round(info.frames * self.sample_rate / info.samplerate))
        n = int(round(self.length_seconds * self.sample_rate))
        hop = int(round(self.hop_seconds * self.sample_rate))
        return max(0, (total - n) // hop + 1) if total >= n else 0