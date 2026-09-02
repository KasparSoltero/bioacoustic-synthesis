# bioacoustic_synthesis/io.py
# Single audio IO backend. torchaudio 2.9 removed its load/save/info shims in
# favour of TorchCodec, which pins a matched FFmpeg + libtorch build; soundfile
# is already on the Perch path and covers wav/flac/ogg (and mp3 with
# libsndfile >= 1.1). torchaudio is still used for Resample and STFT — those are
# pure tensor ops with no codec dependency.

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import soundfile as sf
import torch

PathLike = Union[str, Path]


def audio_info(path: PathLike):
    """Header-only read — .frames, .samplerate, .channels without decoding."""
    return sf.info(str(path))


def load_audio(path: PathLike) -> Tuple[torch.Tensor, int]:
    """Returns a (channels, samples) float32 tensor and its native sample rate."""
    data, sr = sf.read(str(path), dtype='float32', always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(data.T)), int(sr)


def save_audio(path: PathLike, tensor: torch.Tensor, sample_rate: int,
               subtype: str = 'PCM_16'):
    """PCM_16 matches what torchaudio.save wrote for a float32 tensor, so
    existing synthesised datasets stay bit-depth comparable."""
    arr = tensor.detach().cpu().numpy()
    if arr.ndim == 1:
        arr = arr[None, :]
    sf.write(str(path), arr.T, int(sample_rate), subtype=subtype)