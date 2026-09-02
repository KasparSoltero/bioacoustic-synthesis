# spectrogram.py
# STFT, log scaling, PCEN, band filtering, dB normalization, PIL/numpy conversion

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from PIL import Image
from matplotlib.colors import hsv_to_rgb
from torchaudio.functional import spectrogram
from scipy.ndimage import median_filter

class Spectrogram:
    def __init__(self, waveform, sample_rate, n_fft=2048, hop_length=None, win_length=None, window=None, power=2.0, normalised=False, log_base=10.0):
        self.waveform = waveform
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length if hop_length is not None else n_fft // 4
        self.win_length = win_length if win_length is not None else n_fft
        self.window = window if window is not None else torch.hann_window(self.win_length, device=waveform.device)
        self.power = power
        self.normalised = normalised
        self.log_base = log_base
        
        self.is_logscale = False
        self._values = None # Lazy evaluation: computed only when requested

    @property
    def values(self):
        """Computes the spectrogram lazily. Only runs STFT if necessary."""
        if self._values is None:
            self._values = spectrogram(
                self.waveform,
                pad=0,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                power=self.power,
                normalized=self.normalised
            )
            if self.is_logscale:
                self._apply_logscale()
        return self._values

    @property
    def is_complex(self):
        # Determine theoretically if not computed, or practically if computed
        if self._values is not None:
            return self._values.is_complex()
        return self.power is None

    def to_complex(self):
        """Forces complex representation. Recomputes only if currently holding real values."""
        if not self.is_complex:
            self.power = None
            self._values = None # Invalidate cache to force STFT recomputation
        return self

    def to_real(self, power=2.0):
        """Converts to real. Derives mathematically if already complex to save STFT overhead."""
        if self.power == power:
            return self
            
        if self.is_complex and self._values is not None:
            # We already have complex values; compute magnitude/power directly
            if power == 1.0:
                self._values = self._values.abs()
            elif power == 2.0:
                # abs().pow(2) is mathematically identical to power=2.0
                self._values = self._values.abs().pow(2)
            else:
                self._values = None # Fallback for edge-case power values
        else:
            # We don't have complex values, so we must recompute STFT
            self._values = None 

        self.power = power
        return self

    def to_logscale(self):
        """Applies log scaling in-place if computed."""
        if not self.is_logscale:
            self.is_logscale = True
            if self._values is not None:
                self._apply_logscale()
        return self
        
    def _apply_logscale(self):
        original_height = self._values.shape[-2]
        log_scale = torch.logspace(0, 1, steps=original_height, base=self.log_base, device=self._values.device) - 1
        log_scale_indices = torch.clamp(log_scale * (original_height - 1) / (self.log_base - 1), 0, original_height - 1).long()
        self._values = self._values[..., log_scale_indices, :]

    def to_linear(self):
        """Reverts to linear scale. Drops the tensor to save memory; recomputes lazily next access."""
        if self.is_logscale:
            self.is_logscale = False
            self._values = None # Dropping cache is much safer for ML memory limits
        return self

    def to_melspec(self, n_mels=128):
        mel_spec_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window_fn=self.window,
            n_mels=n_mels,
            power=self.power,
            normalized=self.normalised
        ).to(self.waveform.device) # Ensure transform lives on the same device
        
        self._values = mel_spec_transform(self.values)
        return self._values

    def detect_bandpass(self, threshold_db: float = -60.0) -> tuple[int, int]:
        """
        Estimates the highpass and lowpass cutoff frequencies (in Hz) by finding
        where the smoothed median power spectrum exceeds `threshold_db` dBFS on
        each side. Returns (highpass_hz, lowpass_hz) as integers.
        """
        vals = self.values
        if self.is_complex:
            vals = vals.abs().pow(2)

        power_profile = vals[0].median(dim=-1).values.cpu().numpy().astype(np.float64)

        # Smooth: kernel ~2% of bins, minimum 5, must be odd
        n_bins = len(power_profile)
        kernel = max(5, int(n_bins * 0.02))
        if kernel % 2 == 0:
            kernel += 1
        smoothed = median_filter(power_profile, size=kernel)

        threshold_power = 10 ** (threshold_db / 10.0)
        active = smoothed > threshold_power
        active_indices = np.where(active)[0]
        if len(active_indices) == 0:
            return 0, self.sample_rate // 2

        low_bin  = int(active_indices[0])
        high_bin = int(active_indices[-1])

        nyquist = self.sample_rate / 2
        hz_per_bin = nyquist / (n_bins - 1)

        highpass_hz = int(low_bin  * hz_per_bin)
        lowpass_hz  = int(high_bin * hz_per_bin)

        return highpass_hz, lowpass_hz


def pcen(spec, s=0.025, alpha=0.01, delta=0.0, r=0.05, eps=1e-6):
    """
    Per-Channel Energy Normalisation. Expects (C, F, T) or (B, C, F, T);
    the moving average runs along T, independently per frequency bin.
    """
    if spec.ndim not in (3, 4):
        raise ValueError(f"pcen expects a 3D or 4D tensor, got {spec.ndim}D.")

    orig_shape = spec.shape
    if spec.ndim == 4:
        spec = spec.reshape(-1, orig_shape[-2], orig_shape[-1])

    channels = spec.shape[1]
    kernel_size = max(1, int(s * spec.shape[2]))
    weight = spec.new_full((channels, 1, kernel_size), 1.0 / kernel_size)

    M = F.conv1d(spec, weight, padding='same', groups=channels)
    out = (spec / (M + eps).pow(alpha) + delta).pow(r) - delta ** r
    return out.reshape(orig_shape)


def resample_log_mask_to_linear(log_mask, linear_shape, log_base=10.0):
    """Invert Spectrogram._apply_logscale for a mask.

    A mask predicted on a rendered image lives in flipped, log-frequency,
    resized image space. This maps it back onto the linear STFT grid so it can
    multiply a complex spectrogram. Caller must flipud first.

    _apply_logscale sends log row i to linear row ((base^(i/(H-1))-1)/(base-1))
    * (H-1); this samples the inverse, log = log_base(linear*(base-1)+1), and
    resizes time in the same grid_sample. Bilinear, so threshold the result.
    """
    height, width = linear_shape
    dev = log_mask.device
    gy, gx = torch.meshgrid(torch.linspace(-1, 1, height, device=dev),
                            torch.linspace(-1, 1, width, device=dev),
                            indexing='ij')
    y = (gy + 1) / 2
    base = torch.tensor(float(log_base), device=dev)
    log_y = torch.log(y * (base - 1) + 1) / torch.log(base)
    grid = torch.stack((gx, log_y * 2 - 1), dim=-1).unsqueeze(0)
    out = F.grid_sample(log_mask.float()[None, None], grid, mode='bilinear',
                        padding_mode='border', align_corners=False)
    return out[0, 0]


def istft(complex_spec, n_fft=2048, hop_length=512, win_length=2048, length=None):
    """Inverse of the Spectrogram STFT, with the same Hann window."""
    return torch.istft(complex_spec, n_fft=n_fft, hop_length=hop_length,
                       win_length=win_length,
                       window=torch.hann_window(win_length, device=complex_spec.device),
                       length=length)


def spec_to_pil(spec, resize=None, iscomplex=False,
                normalise='power_to_PCEN', color_mode='HSV'):
    """Converts a spectrogram tensor to a PIL image for model ingestion."""
    if iscomplex:
        spec = torch.abs(spec)

    if normalise == 'power_to_dB':
        spec = 10 * torch.log10(spec + 1e-6)
    elif normalise == 'dB_to_power':
        spec = 10 ** (spec / 10)
    elif normalise == 'power_to_PCEN':
        spec = pcen(spec)
    elif normalise == 'complex_to_PCEN':
        spec = pcen(torch.square(spec))

    arr = np.flipud(np.squeeze(spec.numpy()))
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-12)

    if color_mode == 'HSV':
        value = arr
        saturation = 4 * value * (1 - value)
        hue = np.tile(np.linspace(0, 1, arr.shape[0])[:, np.newaxis], (1, arr.shape[1]))
        rgb = np.clip(hsv_to_rgb(np.stack([hue, saturation, value], axis=-1)), 0, 1)
        img = Image.fromarray(np.uint8(rgb * 255), 'RGB')
    elif color_mode == 'RGB':
        img = Image.fromarray(np.uint8(np.stack([arr] * 3, axis=-1) * 255), 'RGB')
    else:
        img = Image.fromarray(np.uint8(arr * 255), 'L')

    return img.resize(resize, Image.Resampling.LANCZOS) if resize else img

if __name__ == "__main__":
    random_waveform = torch.randn(1, 48000 * 5)
    sample_rate = 48000

    test_waveform_path = 'PATHNAME'
    test_waveform, sample_rate = torchaudio.load(test_waveform_path)
    
    # Init lazily (no computation done yet)
    spec = Spectrogram(test_waveform, sample_rate, power=None) # Start complex
    
    print(f'is complex (before compute): {spec.is_complex}')
    
    # Computation triggers here
    print(f'mean (complex abs): {spec.values.abs().mean()}')
    
    # Mathematically derives real without running STFT again!
    spec.to_real(power=2.0)
    print(f'is complex after to_real: {spec.is_complex}')
    print(f'mean (real power=2): {spec.values.mean()}')

    # spec.to_logscale() 
    # print(f'mean (logscale): {spec.values.mean()}')

    figure, ax = plt.subplots(1, 1, figsize=(7, 7))
    plot_values = spec.values[0].abs().numpy() if spec.is_complex else spec.values[0].numpy()
    ax.imshow(plot_values, aspect='auto', origin='lower', vmin=0, vmax=1) 
    ax.set_xlabel('Time Frames')
    ax.set_ylabel('Frequency Bins')
    plt.show()