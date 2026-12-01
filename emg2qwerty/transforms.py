# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torchaudio
from scipy.signal import firwin, kaiserord, resample_poly


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)


@dataclass
class AntiAliasDownsample:
    """Decimate a time-first CPU EMG tensor using a delay-compensated FIR."""

    sample_rate: int
    source_rate: int = 2000
    passband_fraction: float = 0.8  # Fraction of target Nyquist
    attenuation_db: float = 60.0

    def __post_init__(self) -> None:
        if (
            not 0 < self.sample_rate < self.source_rate
            or self.source_rate % self.sample_rate
        ):
            raise ValueError("sample_rate must be a positive integer divisor below source_rate")
        if not 0 < self.passband_fraction < 1:
            raise ValueError("passband_fraction must be between zero and one")

        self.factor = self.source_rate // self.sample_rate
        stopband_hz = self.sample_rate / 2
        passband_hz = self.passband_fraction * stopband_hz
        width = (stopband_hz - passband_hz) / (self.source_rate / 2)
        # Kaiser order estimates can miss the target slightly at the band edge.
        taps, beta = kaiserord(self.attenuation_db + 1.0, width)
        self.kernel = firwin(
            taps | 1,
            (passband_hz + stopband_hz) / 2,
            window=("kaiser", beta),
            fs=self.source_rate,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        length = len(tensor) // self.factor
        if length == 0:
            return tensor[:0]

        # resample_poly centers the odd, symmetric FIR at each retained sample.
        # Reflect only within this window, including at the session boundaries.
        samples = tensor.numpy()
        output = resample_poly(
            samples,
            up=1,
            down=self.factor,
            axis=0,
            window=self.kernel.astype(samples.dtype, copy=False),
            padtype="reflect",
        )
        # Match center=False STFT frame counts even for jittered or clipped
        # windows. A final partial decimation interval cannot add a frame.
        return torch.from_numpy(output[:length])


@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16
    freq_bands: str = "full"
    sample_rate: int = 2000

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )
        assert self.freq_bands in FREQ_BANDS_HZ, f"freq_bands: {list(FREQ_BANDS_HZ)}"
        edges = FREQ_BANDS_HZ[self.freq_bands]
        self.band_matrix = None
        if edges is not None:
            hz = torch.arange(self.n_fft // 2 + 1) * self.sample_rate / self.n_fft
            self.band_matrix = torch.stack(
                [((hz >= lo) & (hz < hi)).float() for lo, hi in edges]
            )  # (bands, freq)
            assert (self.band_matrix.sum(dim=1) > 0).all(), "empty frequency band"

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        if self.band_matrix is not None:
            spec = torch.einsum("bf,...ft->...bt", self.band_matrix, spec)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)


# Frequency bands (Hz, [lo, hi)) that LogSpectrogram sums power over before the
# log. "rsg6" is SplashNet's Reduced Spectral Granularity: 6 roughly
# log-spaced bands that drop the DC bin. The last edge reaches past Nyquist so
# the 1000 Hz bin is included.
FREQ_BANDS_HZ: dict[str, list[tuple[float, float]] | None] = {
    "full": None,
    "rsg6": [
        (31.25, 62.5),
        (62.5, 125.0),
        (125.0, 250.0),
        (250.0, 375.0),
        (375.0, 687.5),
        (687.5, 1000.1),
    ],
}


@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float): Value to assign to the masked columns (default: 0.)
        freq_mask_mode (str): "specaug" uses the frequency masks above.
            "acm" replaces them with Aggressive Channel Masking from SplashNet
            (https://arxiv.org/abs/2506.12356): with probability ``acm_prob``
            the sample is masked, and then every (band, electrode) independently
            gets k ~ U{0, 1, 2} masks of width w ~ U{0, ..., 2F - 1} clamped to
            F, at a uniform start, across all time steps. F is the number of
            frequency bins. One mask erases an electrode with probability 1/2.
            (default: "specaug")
        acm_prob (float): Probability that a sample gets ACM. (default: 2/3)
        freq_mask_reference_bins (int | None): For proportional masking, draw
            widths as if that many bins were present, then scale and stochastically
            round each width. None uses the original torchaudio masking.
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float = 0.0
    freq_mask_mode: str = "specaug"
    acm_prob: float = 2 / 3
    freq_mask_reference_bins: int | None = None

    def __post_init__(self) -> None:
        assert self.freq_mask_mode in {"specaug", "acm"}
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )
        if self.freq_mask_reference_bins is not None:
            reference_bins = self.freq_mask_reference_bins
            if (
                not self.iid_freq_masks
                or reference_bins <= 0
                or not 0 <= self.freq_mask_param <= reference_bins
            ):
                raise ValueError("proportional masking requires iid masks and a valid reference width")

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=self.mask_value)

        # Frequency masks
        if self.freq_mask_mode == "acm":
            if np.random.rand() < self.acm_prob:
                mask = aggressive_channel_mask(x.shape[:-1])  # (..., C, freq)
                x = x.masked_fill(torch.from_numpy(mask)[..., None], self.mask_value)
        else:
            n_f_masks = np.random.randint(self.n_freq_masks + 1)
            for _ in range(n_f_masks):
                if self.freq_mask_reference_bins is None:
                    x = self.freq_mask(x, mask_value=self.mask_value)
                else:
                    x = self._proportional_frequency_mask(x)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)

    def _proportional_frequency_mask(self, x: torch.Tensor) -> torch.Tensor:
        reference_bins = self.freq_mask_reference_bins
        assert reference_bins is not None
        if self.freq_mask_param == 0:
            return x

        bins = x.shape[-2]
        shape = x.shape[:-2]  # One width and starting bin per band/electrode.
        reference_width = torch.randint(self.freq_mask_param, shape, device=x.device)
        scaled_width = reference_width * bins
        whole = torch.div(scaled_width, reference_bins, rounding_mode="floor")
        remainder = scaled_width % reference_bins
        width = whole + (torch.randint(reference_bins, shape, device=x.device) < remainder)
        start = (torch.rand(shape, device=x.device) * (bins - width + 1)).long()
        positions = torch.arange(bins, device=x.device)
        mask = (positions >= start[..., None]) & (positions < (start + width)[..., None])
        return x.masked_fill(mask[..., None], self.mask_value)


def aggressive_channel_mask(shape: Sequence[int], max_masks: int = 2) -> np.ndarray:
    """Boolean mask of ``shape`` = (..., freq) for ACM; see ``SpecAugment``."""
    *lead, F = shape
    n_masks = np.random.randint(max_masks + 1, size=lead)
    bins = np.arange(F)
    mask = np.zeros(shape, dtype=bool)
    for i in range(max_masks):
        width = np.minimum(np.random.randint(2 * F, size=lead), F)
        start = (np.random.rand(*lead) * (F - width + 1)).astype(int)
        mask |= (
            (bins >= start[..., None])
            & (bins < (start + width)[..., None])
            & (i < n_masks)[..., None]
        )
    return mask
