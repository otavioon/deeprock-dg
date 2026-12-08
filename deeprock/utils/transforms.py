from typing import List
import numpy as np
from minerva.transforms.transform import _Transform


class InstanceNormalization(_Transform):
    def __init__(self, eps: float = 1e-5, axis: tuple = (1, 2)):
        self.eps = eps
        self.axis = axis

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Apply z-normalization (zero mean, unit variance) per channel.

        Parameters
        ----------
        x : np.ndarray
            Input array of shape (C, H, W). Each channel will be normalized
            independently by subtracting its mean and dividing by its standard deviation.

        Returns
        -------
        np.ndarray
            Normalized array with the same shape as the input.

        Notes
        -----
        - Mean and standard deviation are computed over the spatial dimensions (H, W)
          for each channel.
        - A small epsilon (1e-5) is added to the standard deviation to prevent division by zero.
        """
        mean = x.mean(axis=self.axis, keepdims=True)
        std = x.std(axis=self.axis, keepdims=True) + self.eps
        return (x - mean) / std

    def __str__(self):
        return "InstanceNormalization()"


class InstanceNormalization2(InstanceNormalization):
    def __init__(self, eps: float = 1e-5, clip_value: float = 5, axis: tuple = (1, 2)):
        super().__init__(eps=eps, axis=axis)
        self.clip_value = clip_value

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Apply z-normalization (zero mean, unit variance) per channel, followed by clipping and then MinMax normalization.

        Parameters
        ----------
        x : np.ndarray
            Input array of shape (C, H, W). Each channel will be normalized
            independently by subtracting its mean and dividing by its standard deviation.

        Returns
        -------
        np.ndarray
            Normalized array with the same shape as the input.

        Notes
        -----
        - Mean and standard deviation are computed over the spatial dimensions (H, W)
          for each channel.
        - A small epsilon (1e-5) is added to the standard deviation to prevent division by zero.
        """
        znorm = super().__call__(x)
        clipped = np.clip(znorm, -self.clip_value, self.clip_value)
        ma = np.max(clipped)
        mi = np.min(clipped)
        return (clipped - mi) / (ma - mi)

    def __str__(self):
        return "InstanceNormalization2()"


class BinarizeLabel(_Transform):
    """Transform any label different than 0 to 1."""

    def __init__(self, cast_to: str = "int64"):
        self.cast_to = cast_to

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Binarize the input array by setting all non-zero values to 1.

        Parameters
        ----------
        x : np.ndarray
            Input array of any shape. All non-zero values will be set to 1.

        Returns
        -------
        np.ndarray
            Binarized array with the same shape as the input, where all non-zero values are replaced with 1.
        """
        return (x != 0).astype(self.cast_to)

    def __str__(self):
        return "BinarizeLabel()"


# ---------------------------------------------------------------------------
# Data augmentation (training only). Randomness comes from NumPy's global RNG,
# which Lightning seeds per dataloader worker (seed_everything(workers=True)),
# so augmented runs are reproducible for a given execution_id.
# ---------------------------------------------------------------------------


class RandomApply(_Transform):
    """Apply `transform` with probability `p`, otherwise return the input."""

    def __init__(self, transform, p: float = 0.5):
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.transform = transform
        self.p = p

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.transform(x) if np.random.random() < self.p else x

    def __str__(self):
        return f"RandomApply({self.transform}, p={self.p})"


class AmplitudeScaling(_Transform):
    """Multiply the amplitudes by a random factor drawn uniformly from
    `scale_range`. Applied after per-sample normalization (which would undo it
    if applied before)."""

    def __init__(self, scale_range: tuple = (0.8, 1.25)):
        low, high = scale_range
        if not 0 < low <= high:
            raise ValueError("scale_range must satisfy 0 < low <= high")
        self.scale_range = (float(low), float(high))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        factor = np.random.uniform(*self.scale_range)
        return (x * factor).astype(x.dtype, copy=False)

    def __str__(self):
        return f"AmplitudeScaling(scale_range={self.scale_range})"


class GaussianBlur(_Transform):
    """Gaussian blur over the two spatial (last) axes, with a standard
    deviation drawn uniformly from `sigma_range` (in pixels). Channels (and any
    leading axes) are not mixed."""

    def __init__(self, sigma_range: tuple = (0.5, 1.5)):
        low, high = sigma_range
        if not 0 < low <= high:
            raise ValueError("sigma_range must satisfy 0 < low <= high")
        self.sigma_range = (float(low), float(high))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from scipy.ndimage import gaussian_filter

        sigma = np.random.uniform(*self.sigma_range)
        sigmas = [0.0] * (x.ndim - 2) + [sigma, sigma]
        return gaussian_filter(x, sigma=sigmas, mode="reflect").astype(x.dtype, copy=False)

    def __str__(self):
        return f"GaussianBlur(sigma_range={self.sigma_range})"


def seismic_augmentation() -> List[_Transform]:
    """Training augmentation shared by the augmented dataset variants
    (facies:aicrowd_seamai_augmented, salt:tgs_augmented). Each step is applied
    independently with probability 0.5, after normalization/padding: amplitude
    scaling by a factor in [0.8, 1.25], then a Gaussian blur with sigma in
    [0.5, 1.5] px. Labels are not changed."""
    return [
        RandomApply(AmplitudeScaling(scale_range=(0.8, 1.25)), p=0.5),
        RandomApply(GaussianBlur(sigma_range=(0.5, 1.5)), p=0.5),
    ]
