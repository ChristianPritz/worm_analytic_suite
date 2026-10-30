"""Background and stripe correction shared by the CZI viewer and slicer."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d


def _plot_profile(profile: np.ndarray, title: str) -> None:
    """Plot diagnostics without importing matplotlib during normal processing."""
    import matplotlib.pyplot as plt

    _, axis = plt.subplots(dpi=600)
    axis.plot(profile)
    axis.set_title(title)
    plt.show()


def estimate_background(
    image: np.ndarray, plot: bool = False, smoothing: bool = False
) -> np.ndarray:
    """Estimate the column background and scale it to each row's range."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        x_profile = np.nanmean(image, axis=0)
        y_profile = np.nanmean(image, axis=1)
    x = np.arange(len(x_profile))

    valid = ~np.isnan(x_profile)
    if np.sum(valid) < 5:
        x_profile = np.zeros_like(x_profile)
    else:
        x_profile = interp1d(
            x[valid], x_profile[valid], kind="linear", fill_value="extrapolate"
        )(x)
    if smoothing:
        x_profile = uniform_filter1d(x_profile, size=5, mode="reflect")

    x_normalized = (x_profile - np.min(x_profile)) / (
        np.max(x_profile) - np.min(x_profile) + 1e-12
    )
    background = np.zeros_like(image)
    for row_index, row_value in enumerate(y_profile):
        row_min = np.nanquantile(image[row_index, :], 0.05)
        row_max = np.nanquantile(image[row_index, :], 0.95)
        if np.isnan(row_min) or np.isnan(row_max) or row_min == row_max:
            background[row_index, :] = x_normalized * row_value
        else:
            background[row_index, :] = row_min + x_normalized * (row_max - row_min)

    if plot:
        _plot_profile(x_normalized, "Estimated X Background Profile")
    return background


def estimate_background_simple(
    image: np.ndarray, plot: bool = False, smoothing: bool = False
) -> np.ndarray:
    """Estimate a vertical-stripe background from the mean column profile."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        x_profile = np.nanmean(image, axis=0)
    x = np.arange(len(x_profile))
    valid = ~np.isnan(x_profile)
    if np.sum(valid) < 5:
        x_profile = np.zeros_like(x_profile)
    else:
        x_profile = interp1d(
            x[valid], x_profile[valid], kind="linear", fill_value="extrapolate"
        )(x)

    if smoothing:
        x_profile = uniform_filter1d(x_profile, size=5, mode="reflect")

    if plot:
        _plot_profile(x_profile, "Estimated X Background Profile")
    return np.tile(x_profile, (image.shape[0], 1))


def your_awb(image: np.ndarray) -> np.ndarray:
    """Scale each RGB channel so its mean intensity maps to 224."""
    balanced = np.asarray(image, dtype=float).copy()
    if balanced.ndim != 3:
        raise ValueError(f"Expected an HxWxC image, got shape {balanced.shape}")
    for channel in range(balanced.shape[2]):
        mean_value = np.mean(balanced[:, :, channel])
        if mean_value > 0:
            balanced[:, :, channel] *= 224.0 / mean_value
    return np.clip(balanced, 0, 255).astype(np.uint8)


def destripe(
    image: np.ndarray,
    quantile: float = 0.15,
    debug: bool = False,
    method: str = "simple",
) -> np.ndarray:
    """Remove column striping and apply the viewer's channel white balance."""
    source = np.asarray(image)
    if source.ndim != 3 or source.shape[2] < 1:
        raise ValueError(f"Expected an HxWxC image, got shape {source.shape}")
    if not 0.0 <= quantile < 1.0:
        raise ValueError("quantile must be in the range [0, 1)")

    corrected = np.empty(source.shape, dtype=np.int32)
    for channel in range(source.shape[2]):
        channel_image = source[:, :, channel]
        background_pixels = channel_image < np.quantile(channel_image, quantile)
        working = channel_image.astype(float)
        working[background_pixels] = np.nan
        if method == "simple":
            background = estimate_background_simple(working, plot=debug)
        else:
            # Preserve CZViewer's original API: every non-"simple" method uses
            # the row-scaled estimator.
            background = estimate_background(working, plot=debug)
        stripe_component = background.astype(int)
        stripe_component -= np.min(stripe_component)
        corrected[:, :, channel] = channel_image.astype(np.int32) - stripe_component
    return your_awb(corrected)


__all__ = ["destripe", "estimate_background", "estimate_background_simple", "your_awb"]
