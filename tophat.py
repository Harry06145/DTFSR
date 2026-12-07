"""Multi-scale white top-hat features for NIR-I vessel / background splitting.

The NIR-I frames contain bright vessel cores surrounded by a broad scattering
halo.  A white top-hat (``x - opening(x)``) removes structures larger than the
structuring element, so a bank of radii keeps thin vessels of different widths
while suppressing the smooth background.  The paired low-pass channel carries
the background tone; together they turn the A -> B translation into a
vessel-enhancement / background-denoising problem instead of asking the network
to rediscover the decomposition from the raw frame.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F


def _as_scales(scales: Sequence[int]) -> Tuple[int, ...]:
    out = tuple(max(1, int(s)) for s in scales)
    if not out:
        raise ValueError("tophat scales must not be empty")
    return out


def white_tophat(x: torch.Tensor, radius: int) -> torch.Tensor:
    """White top-hat with a square structuring element of size ``2r+1``.

    ``opening = dilate(erode(x))`` is computed with max-pooling; the result is
    rectified so negative lobes cannot leak into the features.  This module is
    only ever applied to detached conditioning images, so its non-smooth edges
    do not enter the backward graph.
    """
    radius = max(1, int(radius))
    kernel = 2 * radius + 1
    erode = -F.max_pool2d(-x, kernel, stride=1, padding=radius)
    opening = F.max_pool2d(erode, kernel, stride=1, padding=radius)
    return F.relu(x - opening)


def multi_scale_tophat(x: torch.Tensor, scales: Sequence[int]) -> torch.Tensor:
    """Stack one white top-hat map per radius: ``[B, len(scales), H, W]``."""
    return torch.cat([white_tophat(x, r) for r in _as_scales(scales)], dim=1)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur (zero gradient; used for conditioning only)."""
    sigma = float(sigma)
    if sigma <= 0:
        return x
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    channels = x.shape[1]
    kx = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    y = F.pad(x.float(), (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, kx, groups=channels)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, ky, groups=channels)
    return y.to(dtype=x.dtype)


def tophat_condition(
    image: torch.Tensor,
    scales: Sequence[int] = (7, 12, 20),
    low_sigma: float = 15.0,
    include_low: bool = True,
    gain: float = 1.0,
) -> torch.Tensor:
    """Build the adapter conditioning stack from a NIR-I image in ``[-1, 1]``.

    Returns ``len(scales)`` top-hat channels (optionally followed by one
    low-pass background channel).  The input is detached: these are fixed
    image-processing features, not parameters to optimise.
    """
    with torch.no_grad():
        x = image.detach().float()
        feats = [multi_scale_tophat(x, scales) * float(gain)]
        if include_low:
            feats.append(gaussian_blur(x, low_sigma))
        return torch.cat(feats, dim=1).to(dtype=image.dtype)


def tophat_feature_channels(scales: Sequence[int], include_low: bool = True,
                            enabled: bool = True) -> int:
    if not enabled:
        return 0
    return len(_as_scales(scales)) + (1 if include_low else 0)


def vessel_mask(
    image: torch.Tensor,
    scales: Sequence[int] = (7, 12, 20),
    quantile: float = 0.99,
    max_samples: int = 65536,
) -> torch.Tensor:
    """Soft vessel support from the strongest multi-tophat response.

    The threshold is a per-image upper quantile estimated on a strided
    subsample, which keeps the mask adaptive to exposure without a full sort.
    """
    with torch.no_grad():
        x = image.detach().float()
        response = multi_scale_tophat(x, scales).amax(dim=1, keepdim=True)
        flat = response.flatten(1)
        stride = max(1, int(torch.ceil(torch.tensor(flat.shape[1] / max(1, max_samples))).item()))
        sample = flat[:, ::stride]
        # ``quantile`` is normally >0.99, where a direct quantile is dominated
        # by the large zero background of the top-hat response.  Select the
        # top (1 - quantile) fraction explicitly instead, then require a
        # strictly positive response so flat background never becomes "vessel".
        k = max(1, int(round((1.0 - float(quantile)) * sample.shape[1])))
        threshold = torch.topk(sample, k=min(k, sample.shape[1]), dim=1).values[:, -1]
        threshold = threshold.view(-1, 1, 1, 1)
        return ((response >= threshold) & (response > 1e-6)).to(dtype=image.dtype)
