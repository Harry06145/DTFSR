"""The six training objectives of DTFSR.

The student is trained with

    L = w_cond  * L_cond    (conditional flow matching, Eq. 17)
      + w_cycle * L_cycle   (reverse-cycle reconstruction, Eq. 12)
      + w_hist  * L_hist    (intensity histogram / W1, Eq. 13)
      + w_hf    * L_hf      (global high-pass moment, Eq. 14)
      + w_bright* L_bright  (bright-region high-pass moment, Eq. 15)
      + w_vessel* L_vessel  (perivascular contrast, Eq. 21)

with the weights (1.0, 0.5, 0.2, 0.5, 0.5, 0.2) used in the paper.  No
adversarial critic is used: the alignment-free statistics above are much more
stable than a GAN on unpaired batches of two.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .tophat import gaussian_blur, vessel_mask

__all__ = [
    "cycle_loss",
    "histogram_loss",
    "highfreq_stats_loss",
    "bright_highfreq_stats_loss",
    "perivascular_contrast_loss",
]


# --------------------------------------------------------------------------- #
# L_cycle  (Eq. 12)
# --------------------------------------------------------------------------- #
def cycle_loss(a_rec: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """``||G_BA(z_hat) - a||_1``: penalise content that cannot be mapped back."""
    return F.l1_loss(a_rec, a)


# --------------------------------------------------------------------------- #
# L_hist  (Eq. 13)
# --------------------------------------------------------------------------- #
def histogram_loss(fake: torch.Tensor, real: torch.Tensor,
                   max_samples: int = 131072) -> torch.Tensor:
    """L1 distance between the sorted-pixel curves of two intensity laws.

    For equal-length sorted vectors this is exactly the Wasserstein-1 distance
    between the two empirical distributions, i.e. an alignment-free tone and
    haze transfer target.  Sorting is done in fp32 because bf16 quantises the
    low-intensity tail; at high resolution the CDF is estimated from a strided
    subsample so that the sort does not dominate the step time.
    """
    with torch.autocast(device_type=fake.device.type, enabled=False):
        fake_flat = fake.float().flatten(1)
        real_flat = real.detach().float().flatten(1)
        stride = max(1, int(np.ceil(fake_flat.shape[1] / max(1, int(max_samples)))))
        fake_sorted = torch.sort(fake_flat[:, ::stride], dim=1).values
        real_sorted = torch.sort(real_flat[:, ::stride], dim=1).values
        return F.l1_loss(fake_sorted, real_sorted)


# --------------------------------------------------------------------------- #
# shared high-pass / bright-mask helpers
# --------------------------------------------------------------------------- #
def _odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def _high_pass(x: torch.Tensor, k: int) -> torch.Tensor:
    radius = k // 2
    x = x.float()
    blur = F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode="reflect"),
                        kernel_size=k, stride=1)
    return x - blur


def _bright_mask(x: torch.Tensor, sigma: float = 8.0, quantile: float = 0.98,
                 max_samples: int = 65536) -> torch.Tensor:
    """Indicator of the brightest diffuse region of an image (top ``1-q``)."""
    low = gaussian_blur(x.detach().float(), float(sigma))
    flat = low.flatten(1)
    stride = max(1, int(np.ceil(flat.shape[1] / max(1, int(max_samples)))))
    sample = flat[:, ::stride]
    k = max(1, int(round((1.0 - float(quantile)) * sample.shape[1])))
    threshold = torch.topk(sample, k=min(k, sample.shape[1]), dim=1).values[:, -1:]
    return low >= threshold.view(-1, 1, 1, 1)


def _masked_std(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(dtype=x.dtype)
    count = m.sum(dim=(1, 2, 3)).clamp_min(1.0)
    mean = (x * m).sum(dim=(1, 2, 3)) / count
    var = (((x - mean.view(-1, 1, 1, 1)) ** 2) * m).sum(dim=(1, 2, 3)) / count
    return var.clamp_min(1e-8).sqrt()


# --------------------------------------------------------------------------- #
# L_hf  (Eq. 14)
# --------------------------------------------------------------------------- #
def highfreq_stats_loss(fake: torch.Tensor, real: torch.Tensor,
                        scale: int = 5) -> torch.Tensor:
    """Match the high-pass standard deviation of ``fake`` to that of ``real``.

    The SDEdit rollout over-smooths (high-pass std ~0.011) while real NIR-II
    frames keep ~0.028.  A one-number moment match directly penalises the
    "blurrier than B" failure mode without a critic.
    """
    k = _odd(scale)
    with torch.autocast(device_type=fake.device.type, enabled=False):
        fake_std = _high_pass(fake, k).flatten(1).std(dim=1)
        real_std = _high_pass(real.detach(), k).flatten(1).std(dim=1)
        return (fake_std - real_std).abs().mean()


# --------------------------------------------------------------------------- #
# L_bright  (Eq. 15)
# --------------------------------------------------------------------------- #
def bright_highfreq_stats_loss(
    fake: torch.Tensor,
    real: torch.Tensor,
    a: torch.Tensor,
    scale: int = 5,
    sigma: float = 8.0,
    quantile: float = 0.98,
) -> torch.Tensor:
    """One-sided high-pass match inside the brightest diffuse regions.

    NIR-IIa frames carry strong speckle on large bright blobs while NIR-IIb
    frames are smooth there.  A global high-pass match can satisfy the overall
    std by copying that speckle into the hottest areas, which looks like a
    checkerboard after tone compression.  The masks are taken from the input
    ``a`` and from the real frame respectively and are detached, so no A/B pixel
    correspondence is assumed; only *excess* high-frequency energy is penalised.
    """
    k = _odd(scale)
    with torch.autocast(device_type=fake.device.type, enabled=False):
        fake_std = _masked_std(_high_pass(fake, k), _bright_mask(a, sigma, quantile))
        real_std = _masked_std(_high_pass(real.detach(), k),
                               _bright_mask(real.detach(), sigma, quantile))
        return F.relu(fake_std - real_std).mean()


# --------------------------------------------------------------------------- #
# L_vessel  (Eq. 21)
# --------------------------------------------------------------------------- #
def perivascular_contrast_loss(
    b_hat: torch.Tensor,
    a: torch.Tensor,
    scales: Sequence[int] = (7, 12, 20),
    quantile: float = 0.998,
    annulus_radius: int = 6,
    target: float = 0.78,
    eps: float = 0.15,
) -> torch.Tensor:
    """Require vessel cores to be brighter than their immediate annulus.

    The NIR-IIa frames have a bright scattering halo around every vessel, so the
    raw vessel/background contrast is low.  The vessel support is derived from a
    multi-scale top-hat of the *input* frame, which is valid for unpaired data
    because it assumes no A/B pixel correspondence.  The contrast

        c = (mu_V - mu_Ann) / (|mu_V| + |mu_Ann| + eps)

    is penalised with a one-sided ReLU when it falls below ``target``; a small
    ring rather than the whole background specifically targets the perivascular
    haze.
    """
    with torch.autocast(device_type=b_hat.device.type, enabled=False):
        image = b_hat.float()
        mask = vessel_mask(a.float(), scales=scales, quantile=quantile).float()
        radius = max(1, int(annulus_radius))
        kernel = 2 * radius + 1
        dilated = F.max_pool2d(mask, kernel, stride=1, padding=radius)
        annulus = (dilated - mask).clamp_min_(0.0)
        vessel_count = mask.sum(dim=(1, 2, 3))
        annulus_count = annulus.sum(dim=(1, 2, 3))
        valid = (vessel_count > 0) & (annulus_count > 0)
        vessel_mean = (image * mask).sum(dim=(1, 2, 3)) / vessel_count.clamp_min(1.0)
        annulus_mean = (image * annulus).sum(dim=(1, 2, 3)) / annulus_count.clamp_min(1.0)
        contrast = (vessel_mean - annulus_mean) / (
            vessel_mean.abs() + annulus_mean.abs() + float(eps)
        )
        loss = F.relu(float(target) - contrast) * valid.to(contrast.dtype)
        return loss.sum() / valid.sum().clamp_min(1)
