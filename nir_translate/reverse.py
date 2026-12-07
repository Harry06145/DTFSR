"""Reverse generator ``G_BA`` helpers."""
from __future__ import annotations

import torch
import torch.nn as nn


def apply_reverse(reverse: nn.Module, b_hat: torch.Tensor, residual: bool = True) -> torch.Tensor:
    """Run the reverse generator ``G_BA`` and (optionally) apply a residual.

    ``G_BA`` maps the translated frame back to the NIR-IIa window.  Its output
    convolution is zero-initialised, so with ``residual=True`` the reconstruction
    starts as the identity and the cycle term is exactly zero at initialisation.
    """
    out = reverse(b_hat)
    if residual:
        return (b_hat + torch.tanh(out)).clamp(-1.0, 1.0)
    return out.clamp(-1.0, 1.0)
