"""Small, deterministic features for direct VAE-latent readout."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pooled_latent_features(latents: torch.Tensor, pool_size: int) -> torch.Tensor:
    """Average-pool a VAE latent and flatten it to a low-dimensional L0 feature.

    SD1.5 VAE latent: ``[B, 4, 64, 64]``
    With ``pool_size=8``: ``[B, 4, 8, 8] -> [B, 256]``.
    """
    if latents.ndim != 4:
        raise ValueError(f"expected [B,C,H,W] latent, got {tuple(latents.shape)}")
    pooled = F.adaptive_avg_pool2d(latents.float(), (pool_size, pool_size))
    return pooled.flatten(start_dim=1)

