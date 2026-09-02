"""Closed-form CDF transport for Gaussian latent watermark symbols.

The writer maps each selected standard-normal projection into a prescribed
equal-probability quantile cell.  Binary cells are the negative and positive
halves of a standard normal.  With uniformly random symbols, the mixture is
again exactly standard normal along every orthogonal carrier.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch


def _flatten(latents: torch.Tensor) -> torch.Tensor:
    if latents.ndim < 2:
        raise ValueError(f"expected batch plus latent dimensions, got {latents.shape}")
    return latents.reshape(latents.shape[0], -1)


def make_random_orthonormal_carriers(
    latent_dim: int,
    count: int,
    seed: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a deterministic dense orthonormal matrix of shape ``[d, count]``."""
    if count <= 0 or count > latent_dim:
        raise ValueError(f"carrier count must be in [1, {latent_dim}], got {count}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn((latent_dim, count), generator=generator, dtype=dtype)
    q, r = torch.linalg.qr(matrix, mode="reduced")
    # Fix arbitrary QR signs so the same seed is stable across repeated calls.
    signs = torch.where(torch.diagonal(r) >= 0, 1.0, -1.0).to(dtype=dtype)
    return q * signs.unsqueeze(0)


def make_coordinate_carriers(
    latent_dim: int,
    count: int,
    *,
    offset: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create an evenly spread coordinate basis baseline, shape ``[d, count]``."""
    if count <= 0 or count > latent_dim:
        raise ValueError(f"carrier count must be in [1, {latent_dim}], got {count}")
    indices = torch.linspace(offset, latent_dim - 1, count, dtype=torch.long)
    indices = torch.unique(indices, sorted=True)
    if len(indices) != count:
        raise RuntimeError("coordinate carrier indices unexpectedly collided")
    carriers = torch.zeros((latent_dim, count), dtype=dtype)
    carriers[indices, torch.arange(count)] = 1.0
    return carriers


def make_low_frequency_dct_carriers(
    channels: int,
    height: int,
    width: int,
    max_frequency: int,
    *,
    include_dc: bool = True,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return channel-wise low-frequency 2-D DCT-II carrier columns.

    The returned matrix has shape ``[channels*height*width, count]``. Each
    column occupies one latent channel and one spatial DCT frequency pair, so
    all columns are orthonormal up to floating-point precision. This is a
    deliberately small carrier family for testing directions a VAE round trip
    may preserve without introducing a high-capacity neural reader.
    """
    if channels <= 0 or height <= 0 or width <= 0:
        raise ValueError("channels, height, and width must be positive")
    if max_frequency <= 0 or max_frequency > min(height, width):
        raise ValueError("max_frequency must be in [1, min(height, width)]")

    def dct_basis(length: int) -> torch.Tensor:
        positions = torch.arange(length, dtype=dtype).unsqueeze(0)
        frequencies = torch.arange(max_frequency, dtype=dtype).unsqueeze(1)
        basis = torch.cos(torch.pi * (positions + 0.5) * frequencies / float(length))
        scale = torch.full((max_frequency,), (2.0 / float(length)) ** 0.5, dtype=dtype)
        scale[0] = (1.0 / float(length)) ** 0.5
        return basis * scale.unsqueeze(1)

    basis_h = dct_basis(height)
    basis_w = dct_basis(width)
    columns: list[torch.Tensor] = []
    for channel in range(channels):
        for frequency_h in range(max_frequency):
            for frequency_w in range(max_frequency):
                if not include_dc and frequency_h == 0 and frequency_w == 0:
                    continue
                column = torch.zeros((channels, height, width), dtype=dtype)
                column[channel] = torch.outer(basis_h[frequency_h], basis_w[frequency_w])
                columns.append(column.reshape(-1))
    if not columns:
        raise ValueError("requested DCT carrier family is empty")
    return torch.stack(columns, dim=1)


def low_frequency_dct_labels(
    channels: int,
    max_frequency: int,
    *,
    include_dc: bool = True,
) -> list[dict[str, int]]:
    """Describe columns returned by :func:`make_low_frequency_dct_carriers`."""
    labels: list[dict[str, int]] = []
    for channel in range(channels):
        for frequency_h in range(max_frequency):
            for frequency_w in range(max_frequency):
                if not include_dc and frequency_h == 0 and frequency_w == 0:
                    continue
                labels.append({"channel": channel, "frequency_h": frequency_h, "frequency_w": frequency_w})
    return labels


def project_latents(latents: torch.Tensor, carriers: torch.Tensor) -> torch.Tensor:
    """Project a batch of latents onto carrier columns.

    ``latents`` has shape ``[B, C, H, W]`` for SD1.5 and ``carriers`` has
    shape ``[C*H*W, r]``.  The output has shape ``[B, r]``.
    """
    flat = _flatten(latents).to(dtype=torch.float32)
    carriers = carriers.to(device=flat.device, dtype=flat.dtype)
    if flat.shape[1] != carriers.shape[0]:
        raise ValueError(f"latent dim {flat.shape[1]} does not match carriers {carriers.shape}")
    return flat @ carriers


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _normal_icdf(probability: torch.Tensor) -> torch.Tensor:
    return math.sqrt(2.0) * torch.erfinv(2.0 * probability - 1.0)


def binary_quantile_transport(
    latents: torch.Tensor,
    carriers: torch.Tensor,
    symbols: torch.Tensor | Sequence[Sequence[int]] | Sequence[int],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Write binary symbols using a closed-form Gaussian quantile transport.

    Parameters
    ----------
    latents:
        Batch of standard-normal source latents, shape ``[B, ...]``.
    carriers:
        Orthonormal carrier columns, shape ``[d, r]``.
    symbols:
        Values in ``{-1, +1}``, shape ``[B, r]`` or ``[r]``.  ``+1`` selects
        the positive normal half and ``-1`` the negative half.

    Returns
    -------
    A tensor with the same shape/dtype/device as ``latents``.  Its selected
    projection signs equal ``symbols`` up to numerical precision.
    """
    source_dtype = latents.dtype
    source_shape = latents.shape
    flat = _flatten(latents).to(dtype=torch.float32)
    carrier_matrix = carriers.to(device=flat.device, dtype=flat.dtype)
    if flat.shape[1] != carrier_matrix.shape[0]:
        raise ValueError("carrier dimension and latent dimension differ")

    symbol_tensor = torch.as_tensor(symbols, device=flat.device, dtype=torch.float32)
    if symbol_tensor.ndim == 1:
        symbol_tensor = symbol_tensor.unsqueeze(0).expand(flat.shape[0], -1)
    if symbol_tensor.shape != (flat.shape[0], carrier_matrix.shape[1]):
        raise ValueError(
            "symbols must have shape [r] or [batch, r], "
            f"got {tuple(symbol_tensor.shape)} for batch={flat.shape[0]}, r={carrier_matrix.shape[1]}"
        )
    if not torch.all((symbol_tensor == -1) | (symbol_tensor == 1)):
        raise ValueError("binary symbols must be -1 or +1")

    current = flat @ carrier_matrix
    uniform = _normal_cdf(current)
    positive = (symbol_tensor > 0).to(dtype=flat.dtype)
    target_uniform = (uniform + positive) * 0.5
    target_uniform = target_uniform.clamp(min=eps, max=1.0 - eps)
    target = _normal_icdf(target_uniform)

    displacement = (target - current) @ carrier_matrix.T
    return (flat + displacement).reshape(source_shape).to(dtype=source_dtype)


def decode_binary_source_symbols(latents: torch.Tensor, carriers: torch.Tensor) -> torch.Tensor:
    """Read the source-side signs after binary transport; returns ``{-1,+1}``."""
    projection = project_latents(latents, carriers)
    return torch.where(projection >= 0, torch.ones_like(projection), -torch.ones_like(projection))
