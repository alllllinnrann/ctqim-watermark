"""Host-informed scalar QIM along orthogonal terminal-latent carriers."""

from __future__ import annotations

from typing import Sequence

import torch

from .gaussian_transport import project_latents


def _vector(value: torch.Tensor | Sequence[float] | float, *, count: int, device: torch.device) -> torch.Tensor:
    vector = torch.as_tensor(value, dtype=torch.float32, device=device)
    if vector.ndim == 0:
        vector = vector.repeat(count)
    if vector.ndim != 1 or vector.shape[0] != count:
        raise ValueError(f"expected scalar or vector of length {count}, got {tuple(vector.shape)}")
    if torch.any(vector <= 0):
        raise ValueError("QIM steps must be positive")
    return vector


def _symbols(
    symbols: torch.Tensor | Sequence[Sequence[int]] | Sequence[int],
    *,
    batch: int,
    count: int,
    device: torch.device,
) -> torch.Tensor:
    values = torch.as_tensor(symbols, dtype=torch.float32, device=device)
    if values.ndim == 1:
        values = values.unsqueeze(0).expand(batch, -1)
    if values.shape != (batch, count):
        raise ValueError(f"expected symbols [{batch},{count}], got {tuple(values.shape)}")
    if not torch.all((values == -1) | (values == 1)):
        raise ValueError("QIM symbols must be -1 or +1")
    return values


def _nearest_lattice(value: torch.Tensor, shift: torch.Tensor, steps: torch.Tensor, dither: torch.Tensor) -> torch.Tensor:
    return torch.round((value - dither - shift) / steps) * steps + dither + shift


def qim_transport(
    latents: torch.Tensor,
    carriers: torch.Tensor,
    symbols: torch.Tensor | Sequence[Sequence[int]] | Sequence[int],
    *,
    steps: torch.Tensor | Sequence[float] | float,
    dither: torch.Tensor | Sequence[float] | float = 0.0,
) -> torch.Tensor:
    """Write QIM bits with bounded, host-informed carrier displacements.

    ``-1`` uses the lattice ``d + Delta Z`` and ``+1`` uses
    ``d + Delta/2 + Delta Z``. Each scalar move is at most ``Delta/2`` in
    magnitude.
    """
    source_dtype = latents.dtype
    source_shape = latents.shape
    if latents.ndim < 2:
        raise ValueError(f"expected batch plus latent dimensions, got {tuple(latents.shape)}")
    flat = latents.reshape(latents.shape[0], -1).to(dtype=torch.float32)
    carrier_matrix = carriers.to(device=flat.device, dtype=flat.dtype)
    if flat.shape[1] != carrier_matrix.shape[0]:
        raise ValueError("carrier dimension and latent dimension differ")
    count = carrier_matrix.shape[1]
    step_vector = _vector(steps, count=count, device=flat.device)
    dither_vector = torch.as_tensor(dither, dtype=torch.float32, device=flat.device)
    if dither_vector.ndim == 0:
        dither_vector = dither_vector.repeat(count)
    if dither_vector.shape != (count,):
        raise ValueError("dither must be scalar or have one entry per carrier")
    bit_values = _symbols(symbols, batch=flat.shape[0], count=count, device=flat.device)

    current = flat @ carrier_matrix
    shifts = torch.where(bit_values > 0, 0.5 * step_vector, torch.zeros_like(bit_values))
    target = _nearest_lattice(current, shifts, step_vector, dither_vector)
    written = flat + (target - current) @ carrier_matrix.T
    return written.reshape(source_shape).to(dtype=source_dtype)


def qim_decode_symbols(
    projections: torch.Tensor,
    *,
    steps: torch.Tensor | Sequence[float] | float,
    dither: torch.Tensor | Sequence[float] | float = 0.0,
) -> torch.Tensor:
    """Decode QIM lattice cosets from ``[B,r]`` source/estimated projections."""
    values = projections.to(dtype=torch.float32)
    if values.ndim != 2:
        raise ValueError("projections must have shape [batch, carriers]")
    count = values.shape[1]
    step_vector = _vector(steps, count=count, device=values.device)
    dither_vector = torch.as_tensor(dither, dtype=torch.float32, device=values.device)
    if dither_vector.ndim == 0:
        dither_vector = dither_vector.repeat(count)
    negative = _nearest_lattice(values, torch.zeros_like(step_vector), step_vector, dither_vector)
    positive = _nearest_lattice(values, 0.5 * step_vector, step_vector, dither_vector)
    negative_distance = torch.abs(values - negative)
    positive_distance = torch.abs(values - positive)
    return torch.where(positive_distance <= negative_distance, torch.ones_like(values), -torch.ones_like(values))


def qim_soft_scores(
    projections: torch.Tensor,
    *,
    steps: torch.Tensor | Sequence[float] | float,
    dither: torch.Tensor | Sequence[float] | float = 0.0,
) -> torch.Tensor:
    """Positive score means the +1 QIM lattice is closer than the -1 lattice."""
    values = projections.to(dtype=torch.float32)
    count = values.shape[1]
    step_vector = _vector(steps, count=count, device=values.device)
    dither_vector = torch.as_tensor(dither, dtype=torch.float32, device=values.device)
    if dither_vector.ndim == 0:
        dither_vector = dither_vector.repeat(count)
    negative = _nearest_lattice(values, torch.zeros_like(step_vector), step_vector, dither_vector)
    positive = _nearest_lattice(values, 0.5 * step_vector, step_vector, dither_vector)
    return (torch.abs(values - negative) - torch.abs(values - positive)) / step_vector


def source_qim_symbols(
    latents: torch.Tensor,
    carriers: torch.Tensor,
    *,
    steps: torch.Tensor | Sequence[float] | float,
    dither: torch.Tensor | Sequence[float] | float = 0.0,
) -> torch.Tensor:
    """Convenience source decoder for a terminal latent tensor."""
    return qim_decode_symbols(project_latents(latents, carriers), steps=steps, dither=dither)
