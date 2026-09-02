"""Ridge-whitened linear direct readers and a low-dimensional carrier search.

This module deliberately restricts the first experiment to an L0 reader:
pooled VAE-latent features followed by a linear map.  It is not a substitute
for a nonlinear conditional-expectation model; it is the cleanest falsifiable
baseline for the 'simple reader' research goal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearModeDecoder:
    """A feature-standardized linear predictor for Gaussian carrier projections."""

    carriers: np.ndarray  # [latent_dim, r], column-orthonormal for learned modes
    feature_mean: np.ndarray  # [feature_dim]
    feature_scale: np.ndarray  # [feature_dim]
    weights: np.ndarray  # [feature_dim, r]
    method: str
    ridge: float
    eigenvalues: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        normalized = (np.asarray(features, dtype=np.float64) - self.feature_mean) / self.feature_scale
        return normalized @ self.weights

    def source_projections(self, flat_latents: np.ndarray) -> np.ndarray:
        return np.asarray(flat_latents, dtype=np.float64) @ self.carriers

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            carriers=self.carriers,
            feature_mean=self.feature_mean,
            feature_scale=self.feature_scale,
            weights=self.weights,
            method=np.asarray(self.method),
            ridge=np.asarray(self.ridge),
            eigenvalues=self.eigenvalues,
        )


def _standardize(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=np.float64)
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (features - mean) / scale, mean, scale


def _fit_linear_targets(
    source_targets: np.ndarray,
    features: np.ndarray,
    carriers: np.ndarray,
    *,
    ridge: float,
    method: str,
    eigenvalues: np.ndarray,
) -> LinearModeDecoder:
    normalized, mean, scale = _standardize(features)
    weights = _ridge_linear_weights(normalized, source_targets, ridge=ridge)
    return LinearModeDecoder(
        carriers=np.asarray(carriers, dtype=np.float64),
        feature_mean=mean,
        feature_scale=scale,
        weights=weights,
        method=method,
        ridge=float(ridge),
        eigenvalues=np.asarray(eigenvalues, dtype=np.float64),
    )


def _ridge_linear_weights(features: np.ndarray, targets: np.ndarray, *, ridge: float) -> np.ndarray:
    """Solve ridge regression without materializing an unnecessary huge covariance.

    The primal form is used when the feature dimension is no larger than the
    sample count. For full SD1.5 VAE latents (16,384 features, 200 samples),
    the equivalent dual form uses an ``n x n`` Gram matrix:

        W = X^T (X X^T + n λ I)^-1 A.

    Inference remains one ordinary feature dot product with the returned
    ``[feature_dim, num_modes]`` weight matrix; no kernel support set is used.
    """
    n, feature_dim = features.shape
    if ridge <= 0.0:
        raise ValueError("ridge must be positive")
    if feature_dim <= n:
        covariance_yy = (features.T @ features) / n
        covariance_yy += ridge * np.eye(feature_dim)
        covariance_ya = (features.T @ targets) / n
        return np.linalg.solve(covariance_yy, covariance_ya)
    gram = features @ features.T
    gram += (n * ridge) * np.eye(n)
    return features.T @ np.linalg.solve(gram, targets)


def fit_fixed_carriers(
    flat_latents: np.ndarray,
    features: np.ndarray,
    carriers: np.ndarray,
    *,
    ridge: float,
    method: str,
) -> LinearModeDecoder:
    """Fit direct linear readers for a preselected carrier matrix."""
    carriers = np.asarray(carriers, dtype=np.float64)
    targets = np.asarray(flat_latents, dtype=np.float64) @ carriers
    return _fit_linear_targets(
        targets,
        features,
        carriers,
        ridge=ridge,
        method=method,
        eigenvalues=np.full(carriers.shape[1], np.nan),
    )


def fit_observable_modes(
    flat_latents: np.ndarray,
    features: np.ndarray,
    carrier_pool: np.ndarray,
    *,
    num_modes: int,
    ridge: float,
) -> LinearModeDecoder:
    """Select top linear observable directions inside an orthonormal pool.

    Source coordinates are ``a = z^T U_pool``.  Since ``U_pool`` is
    orthonormal and source ``z`` is Gaussian, its population covariance is
    identity.  The selected directions are the top eigenvectors of

        C_aY (C_YY + ridge I)^-1 C_Ya,

    which is the restricted, ridge-whitened CCA/PIC relaxation.  The returned
    carrier columns remain orthonormal because both the pool and eigenvectors
    are orthonormal.
    """
    carrier_pool = np.asarray(carrier_pool, dtype=np.float64)
    if num_modes <= 0 or num_modes > carrier_pool.shape[1]:
        raise ValueError("num_modes must not exceed the carrier pool size")

    normalized, mean, scale = _standardize(features)
    flat_latents = np.asarray(flat_latents, dtype=np.float64)
    source_pool = flat_latents @ carrier_pool
    n = normalized.shape[0]
    covariance_ay = (source_pool.T @ normalized) / n
    # The ridge map from direct feature space back to every source-pool
    # coordinate. This dual-safe helper avoids a 16,384 x 16,384 covariance
    # when feature_pool_size=64.
    pool_reader_weights = _ridge_linear_weights(normalized, source_pool, ridge=ridge)
    observable_matrix = covariance_ay @ pool_reader_weights
    eigenvalues, eigenvectors = np.linalg.eigh(observable_matrix)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    source_weights = eigenvectors[:, order[:num_modes]]
    carriers = carrier_pool @ source_weights
    targets = source_pool @ source_weights
    weights = _ridge_linear_weights(normalized, targets, ridge=ridge)
    return LinearModeDecoder(
        carriers=carriers,
        feature_mean=mean,
        feature_scale=scale,
        weights=weights,
        method="ridge_whitened_observable_pool",
        ridge=float(ridge),
        eigenvalues=eigenvalues[:num_modes],
    )
