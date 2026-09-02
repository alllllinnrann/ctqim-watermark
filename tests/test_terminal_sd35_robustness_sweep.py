import numpy as np

from ctqim.experiments.terminal_sd35_robustness_sweep import _fit_projection, _project_dct
from ctqim.injection.gaussian_transport import make_low_frequency_dct_carriers


def test_fast_dct_projection_matches_dense_pool() -> None:
    rng = np.random.default_rng(7)
    latent = rng.normal(size=(3, 2, 6, 5)).astype(np.float32)
    pool = make_low_frequency_dct_carriers(2, 6, 5, 3, include_dc=True).numpy()
    dense = latent.reshape(3, -1).astype(np.float64) @ pool.astype(np.float64)
    fast = _project_dct(latent, 3, True)
    np.testing.assert_allclose(fast, dense, rtol=2e-6, atol=2e-6)


def test_projection_fit_recovers_affine_map() -> None:
    rng = np.random.default_rng(11)
    source = rng.normal(size=(40, 5))
    alpha = np.asarray([0.7, 0.9, 1.1, 1.3, 1.5])
    beta = np.asarray([-0.2, -0.1, 0.0, 0.1, 0.2])
    fit = _fit_projection(source, source * alpha + beta)
    np.testing.assert_allclose(fit["alpha"], alpha, atol=1e-12)
    np.testing.assert_allclose(fit["beta"], beta, atol=1e-12)
    np.testing.assert_allclose(fit["residual_std"], 0.0, atol=1e-12)


if __name__ == "__main__":
    test_fast_dct_projection_matches_dense_pool()
    test_projection_fit_recovers_affine_map()
    print("NUMERIC_TESTS_OK")
