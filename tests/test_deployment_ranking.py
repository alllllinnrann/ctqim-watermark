"""CPU checks for deployment-consistent carrier selection."""

import unittest

import numpy as np

from ctqim.experiments.deployment_ranking import (
    deployment_error,
    identity_coordinates,
    rank_deployment,
)


class DeploymentRankingTests(unittest.TestCase):
    def test_drift_and_bias_retained(self):
        a = np.arange(20, dtype=float).reshape(10, 2)
        np.testing.assert_array_equal(
            deployment_error(a, a + 3, np.ones(2), np.zeros(2)),
            np.full_like(a, 3),
        )
        np.testing.assert_allclose(
            deployment_error(a, 2 * a + 3, np.ones(2), np.zeros(2)), a + 3
        )

    def test_excluded_attack_cannot_change_ranking(self):
        rng = np.random.default_rng(19)
        a = rng.normal(size=(30, 8))
        obs = {'identity': a + .1 * rng.normal(size=a.shape), 'heldout': 100 * a}
        args = (np.ones(8), np.zeros(8), np.ones(8), ['identity'], 4)
        x, c = rank_deployment(a, obs, *args)
        obs['heldout'][:] = np.nan
        y, d = rank_deployment(a, obs, *args)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(c, d)

    def test_coordinates_match_existing_reader(self):
        projection = np.arange(15, dtype=np.float32).reshape(5, 3)
        alpha = np.array([.5, -2., 3.])
        beta = np.array([1., 2., -1.])
        expected = (projection.astype(np.float64) - beta.reshape(1, -1)) / alpha.reshape(1, -1)
        np.testing.assert_array_equal(
            identity_coordinates(projection, alpha.reshape(1, -1), beta.reshape(1, -1)),
            expected,
        )

    def test_ranking_retains_squared_bias(self):
        source = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
        observed = {'identity': source, 'attack': source + [1., 2., 3.]}
        selected, costs = rank_deployment(
            source, observed, np.ones(3), np.zeros(3), np.array([4., 2., 1.]),
            ['identity', 'attack'], count=2,
        )
        np.testing.assert_allclose(costs, [4., 8., 9.])
        np.testing.assert_array_equal(selected, [0, 1])


if __name__ == '__main__':
    unittest.main()
