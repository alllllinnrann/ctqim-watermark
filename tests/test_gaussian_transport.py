"""CPU unit tests for the closed-form Gaussian writer."""

from __future__ import annotations

import unittest

import torch

from ctqim.injection.gaussian_transport import (
    binary_quantile_transport,
    decode_binary_source_symbols,
    low_frequency_dct_labels,
    make_low_frequency_dct_carriers,
    make_random_orthonormal_carriers,
    project_latents,
)


class GaussianTransportTests(unittest.TestCase):
    def test_carriers_are_orthonormal(self) -> None:
        carriers = make_random_orthonormal_carriers(128, 8, seed=17)
        gram = carriers.T @ carriers
        self.assertTrue(torch.allclose(gram, torch.eye(8), atol=1e-5))

    def test_binary_writer_forces_requested_signs(self) -> None:
        torch.manual_seed(3)
        latents = torch.randn((5, 2, 4, 4))
        carriers = make_random_orthonormal_carriers(32, 3, seed=9)
        symbols = torch.tensor([[1, -1, 1], [-1, -1, 1], [1, 1, -1], [-1, 1, 1], [1, -1, -1]])
        written = binary_quantile_transport(latents, carriers, symbols)
        decoded = decode_binary_source_symbols(written, carriers)
        self.assertTrue(torch.equal(decoded.to(torch.int64), symbols.to(torch.int64)))

    def test_orthogonal_component_is_unchanged(self) -> None:
        torch.manual_seed(11)
        latents = torch.randn((3, 2, 4, 4))
        carriers = make_random_orthonormal_carriers(32, 4, seed=27)
        symbols = torch.tensor([1, -1, 1, -1])
        written = binary_quantile_transport(latents, carriers, symbols)
        original = latents.flatten(start_dim=1)
        updated = written.flatten(start_dim=1)
        original_perp = original - project_latents(latents, carriers) @ carriers.T
        updated_perp = updated - project_latents(written, carriers) @ carriers.T
        self.assertTrue(torch.allclose(original_perp, updated_perp, atol=2e-5))

    def test_low_frequency_dct_carriers_are_orthonormal(self) -> None:
        carriers = make_low_frequency_dct_carriers(2, 8, 8, max_frequency=3)
        gram = carriers.T @ carriers
        self.assertTrue(torch.allclose(gram, torch.eye(18), atol=1e-6, rtol=1e-6))
        self.assertEqual(len(low_frequency_dct_labels(2, 3)), 18)


if __name__ == "__main__":
    unittest.main()
