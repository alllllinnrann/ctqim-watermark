"""CPU invariants for the terminal-latent QIM writer/reader."""

from __future__ import annotations

import unittest

import torch

from ctqim.injection.gaussian_transport import make_random_orthonormal_carriers, project_latents
from ctqim.injection.qim import qim_decode_symbols, qim_soft_scores, qim_transport, source_qim_symbols


class QIMTests(unittest.TestCase):
    def test_source_round_trip_and_bounded_per_carrier_displacement(self) -> None:
        torch.manual_seed(3)
        latents = torch.randn(7, 2, 3, 4)
        carriers = make_random_orthonormal_carriers(24, 3, seed=9)
        symbols = torch.tensor(
            [[-1, 1, -1], [1, 1, -1], [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, -1, -1], [1, 1, 1]],
            dtype=torch.int8,
        )
        steps = torch.tensor([0.4, 0.7, 1.1])

        written = qim_transport(latents, carriers, symbols, steps=steps)
        decoded = source_qim_symbols(written, carriers, steps=steps)
        self.assertTrue(torch.equal(decoded.to(torch.int8), symbols))

        before = project_latents(latents, carriers)
        after = project_latents(written, carriers)
        self.assertTrue(torch.all(torch.abs(after - before) <= 0.5 * steps + 1e-5))
        scores = qim_soft_scores(after, steps=steps)
        self.assertTrue(torch.equal(qim_decode_symbols(after, steps=steps).to(torch.int8), symbols))
        self.assertTrue(torch.equal(torch.where(scores >= 0, 1, -1).to(torch.int8), symbols))


if __name__ == "__main__":
    unittest.main()
