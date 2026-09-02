"""CPU tests for deterministic RGB robustness attacks."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from ctqim.attacks import ImageAttack, apply_attack_batch, apply_image_attack, parse_attacks


def _gradient(size: int = 32) -> Image.Image:
    axis = np.arange(size, dtype=np.uint8)
    first, second = np.meshgrid(axis, axis, indexing="ij")
    array = np.stack((first, second, np.full((size, size), 127, dtype=np.uint8)), axis=-1)
    return Image.fromarray(array)


class ImageAttackTests(unittest.TestCase):
    def test_every_attack_preserves_rgb_size(self) -> None:
        source = _gradient()
        attacks = [
            ImageAttack("identity", "identity"),
            ImageAttack("jpeg_70", "jpeg", 70),
            ImageAttack("resize_0p7", "resize", 0.7),
            ImageAttack("blur_1", "gaussian_blur", 1.0),
            ImageAttack("noise", "gaussian_noise", 4.0 / 255.0),
            ImageAttack("crop_0p8", "center_crop", 0.8),
        ]
        for attack in attacks:
            with self.subTest(attack=attack.name):
                result = apply_image_attack(source, attack, seed=13)
                self.assertEqual(result.mode, "RGB")
                self.assertEqual(result.size, source.size)

    def test_noise_is_seed_deterministic(self) -> None:
        source = _gradient()
        attack = ImageAttack("noise", "gaussian_noise", 8.0 / 255.0)
        first = np.asarray(apply_image_attack(source, attack, seed=9))
        second = np.asarray(apply_image_attack(source, attack, seed=9))
        different = np.asarray(apply_image_attack(source, attack, seed=10))
        self.assertTrue(np.array_equal(first, second))
        self.assertFalse(np.array_equal(first, different))

    def test_batch_requires_one_seed_per_image(self) -> None:
        with self.assertRaisesRegex(ValueError, "counts differ"):
            apply_attack_batch([_gradient(), _gradient()], ImageAttack("identity", "identity"), seeds=[1])

    def test_suite_requires_unique_names_and_one_identity(self) -> None:
        parsed = parse_attacks(
            [
                {"name": "identity", "kind": "identity"},
                {"name": "jpeg_90", "kind": "jpeg", "value": 90},
            ]
        )
        self.assertEqual([attack.name for attack in parsed], ["identity", "jpeg_90"])
        with self.assertRaisesRegex(ValueError, "exactly one identity"):
            parse_attacks([{"name": "jpeg_90", "kind": "jpeg", "value": 90}])


if __name__ == "__main__":
    unittest.main()
