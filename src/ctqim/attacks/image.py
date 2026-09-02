"""Small, deterministic PIL attack library for RGB watermark evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageFilter


_KINDS = {"identity", "jpeg", "resize", "gaussian_blur", "gaussian_noise", "center_crop"}


@dataclass(frozen=True)
class ImageAttack:
    name: str
    kind: str
    value: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("attack name must be nonempty")
        if self.kind not in _KINDS:
            raise ValueError(f"unsupported attack kind: {self.kind}")
        if self.kind == "identity":
            if self.value is not None:
                raise ValueError("identity attack must not define a value")
            return
        if self.value is None or not np.isfinite(float(self.value)):
            raise ValueError(f"{self.kind} attack requires a finite value")
        value = float(self.value)
        if self.kind == "jpeg" and not 1 <= value <= 100:
            raise ValueError("JPEG quality must be in [1,100]")
        if self.kind in {"resize", "center_crop"} and not 0 < value <= 1:
            raise ValueError(f"{self.kind} fraction must be in (0,1]")
        if self.kind in {"gaussian_blur", "gaussian_noise"} and value < 0:
            raise ValueError(f"{self.kind} strength must be nonnegative")


def parse_attacks(configs: Sequence[Mapping[str, Any]]) -> list[ImageAttack]:
    attacks = [
        ImageAttack(
            name=str(config["name"]),
            kind=str(config["kind"]),
            value=None if "value" not in config else float(config["value"]),
        )
        for config in configs
    ]
    names = [attack.name for attack in attacks]
    if len(set(names)) != len(names):
        raise ValueError("attack names must be unique")
    if sum(attack.kind == "identity" for attack in attacks) != 1:
        raise ValueError("the attack suite must contain exactly one identity attack")
    return attacks


def apply_image_attack(image: Image.Image, attack: ImageAttack, *, seed: int) -> Image.Image:
    """Apply one attack and return an RGB image at the original resolution.

    Resize and crop fractions refer to retained side length.  Gaussian-noise
    values are standard deviations in normalized RGB [0,1].
    """
    source = image.convert("RGB")
    width, height = source.size
    value = None if attack.value is None else float(attack.value)

    if attack.kind == "identity":
        return source.copy()
    if attack.kind == "jpeg":
        buffer = BytesIO()
        source.save(buffer, format="JPEG", quality=int(round(value)))
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()
    if attack.kind == "resize":
        reduced = source.resize(
            (max(1, int(round(width * value))), max(1, int(round(height * value)))),
            resample=Image.Resampling.BICUBIC,
        )
        return reduced.resize((width, height), resample=Image.Resampling.BICUBIC)
    if attack.kind == "gaussian_blur":
        return source.filter(ImageFilter.GaussianBlur(radius=value))
    if attack.kind == "gaussian_noise":
        array = np.asarray(source, dtype=np.float32) / 255.0
        noise = np.random.default_rng(int(seed)).normal(0.0, value, size=array.shape)
        attacked = np.clip(array + noise, 0.0, 1.0)
        return Image.fromarray(np.rint(attacked * 255.0).astype(np.uint8))
    if attack.kind == "center_crop":
        crop_width = max(1, int(round(width * value)))
        crop_height = max(1, int(round(height * value)))
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        cropped = source.crop((left, top, left + crop_width, top + crop_height))
        return cropped.resize((width, height), resample=Image.Resampling.BICUBIC)
    raise AssertionError(f"validated attack kind was not dispatched: {attack.kind}")


def apply_attack_batch(
    images: Sequence[Image.Image],
    attack: ImageAttack,
    *,
    seeds: Sequence[int],
) -> list[Image.Image]:
    if len(images) != len(seeds):
        raise ValueError("image and attack-seed counts differ")
    return [
        apply_image_attack(image, attack, seed=int(seed))
        for image, seed in zip(images, seeds, strict=True)
    ]
