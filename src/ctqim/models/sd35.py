"""Frozen local SD3.5 generation and one-VAE observation interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from ctqim.features import pooled_latent_features
from .sd15 import make_initial_latents


def _pil_to_tensor(images: Sequence[Image.Image]) -> torch.Tensor:
    arrays = [np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0 for image in images]
    return torch.from_numpy(np.stack(arrays, axis=0)).permute(0, 3, 1, 2)


def _tensor_to_pil(images: torch.Tensor) -> list[Image.Image]:
    arrays = (
        images.detach().float().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0
    ).round().astype(np.uint8)
    return [Image.fromarray(array, mode="RGB") for array in arrays]


@dataclass
class SD35Runtime:
    """A frozen SD3.5 Medium sampler with terminal-latent I/O."""

    pipeline: object
    device: torch.device
    dtype: torch.dtype
    resolution: int
    steps: int
    guidance_scale: float
    feature_pool_size: int

    @classmethod
    def load(
        cls,
        *,
        model_path: str | Path,
        device: str,
        dtype: str,
        resolution: int,
        steps: int,
        guidance_scale: float,
        feature_pool_size: int,
        use_fp16_variant: bool = True,
    ) -> "SD35Runtime":
        from diffusers import StableDiffusion3Pipeline

        torch_dtype = torch.float16 if dtype == "float16" else torch.float32
        kwargs = {
            "torch_dtype": torch_dtype,
            "local_files_only": True,
        }
        if use_fp16_variant:
            kwargs["variant"] = "fp16"
        try:
            pipeline = StableDiffusion3Pipeline.from_pretrained(str(model_path), **kwargs)
        except (OSError, ValueError):
            kwargs.pop("variant", None)
            pipeline = StableDiffusion3Pipeline.from_pretrained(str(model_path), **kwargs)
        pipeline.set_progress_bar_config(disable=True)
        runtime_device = torch.device(device)
        pipeline.to(runtime_device)
        return cls(
            pipeline=pipeline,
            device=runtime_device,
            dtype=torch_dtype,
            resolution=int(resolution),
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            feature_pool_size=int(feature_pool_size),
        )

    @torch.inference_mode()
    def generate(
        self, prompts: Sequence[str], source_latents: torch.Tensor
    ) -> tuple[list[Image.Image], torch.Tensor]:
        result = self.pipeline(
            prompt=list(prompts),
            latents=source_latents.to(device=self.device, dtype=self.dtype).clone(),
            num_inference_steps=self.steps,
            guidance_scale=self.guidance_scale,
            height=self.resolution,
            width=self.resolution,
            output_type="pil",
        )
        images = list(result.images)
        return images, _pil_to_tensor(images)

    @torch.inference_mode()
    def denoise_to_terminal_latents(
        self, prompts: Sequence[str], source_latents: torch.Tensor
    ) -> torch.Tensor:
        if source_latents.ndim != 4 or source_latents.shape[1] != 16:
            raise ValueError(f"expected SD3.5 latent [B,16,H,W], got {tuple(source_latents.shape)}")
        result = self.pipeline(
            prompt=list(prompts),
            latents=source_latents.to(device=self.device, dtype=self.dtype).clone(),
            num_inference_steps=self.steps,
            guidance_scale=self.guidance_scale,
            height=self.resolution,
            width=self.resolution,
            output_type="latent",
        )
        if not torch.is_tensor(result.images):
            raise TypeError("Diffusers did not return a terminal latent tensor")
        return result.images.float().cpu()

    @torch.inference_mode()
    def decode_terminal_latents(
        self, terminal_latents: torch.Tensor
    ) -> tuple[list[Image.Image], torch.Tensor]:
        image_tensor = self.decode_terminal_tensors(terminal_latents)
        return _tensor_to_pil(image_tensor), image_tensor

    @torch.inference_mode()
    def decode_terminal_tensors(self, terminal_latents: torch.Tensor) -> torch.Tensor:
        scaling = float(getattr(self.pipeline.vae.config, "scaling_factor", 1.0))
        shift = float(getattr(self.pipeline.vae.config, "shift_factor", 0.0))
        latent = terminal_latents.to(device=self.device, dtype=self.dtype) / scaling + shift
        decoded = self.pipeline.vae.decode(latent, return_dict=False)[0]
        return (decoded / 2.0 + 0.5).clamp(0.0, 1.0).float().cpu()

    @torch.inference_mode()
    def encode_features(
        self, images: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_tensor = _pil_to_tensor(images).to(device=self.device, dtype=self.dtype)
        encoded = self.pipeline.vae.encode(image_tensor * 2.0 - 1.0).latent_dist.mean
        scaling = float(getattr(self.pipeline.vae.config, "scaling_factor", 1.0))
        shift = float(getattr(self.pipeline.vae.config, "shift_factor", 0.0))
        latents = (encoded - shift) * scaling
        features = pooled_latent_features(latents, self.feature_pool_size)
        return latents.float().cpu(), features.float().cpu()

