"""Frozen local SD1.5 generation and one VAE-encode observation interface."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from ctqim.features import pooled_latent_features


def make_initial_latents(
    seeds: Sequence[int],
    *,
    channels: int = 4,
    height: int = 64,
    width: int = 64,
) -> torch.Tensor:
    """Create per-sample reproducible CPU float32 Gaussian latents."""
    latents = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        latents.append(torch.randn((channels, height, width), generator=generator, dtype=torch.float32))
    return torch.stack(latents, dim=0)


_SUBJECTS = [
    "a red fox", "a white owl", "a vintage bicycle", "a ceramic teapot",
    "a glass greenhouse", "a sailboat", "a snowy mountain cabin", "a golden retriever",
    "a small robot", "a tropical fish", "an astronaut", "a violin",
    "a steam locomotive", "a butterfly", "a bowl of ramen", "a city tram",
]
_SCENES = [
    "at sunrise", "in soft studio light", "after rain", "in a quiet forest",
    "beside a lake", "on a city street", "under dramatic clouds", "in a sunlit room",
    "at night with warm lights", "on a pastel background", "in an autumn garden", "on a snowy field",
]
_STYLES = [
    "high detail", "cinematic photography", "editorial illustration", "watercolor style",
    "natural colors", "minimalist composition", "film grain", "soft depth of field",
]


def make_prompts(indices: Sequence[int], *, seed: int) -> list[str]:
    """Generate a deterministic, varied prompt bank without an external dataset."""
    prompts: list[str] = []
    for index in indices:
        rng = random.Random(seed + int(index) * 7919)
        prompts.append(
            f"{rng.choice(_SUBJECTS)}, {rng.choice(_SCENES)}, "
            f"{rng.choice(_STYLES)}, high quality"
        )
    return prompts


def _pil_to_tensor(images: Sequence[Image.Image]) -> torch.Tensor:
    arrays = [np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0 for image in images]
    return torch.from_numpy(np.stack(arrays, axis=0)).permute(0, 3, 1, 2)


def _tensor_to_pil(images: torch.Tensor) -> list[Image.Image]:
    arrays = (
        images.detach()
        .float()
        .clamp(0.0, 1.0)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
        * 255.0
    ).round().astype(np.uint8)
    return [Image.fromarray(array, mode="RGB") for array in arrays]


@dataclass
class SD15Runtime:
    """A frozen local SD1.5 sampler plus its VAE observation interface."""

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
    ) -> "SD15Runtime":
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        torch_dtype = torch.float16 if dtype == "float16" else torch.float32
        kwargs = {
            "torch_dtype": torch_dtype,
            "local_files_only": True,
            "safety_checker": None,
            "requires_safety_checker": False,
        }
        if use_fp16_variant:
            kwargs["variant"] = "fp16"
        model_path = Path(model_path)
        try:
            pipeline = StableDiffusionPipeline.from_pretrained(str(model_path), **kwargs)
        except (OSError, ValueError):
            # The server snapshot intentionally contains only the generative
            # components (UNet/VAE/text/tokenizer/scheduler).  Recent Diffusers
            # still attempts to construct a safety checker image processor from
            # model_index.json, even when safety_checker=None is passed.  Build
            # the pipeline explicitly so no missing safety component is needed.
            component_kwargs = {"torch_dtype": torch_dtype, "local_files_only": True}
            if use_fp16_variant:
                component_kwargs["variant"] = "fp16"
            vae = AutoencoderKL.from_pretrained(model_path / "vae", **component_kwargs)
            unet = UNet2DConditionModel.from_pretrained(model_path / "unet", **component_kwargs)
            text_encoder = CLIPTextModel.from_pretrained(model_path / "text_encoder", **component_kwargs)
            tokenizer = CLIPTokenizer.from_pretrained(model_path / "tokenizer", local_files_only=True)
            scheduler = DDIMScheduler.from_pretrained(model_path / "scheduler", local_files_only=True)
            pipeline = StableDiffusionPipeline(
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                unet=unet,
                scheduler=scheduler,
                safety_checker=None,
                feature_extractor=None,
                image_encoder=None,
                requires_safety_checker=False,
            )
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
    def generate(self, prompts: Sequence[str], source_latents: torch.Tensor) -> tuple[list[Image.Image], torch.Tensor]:
        """Generate images from explicitly supplied initial Gaussian latents."""
        if source_latents.ndim != 4:
            raise ValueError(f"expected [B,4,64,64], got {tuple(source_latents.shape)}")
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
    def denoise_to_terminal_latents(self, prompts: Sequence[str], source_latents: torch.Tensor) -> torch.Tensor:
        """Run frozen denoising only and return pre-VAE terminal latents ``z_0``."""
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
            raise TypeError("Diffusers did not return a terminal latent tensor for output_type='latent'")
        return result.images.float().cpu()

    @torch.inference_mode()
    def decode_terminal_latents(self, terminal_latents: torch.Tensor) -> tuple[list[Image.Image], torch.Tensor]:
        """VAE-decode a pre-VAE terminal latent without another diffusion pass."""
        image_tensor = self.decode_terminal_tensors(terminal_latents)
        return _tensor_to_pil(image_tensor), image_tensor

    @torch.inference_mode()
    def decode_terminal_tensors(self, terminal_latents: torch.Tensor) -> torch.Tensor:
        """VAE-decode terminal latents to continuous RGB tensors in ``[0,1]``.

        This variant avoids PIL conversion for pure quality probes.  The normal
        direct-reader experiment intentionally uses :meth:`decode_terminal_latents`
        so that its subsequent VAE encode sees the quantized RGB/PIL path.
        """
        scaling_factor = float(getattr(self.pipeline.vae.config, "scaling_factor", 1.0))
        latent = terminal_latents.to(device=self.device, dtype=self.dtype)
        decoded = self.pipeline.vae.decode(latent / scaling_factor).sample
        image_tensor = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
        return image_tensor.float().cpu()

    @torch.inference_mode()
    def encode_features(self, images: Sequence[Image.Image]) -> tuple[torch.Tensor, torch.Tensor]:
        """One VAE encode: RGB PIL -> scaled latent -> pooled L0 feature."""
        image_tensor = _pil_to_tensor(images).to(device=self.device, dtype=self.dtype)
        encoded = self.pipeline.vae.encode(image_tensor * 2.0 - 1.0).latent_dist.mean
        scaling_factor = float(getattr(self.pipeline.vae.config, "scaling_factor", 1.0))
        latents = encoded * scaling_factor
        features = pooled_latent_features(latents, self.feature_pool_size)
        return latents.float().cpu(), features.float().cpu()
