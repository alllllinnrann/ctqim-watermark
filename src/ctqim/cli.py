"""SD3.5 image entry points using frozen, externally calibrated QIM parameters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_key(path):
    fields = ("indices", "alpha", "beta", "steps", "dither", "pilot")
    with np.load(path, allow_pickle=False) as archive:
        key = {name: np.asarray(archive[name]).copy() for name in fields}
    count = key["indices"].size
    if not 1 <= count <= 256:
        raise ValueError("key must select between 1 and 256 SD3.5 DCT carriers")
    if any(value.shape != (count,) or not np.isfinite(value).all() for value in key.values()):
        raise ValueError("key fields must be finite one-dimensional arrays of equal length")
    indices = key["indices"]
    if not np.equal(indices, indices.astype(np.int64)).all():
        raise ValueError("carrier indices must be integers")
    if len(np.unique(indices)) != count or indices.min() < 0 or indices.max() >= 256:
        raise ValueError("carrier indices must be distinct and in [0, 255]")
    if np.any(key["steps"] <= 0) or np.any(np.abs(key["alpha"]) <= 1e-8):
        raise ValueError("steps must be positive and identity slopes nonzero")
    if not np.isin(key["pilot"], [-1, 1]).all():
        raise ValueError("pilot symbols must be -1 or +1")
    key["indices"] = indices.astype(np.int64)
    return key


def threshold_value(args):
    value = args.threshold
    if args.threshold_config is not None:
        value = json.loads(args.threshold_config.read_text(encoding="utf-8"))["threshold"]
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("threshold must be finite")
    return value


def carriers_for(key):
    from .injection import make_low_frequency_dct_carriers
    return make_low_frequency_dct_carriers(16, 128, 128, 4)[:, key["indices"]]


def write_terminal(terminal, key):
    from .injection import qim_transport, source_qim_symbols
    if tuple(terminal.shape) != (1, 16, 128, 128):
        raise ValueError("expected one SD3.5 terminal latent with shape [1,16,128,128]")
    terminal = terminal.detach().float().cpu()
    carriers = carriers_for(key)
    # Match the research writer's eight-row CPU projection/reconstruction path.
    marked = qim_transport(
        terminal.repeat(8, 1, 1, 1), carriers, key["pilot"],
        steps=key["steps"], dither=key["dither"],
    )[:1]
    recovered = source_qim_symbols(marked, carriers, steps=key["steps"], dither=key["dither"])
    if not np.array_equal(recovered.numpy()[0], key["pilot"]):
        raise RuntimeError("source QIM consistency check failed")
    return marked


def score_observation(observed, key):
    import torch
    from .experiments.deployment_ranking import identity_coordinates
    from .injection import project_latents, qim_soft_scores
    if tuple(observed.shape) != (1, 16, 128, 128):
        raise ValueError("expected a [1,16,128,128] SD3.5 encoded latent")
    projection = project_latents(observed.detach().float().cpu(), carriers_for(key)).numpy()
    estimate = identity_coordinates(projection, key["alpha"], key["beta"])
    scores = qim_soft_scores(
        torch.from_numpy(estimate.astype(np.float32)),
        steps=key["steps"].astype(np.float32), dither=key["dither"].astype(np.float32),
    ).numpy().astype(np.float64)
    return float((scores * key["pilot"]).mean())


def load_vae(model, device, dtype):
    from diffusers import AutoencoderKL
    return AutoencoderKL.from_pretrained(
        str(model), subfolder="vae", torch_dtype=dtype, local_files_only=True,
    ).to(device).eval()


def embed(args, key, device, dtype):
    import torch
    from PIL import Image
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    with torch.inference_mode():
        if args.terminal is not None:
            with np.load(args.terminal, allow_pickle=False) as archive:
                terminal = torch.from_numpy(archive["terminal"].copy())
            vae = load_vae(args.model, device, dtype)
        else:
            from diffusers import StableDiffusion3Pipeline
            kwargs = dict(torch_dtype=dtype, local_files_only=True)
            if dtype == torch.float16:
                kwargs["variant"] = "fp16"
            try:
                pipe = StableDiffusion3Pipeline.from_pretrained(str(args.model), **kwargs)
            except (OSError, ValueError):
                kwargs.pop("variant", None)
                pipe = StableDiffusion3Pipeline.from_pretrained(str(args.model), **kwargs)
            pipe.to(device)
            generator = torch.Generator(device="cpu").manual_seed(args.seed)
            noise = torch.randn((1, 16, 128, 128), generator=generator, dtype=torch.float32)
            terminal = pipe(
                prompt=args.prompt, latents=noise.to(device=device, dtype=dtype),
                num_inference_steps=28, guidance_scale=4.5,
                height=1024, width=1024, output_type="latent",
            ).images.float().cpu()
            vae = pipe.vae
        marked = write_terminal(terminal, key).to(device=device, dtype=dtype)
        shift, scale = float(vae.config.shift_factor or 0.0), float(vae.config.scaling_factor)
        decoded = vae.decode(marked / scale + shift).sample
        rgb = (decoded.float() / 2 + .5).clamp(0, 1)
        pixels = (rgb[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(args.output, format="PNG")
    print(json.dumps({"watermarked_image": str(args.output), "pilots": len(key["pilot"])}))


def detect(args, key, device, dtype):
    import torch
    from PIL import Image
    threshold = threshold_value(args)
    with Image.open(args.image) as opened:
        image = opened.convert("RGB")
        if image.size != (1024, 1024):
            raise ValueError("expected a 1024x1024 image; implicit resizing would change calibration")
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    vae = load_vae(args.model, device, dtype)
    with torch.inference_mode():
        tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
        posterior = vae.encode(tensor * 2 - 1).latent_dist.mean
        observed = (posterior - float(vae.config.shift_factor or 0.0)) * float(vae.config.scaling_factor)
        score = score_observation(observed, key)
    print(json.dumps({"image": str(args.image), "score": score, "threshold": threshold,
                      "watermarked": score >= threshold, "pilots": len(key["pilot"])}))


def parser():
    root = argparse.ArgumentParser(description="C-TQIM SD3.5 watermark embedding and detection")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("embed", "detect"):
        command = commands.add_parser(name)
        command.add_argument("--model", type=Path, required=True, help="local Diffusers SD3.5 Medium directory")
        command.add_argument("--key", type=Path, required=True, help="calibrated QIM model NPZ")
        command.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
        if name == "embed":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--prompt", help="generate a terminal latent from this prompt")
            source.add_argument("--terminal", type=Path, help="reuse an NPZ containing a terminal array")
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--output", type=Path, required=True, help="new watermarked PNG path")
        else:
            command.add_argument("--image", type=Path, required=True)
            threshold = command.add_mutually_exclusive_group(required=True)
            threshold.add_argument("--threshold", type=float)
            threshold.add_argument("--threshold-config", type=Path, help="locked JSON containing threshold")
    return root


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    try:
        key = load_key(args.key)
        if not args.model.is_dir():
            raise ValueError("--model must be an existing local Diffusers model directory")
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; choose --device cpu or install a CUDA PyTorch build")
        dtype = torch.float16 if args.device == "cuda" else torch.float32
        (embed if args.command == "embed" else detect)(args, key, args.device, dtype)
    except (OSError, ValueError, KeyError, ImportError) as error:
        command.error(str(error))
