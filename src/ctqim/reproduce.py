"""Self-contained SD3.5 C-TQIM-D calibration and robustness evaluation.

The only external research input is a prompt/seed manifest. Model weights are
provided as a local Diffusers SD3.5 Medium directory. No prior experiment
cache, key, threshold, or clean image is required.
"""

from __future__ import annotations

import argparse
import csv
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from .cli import load_key
from .experiments.deployment_ranking import identity_coordinates, rank_deployment
from .injection import make_low_frequency_dct_carriers, qim_transport


ATTACKS = (
    ("identity", "identity", None),
    ("jpeg90", "jpeg", 90), ("jpeg70", "jpeg", 70), ("jpeg40", "jpeg", 40),
    ("resize0.8", "resize", .8), ("resize0.6", "resize", .6),
    ("resize0.4", "resize", .4),
    ("blur1", "blur", 1), ("blur2", "blur", 2), ("blur3", "blur", 3),
    ("noise0.01", "noise", .01), ("noise0.02", "noise", .02),
    ("noise0.04", "noise", .04),
)

PROTOCOL_VERSION = "fixed-identity-mse-candidate-key-v2"
PILOT_SEED = 1201
DITHER_SEED = 337


def calibration_indices(exclude_family: str | None = None) -> list[int]:
    """Keep Identity and exclude a family's three conditions from calibration."""
    if exclude_family not in (None, "jpeg", "resize", "blur", "noise"):
        raise ValueError("unknown excluded attack family")
    return [i for i, (_, kind, _) in enumerate(ATTACKS) if kind != exclude_family]


def candidate_key(indices: np.ndarray, *, pilot_seed: int = PILOT_SEED,
                  dither_seed: int = DITHER_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Bind experimental symbols/fractions to all 256 candidate IDs, not ranks."""
    pilot = np.random.default_rng(pilot_seed).choice([-1, 1], size=256).astype(np.int8)
    fraction = np.random.default_rng(dither_seed).uniform(size=256)
    return pilot[indices], fraction[indices]


def fit_identity(source: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.asarray(source, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if source.shape != observed.shape or source.ndim != 2 or len(source) < 3:
        raise ValueError("identity fit needs at least three paired source/observed rows")
    mean = source.mean(axis=0)
    delta = source - mean
    alpha = (delta * (observed - observed.mean(axis=0))).sum(axis=0) / np.maximum(
        (delta * delta).sum(axis=0), 1e-12
    )
    beta = observed.mean(axis=0) - alpha * mean
    return alpha, beta, source.std(axis=0, ddof=1)


def conservative_threshold(clean: np.ndarray, target_fpr: float) -> float:
    clean = np.asarray(clean, dtype=np.float64).reshape(-1)
    if not len(clean) or not np.isfinite(clean).all() or not 0 < target_fpr < 1:
        raise ValueError("finite nonempty clean scores and 0 < target_fpr < 1 are required")
    allowed = int(np.floor(target_fpr * len(clean)))
    return float(np.nextafter(np.sort(clean)[-(allowed + 1)], np.inf))


def auc(clean: np.ndarray, marked: np.ndarray) -> float:
    clean, marked = np.asarray(clean), np.asarray(marked)
    sorted_clean = np.sort(clean)
    low = np.searchsorted(sorted_clean, marked, side="left")
    high = np.searchsorted(sorted_clean, marked, side="right")
    return float(np.mean((low + high) / (2 * len(clean))))


def partial_auc(clean: np.ndarray, marked: np.ndarray, limit: float = .01) -> float:
    values = np.r_[clean, marked]
    labels = np.r_[np.zeros(len(clean), dtype=np.int8), np.ones(len(marked), dtype=np.int8)]
    order = np.argsort(-values, kind="stable")
    values, labels = values[order], labels[order]
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values) - 1]
    tpr = np.r_[0., np.cumsum(labels)[ends] / len(marked)]
    fpr = np.r_[0., np.cumsum(1 - labels)[ends] / len(clean)]
    stop = np.searchsorted(fpr, limit, side="right")
    x, y = fpr[:stop], tpr[:stop]
    if x[-1] < limit:
        interpolation = y[-1] + (limit - x[-1]) * (tpr[stop] - y[-1]) / (fpr[stop] - x[-1])
        x, y = np.r_[x, limit], np.r_[y, interpolation]
    area = np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)
    return float(area / limit)


def attack_image(image: Image.Image, kind: str, value: float | None, seed: int) -> Image.Image:
    image = image.convert("RGB")
    if kind == "identity":
        return image.copy()
    if kind == "jpeg":
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=int(value), subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()
    if kind == "resize":
        width, height = image.size
        small = image.resize((round(width * value), round(height * value)), Image.Resampling.LANCZOS)
        return small.resize(image.size, Image.Resampling.LANCZOS)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=value))
    if kind == "noise":
        pixels = np.asarray(image, dtype=np.float32) / 255
        noisy = np.clip(pixels + np.random.default_rng(seed).normal(0, value, pixels.shape), 0, 1)
        return Image.fromarray(np.rint(noisy * 255).astype(np.uint8))
    raise ValueError(f"unsupported attack: {kind}")


def load_manifest(path: Path) -> dict[str, list[dict]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if set(rows) != {"offline", "validation", "test"}:
        raise ValueError("manifest must contain offline, validation and test lists")
    if len(rows["offline"]) < 3 or not rows["validation"] or not rows["test"]:
        raise ValueError("need >=3 offline rows and nonempty validation/test splits")
    identifiers = []
    for split, records in rows.items():
        for record in records:
            if not isinstance(record.get("prompt"), str) or not record["prompt"]:
                raise ValueError(f"{split}: each row needs a nonempty prompt")
            if not isinstance(record.get("seed"), int) or record["seed"] < 0:
                raise ValueError(f"{split}: each row needs a nonnegative integer seed")
            identifiers.append((record["prompt"], record["seed"]))
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("prompt/seed pairs must be distinct across all splits")
    return rows


class Runtime:
    def __init__(self, model: Path, device: str):
        from diffusers import StableDiffusion3Pipeline
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        options = dict(torch_dtype=self.dtype, local_files_only=True)
        if device == "cuda":
            options["variant"] = "fp16"
        try:
            self.pipe = StableDiffusion3Pipeline.from_pretrained(str(model), **options)
        except (OSError, ValueError):
            options.pop("variant", None)
            self.pipe = StableDiffusion3Pipeline.from_pretrained(str(model), **options)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pool = make_low_frequency_dct_carriers(16, 128, 128, 4).float()

    @torch.inference_mode()
    def terminal(self, prompt: str, seed: int) -> torch.Tensor:
        noise = torch.randn((1, 16, 128, 128), generator=torch.Generator(device="cpu").manual_seed(seed))
        return self.pipe(prompt=prompt, latents=noise.to(self.device, self.dtype),
                         num_inference_steps=28, guidance_scale=4.5, height=1024,
                         width=1024, output_type="latent").images.float().cpu()

    @torch.inference_mode()
    def continuous_rgb(self, terminal: torch.Tensor) -> torch.Tensor:
        vae = self.pipe.vae
        latent = terminal.to(self.device, self.dtype) / float(vae.config.scaling_factor)
        latent += float(vae.config.shift_factor or 0)
        decoded = vae.decode(latent).sample
        return (decoded.float() / 2 + .5).clamp(0, 1).cpu()

    def image(self, terminal: torch.Tensor) -> Image.Image:
        rgb = self.continuous_rgb(terminal)[0].permute(1, 2, 0).numpy()
        return Image.fromarray(np.rint(rgb * 255).astype(np.uint8))

    @torch.inference_mode()
    def project_image(self, image: Image.Image) -> np.ndarray:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype)
        vae = self.pipe.vae
        observed = vae.encode(tensor * 2 - 1).latent_dist.mean
        observed = (observed - float(vae.config.shift_factor or 0)) * float(vae.config.scaling_factor)
        return (observed.float().cpu().reshape(1, -1) @ self.pool).numpy()[0].astype(np.float64)

    def project_source(self, terminal: torch.Tensor) -> np.ndarray:
        return (terminal.float().reshape(1, -1) @ self.pool).numpy()[0].astype(np.float64)


def clean_host(runtime: Runtime, output: Path, split: str, index: int, row: dict) -> tuple[torch.Tensor, Image.Image, np.ndarray, np.ndarray]:
    stem = f"{index:06d}"
    folder = output / "hosts" / split
    folder.mkdir(parents=True, exist_ok=True)
    latent_path, png_path, observation_path = folder / f"{stem}.npz", folder / f"{stem}.png", folder / f"{stem}_clean.npz"
    if latent_path.exists():
        with np.load(latent_path, allow_pickle=False) as saved:
            terminal = torch.from_numpy(saved["terminal"].copy())
    else:
        terminal = runtime.terminal(row["prompt"], row["seed"])
        np.savez_compressed(latent_path, terminal=terminal.numpy())
    if png_path.exists() and latent_path.exists():
        with Image.open(png_path) as opened:
            image = opened.convert("RGB").copy()
    else:
        image = runtime.image(terminal)
        image.save(png_path)
    if observation_path.exists():
        with np.load(observation_path, allow_pickle=False) as saved:
            return terminal, image, saved["source"].copy(), saved["observed"].copy()
    source = runtime.project_source(terminal)
    observed = np.stack([
        runtime.project_image(attack_image(image, kind, value, row["seed"] ^ (j << 16)))
        for j, (_, kind, value) in enumerate(ATTACKS)
    ])
    np.savez_compressed(observation_path, source=source, observed=observed)
    return terminal, image, source, observed


def probe_cost(runtime: Runtime, terminals: list[torch.Tensor], source_std: np.ndarray, candidate_count: int) -> np.ndarray:
    # Continuous clipped RGB, symmetric displacement eta=0.25*source_std.
    sample_indices = np.linspace(0, len(terminals) - 1, min(4, len(terminals)), dtype=int)
    cost = np.full(256, np.inf, dtype=np.float64)
    for index in range(candidate_count):
        eta = .25 * float(source_std[index])
        if eta <= 1e-8:
            continue
        direction = runtime.pool[:, index].reshape(1, 16, 128, 128)
        samples = []
        for host_index in sample_indices:
            terminal = terminals[host_index]
            reference = runtime.continuous_rgb(terminal)
            plus = runtime.continuous_rgb(terminal + eta * direction)
            minus = runtime.continuous_rgb(terminal - eta * direction)
            samples.append(float((((plus-reference)**2).mean() + ((minus-reference)**2).mean()) / (2*eta*eta)))
        cost[index] = float(np.mean(samples))
    return cost


def make_key(runtime: Runtime, out: Path, sources: np.ndarray, observed: np.ndarray,
             terminals: list[torch.Tensor], pilots: int, tau: float, candidates: int,
             *, exclude_family: str | None = None, pilot_seed: int = PILOT_SEED,
             dither_seed: int = DITHER_SEED) -> dict[str, np.ndarray]:
    identity_index = next(i for i, a in enumerate(ATTACKS) if a[0] == "identity")
    alpha, beta, std = fit_identity(sources, observed[:, identity_index])
    q = probe_cost(runtime, terminals, std, candidates)
    obs = {a[0]: observed[:, i] for i, a in enumerate(ATTACKS)}
    allowed = [ATTACKS[i][0] for i in calibration_indices(exclude_family)]
    indices, cost, risk = rank_deployment(
        sources, obs, alpha, beta, q, allowed, count=pilots,
        return_diagnostics=True)
    steps = tau * std[indices]
    pilot, fraction = candidate_key(indices, pilot_seed=pilot_seed, dither_seed=dither_seed)
    dither = fraction * steps
    key = dict(indices=indices, alpha=alpha[indices], beta=beta[indices],
               steps=steps, dither=dither, pilot=pilot)
    np.savez_compressed(out / "deployment_qim.npz", **key,
                        protocol_version=np.asarray(PROTOCOL_VERSION),
                        pilot_seed=pilot_seed, dither_seed=dither_seed,
                        dither_fraction=fraction, source_std=std[indices])
    np.savez_compressed(out / "ranking_diagnostics.npz", cost=cost, rgb_cost=q,
                        source_std=std, selected_indices=indices,
                        identity_alpha=alpha, identity_beta=beta,
                        ranking_metric=np.asarray('fixed_identity_bias_preserving_mse'),
                        **risk)
    return load_key(out / "deployment_qim.npz")


def score_projection(projection: np.ndarray, key: dict[str, np.ndarray]) -> float:
    from .injection import qim_soft_scores
    selected = projection[key["indices"]]
    estimate = identity_coordinates(selected, key["alpha"], key["beta"]).astype(np.float32)
    scores = qim_soft_scores(torch.from_numpy(estimate[None]),
                             steps=key["steps"].astype(np.float32),
                             dither=key["dither"].astype(np.float32)).numpy()[0]
    return float(np.mean(scores.astype(np.float64) * key["pilot"]))


def marked_host(runtime: Runtime, output: Path, index: int, terminal: torch.Tensor,
                row: dict, key: dict[str, np.ndarray]) -> tuple[Image.Image, np.ndarray]:
    folder = output / "hosts" / "test"
    stem = f"{index:06d}"
    latent_path, png_path, observation_path = folder / f"{stem}_watermark.npz", folder / f"{stem}_watermark.png", folder / f"{stem}_watermark_observed.npy"
    if png_path.exists() and latent_path.exists():
        with Image.open(png_path) as opened:
            image = opened.convert("RGB").copy()
    else:
        carriers = runtime.pool[:, key["indices"]]
        written = qim_transport(terminal.repeat(8, 1, 1, 1), carriers, key["pilot"],
                                steps=key["steps"], dither=key["dither"])[:1]
        np.savez_compressed(latent_path, terminal=written.numpy())
        image = runtime.image(written)
        image.save(png_path)
    if observation_path.exists():
        observed = np.load(observation_path)
    else:
        observed = np.stack([
            runtime.project_image(attack_image(image, kind, value, row["seed"] ^ (j << 16)))
            for j, (_, kind, value) in enumerate(ATTACKS)
        ])
        np.save(observation_path, observed)
    return image, observed


def run(args: argparse.Namespace) -> Path:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; use --device cpu or install CUDA PyTorch")
    if args.pilots < 1 or args.candidate_count < args.pilots or args.candidate_count > 256:
        raise ValueError("require 1 <= pilots <= candidate-count <= 256")
    if args.tau <= 0:
        raise ValueError("tau must be positive")
    if not args.model.is_dir():
        raise ValueError("--model must be a local Diffusers SD3.5 Medium directory")
    rows = load_manifest(args.manifest)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    allowed_indices = calibration_indices(args.exclude_family)
    configuration = dict(protocol_version=PROTOCOL_VERSION, device=args.device,
                         pilot_seed=args.pilot_seed, dither_seed=args.dither_seed,
                         key_binding="candidate_id", exclude_family=args.exclude_family,
                         model=str(args.model.resolve()), manifest=rows, pilots=args.pilots,
                         candidate_count=args.candidate_count, tau=args.tau, target_fpr=args.target_fpr,
                         attacks=[a[0] for a in ATTACKS])
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != configuration:
        raise ValueError("output directory contains a different protocol/configuration; use a new output directory")
    if not config_path.exists() and any(output.iterdir()):
        raise ValueError("output directory has unversioned artifacts; use a new output directory")
    config_path.write_text(json.dumps(configuration, indent=2), encoding="utf-8")
    if (output / "EVALUATION_COMPLETE").exists():
        return output
    torch.set_num_threads(4)
    runtime = Runtime(args.model, args.device)
    sources, observations, terminals = [], [], []
    for i, row in enumerate(rows["offline"]):
        terminal, _, source, observed = clean_host(runtime, output, "offline", i, row)
        terminals.append(terminal); sources.append(source); observations.append(observed)
        print(f"offline {i+1}/{len(rows['offline'])}", flush=True)
    key_path = output / "deployment_qim.npz"
    if key_path.exists():
        key = load_key(key_path)
    else:
        key = make_key(runtime, output, np.stack(sources), np.stack(observations),
                       terminals, args.pilots, args.tau, args.candidate_count,
                       exclude_family=args.exclude_family, pilot_seed=args.pilot_seed,
                       dither_seed=args.dither_seed)
    clean_validation = []
    for i, row in enumerate(rows["validation"]):
        _, _, _, observed = clean_host(runtime, output, "validation", i, row)
        clean_validation.append([score_projection(p, key) for p in observed])
        print(f"validation {i+1}/{len(rows['validation'])}", flush=True)
    validation = np.asarray(clean_validation)
    threshold = max(conservative_threshold(validation[:, j], args.target_fpr)
                    for j in allowed_indices)
    locked = dict(threshold=threshold, target_fpr=args.target_fpr,
                  validation_count=len(validation), attacks=[a[0] for a in ATTACKS],
                  calibration_fpr={a[0]:float(np.mean(validation[:,j]>=threshold)) for j,a in enumerate(ATTACKS)})
    locked["allowed_calibration_conditions"] = [ATTACKS[i][0] for i in allowed_indices]
    locked["exclude_family"] = args.exclude_family
    (output / "threshold_locked.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    clean_scores, marked_scores, quality = [], [], []
    for i, row in enumerate(rows["test"]):
        terminal, clean, _, clean_observed = clean_host(runtime, output, "test", i, row)
        marked, marked_observed = marked_host(runtime, output, i, terminal, row, key)
        clean_scores.append([score_projection(p, key) for p in clean_observed])
        marked_scores.append([score_projection(p, key) for p in marked_observed])
        left, right = np.asarray(clean, dtype=np.float64)/255, np.asarray(marked, dtype=np.float64)/255
        quality.append(float(-10*np.log10(max(np.mean((left-right)**2), 1e-20))))
        print(f"test {i+1}/{len(rows['test'])}", flush=True)
    clean_scores, marked_scores, quality = map(np.asarray, (clean_scores, marked_scores, quality))
    per_attack = {}
    for j, (name, _, _) in enumerate(ATTACKS):
        c, w = clean_scores[:,j], marked_scores[:,j]
        per_attack[name] = dict(auc=auc(c,w), pauc_0p01=partial_auc(c,w),
                                tpr=float(np.mean(w>=threshold)), fpr=float(np.mean(c>=threshold)),
                                tp=int(np.sum(w>=threshold)), fp=int(np.sum(c>=threshold)), n=len(c))
    summary = dict(status="complete", split_counts={k:len(v) for k,v in rows.items()},
                   protocol_version=PROTOCOL_VERSION,
                   allowed_calibration_conditions=locked["allowed_calibration_conditions"],
                   exclude_family=args.exclude_family,
                   threshold=threshold, pilot_count=args.pilots, tau=args.tau,
                   per_attack=per_attack,
                   macro_auc=float(np.mean([v["auc"] for v in per_attack.values()])),
                   macro_tpr=float(np.mean(marked_scores>=threshold)),
                   macro_fpr=float(np.mean(clean_scores>=threshold)),
                   worst_tpr=float(min(v["tpr"] for v in per_attack.values())),
                   worst_fpr=float(max(v["fpr"] for v in per_attack.values())),
                   identity_psnr_mean=float(quality.mean()),
                   note="Fixed-key presence; empirical small-sample metrics are not paper claims")
    np.savez_compressed(output / "scores.npz", validation_clean=validation,
                        test_clean=clean_scores, test_watermark=marked_scores, identity_psnr=quality)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["attack",*next(iter(per_attack.values()))])
        writer.writeheader()
        writer.writerows([dict(attack=name,**value) for name,value in per_attack.items()])
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "EVALUATION_COMPLETE").write_text("all stages complete\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local Diffusers SD3.5 Medium directory")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON with offline/validation/test prompt and seed lists")
    parser.add_argument("--output", type=Path, required=True, help="new or resumable result directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--pilots", type=int, default=144)
    parser.add_argument("--candidate-count", type=int, default=256, help="256 for the full DCT pool; lower values only for a smoke run")
    parser.add_argument("--tau", type=float, default=1.6)
    parser.add_argument("--target-fpr", type=float, default=.01)
    parser.add_argument("--pilot-seed", type=int, default=PILOT_SEED)
    parser.add_argument("--dither-seed", type=int, default=DITHER_SEED)
    parser.add_argument("--exclude-family", choices=("jpeg", "resize", "blur", "noise"),
                        help="exclude three conditions from both ranking and threshold calibration; test all 13")
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps({"result_dir":str(result),"summary":str(result/"summary.json"),
                      "key":str(result/"deployment_qim.npz"),
                      "threshold":str(result/"threshold_locked.json")}))


if __name__ == "__main__":
    main()
