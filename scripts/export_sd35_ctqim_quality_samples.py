"""Export a small deterministic SD3.5 C-TQIM visual-quality sample set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ctqim.experiments.terminal_blur2_spatial import _write_images
from ctqim.experiments.terminal_sd35_robustness_sweep import _load_clean_cache, _runtime
from ctqim.injection.gaussian_transport import make_low_frequency_dct_carriers


WORKPOINTS = ((16, 1.5), (32, 1.6), (80, 1.6))
SAMPLE_INDICES = (0, 50, 100, 150, 200, 250, 300, 350)


def _save(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", compress_level=6)


def _signed_difference(clean: Image.Image, watermark: Image.Image, gain: float) -> Image.Image:
    left = np.asarray(clean.convert("RGB"), dtype=np.float32)
    right = np.asarray(watermark.convert("RGB"), dtype=np.float32)
    shown = np.clip(128.0 + gain * (right - left), 0.0, 255.0).round().astype(np.uint8)
    return Image.fromarray(shown, mode="RGB")


def _metrics(clean: Image.Image, watermark: Image.Image) -> dict[str, float]:
    left = np.asarray(clean.convert("RGB"), dtype=np.float64)
    right = np.asarray(watermark.convert("RGB"), dtype=np.float64)
    difference = right - left
    mse = float(np.mean(difference**2))
    return {
        "psnr_rgb_uint8": float(10.0 * np.log10(255.0**2 / mse)) if mse > 0 else float("inf"),
        "mae_rgb_uint8": float(np.mean(np.abs(difference))),
        "p99_abs_error_rgb_uint8": float(np.quantile(np.abs(difference), 0.99)),
        "max_abs_error_rgb_uint8": float(np.max(np.abs(difference))),
    }


def _contact_sheet(
    clean: list[Image.Image], watermark: list[Image.Image], *, gain: float, width: int = 384
) -> Image.Image:
    label_height = 28
    height = width
    canvas = Image.new("RGB", (3 * width, len(clean) * (height + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    headers = ("Clean", "Watermark", f"Signed difference x{gain:g}")
    for row, (left, right) in enumerate(zip(clean, watermark, strict=True)):
        top = row * (height + label_height)
        diff = _signed_difference(left, right, gain)
        for column, (header, image) in enumerate(zip(headers, (left, right, diff), strict=True)):
            x = column * width
            draw.text((x + 8, top + 7), header, fill="black")
            canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, top + label_height))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir.resolve()
    config = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    runtime = _runtime(config)
    cache = _load_clean_cache(config)
    indices = np.asarray(SAMPLE_INDICES, dtype=np.int64)
    terminal = cache["test_terminal"][indices]

    clean: list[Image.Image] = []
    for batch in torch.split(torch.from_numpy(terminal), 1, dim=0):
        decoded, _ = runtime.decode_terminal_latents(batch)
        clean.extend(decoded)
    for sample_index, image in zip(SAMPLE_INDICES, clean, strict=True):
        _save(image, output_dir / "clean" / f"test_{sample_index:03d}.png")

    with np.load(run_dir / "models" / "carrier_ranking.npz", allow_pickle=False) as ranking:
        ranked = ranking["selected_pool_indices"].astype(np.int64)
        source_std = ranking["source_std"].astype(np.float64)
    with np.load(run_dir / "models" / "sweep_key.npz", allow_pickle=False) as key:
        dither_fraction = key["dither_fraction"].astype(np.float64)
        target_pilot = key["target_pilot"].astype(np.int8)

    latent_shape = tuple(int(value) for value in config["model"]["latent_shape"])
    maximum = int(config["carrier"]["max_frequency"])
    include_dc = bool(config["carrier"]["include_dc"])
    full_pool = make_low_frequency_dct_carriers(
        *latent_shape, maximum, include_dc=include_dc
    ).numpy()

    manifest: dict[str, object] = {
        "source_run": str(run_dir),
        "sample_split": "test",
        "sample_indices": list(SAMPLE_INDICES),
        "selection": "fixed evenly spaced indices; no visual or metric cherry-picking",
        "difference_visualization": "neutral gray means zero; signed RGB difference is multiplied by gain",
        "workpoints": [],
    }
    for pilot_count, tau in WORKPOINTS:
        selected = ranked[:pilot_count]
        steps = tau * source_std[selected]
        dither = dither_fraction[:pilot_count] * steps
        pilot = target_pilot[:pilot_count]
        carriers = full_pool[:, selected]
        written = _write_images(
            runtime,
            terminal,
            clean,
            carriers=carriers,
            pilot=pilot,
            steps=steps,
            dither=dither,
            batch_size=1,
        )
        images = list(written["images"])
        tag = f"pilot_{pilot_count:03d}_tau_{str(tau).replace('.', 'p')}"
        rows = []
        for sample_index, left, right in zip(SAMPLE_INDICES, clean, images, strict=True):
            _save(right, output_dir / tag / "watermark" / f"test_{sample_index:03d}.png")
            _save(
                _signed_difference(left, right, 8.0),
                output_dir / tag / "difference_x8" / f"test_{sample_index:03d}.png",
            )
            _save(
                _signed_difference(left, right, 20.0),
                output_dir / tag / "difference_x20" / f"test_{sample_index:03d}.png",
            )
            rows.append({"test_index": sample_index, **_metrics(left, right)})
        _save(_contact_sheet(clean, images, gain=8.0), output_dir / tag / "contact_sheet_x8.png")
        _save(_contact_sheet(clean, images, gain=20.0), output_dir / tag / "contact_sheet_x20.png")
        manifest["workpoints"].append(
            {
                "pilot_count": pilot_count,
                "tau": tau,
                "reported_sweep_psnr_mean": json.loads(
                    (run_dir / "workpoints" / f"{tag}.json").read_text(encoding="utf-8")
                )["embedding_psnr"]["mean"],
                "exported_samples": rows,
                "exported_sample_psnr_mean": float(np.mean([row["psnr_rgb_uint8"] for row in rows])),
            }
        )
        print(f"exported {tag}", flush=True)

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "README.txt").write_text(
        "Open each contact_sheet_x8.png first. Clean and Watermark are ordinary images; "
        "Signed difference x8/x20 is visualization only and is not an attacked image.\n",
        encoding="utf-8",
    )
    print(f"completed: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
