"""Compute paired and distributional quality metrics for SD3.5 baselines."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image


METHODS = (
    "tree_ring",
    "gaussian_shading",
    "ringid",
    "hstr",
    "hsqr",
    "wind",
    "prc",
    "trustmark_p",
    "ctqim_144p_tau1p6",
)


def _image_tensor(path: Path, size: tuple[int, int] | None = None) -> torch.Tensor:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        if size is not None:
            image = image.resize(size, Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def _batches(values: Sequence[Any], size: int):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _load_records(baseline_run: Path, coco_images: Path, ctqim_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    latent_root = baseline_run / "latent"
    for shard_dir in sorted(latent_root.glob("shard_*_start_*")):
        manifest = json.loads((shard_dir / "host_manifest.json").read_text(encoding="utf-8"))
        trustmark_dir = baseline_run / "trustmark" / shard_dir.name / "quality_images" / "trustmark_p"
        for item in manifest:
            if item["split"] != "test":
                continue
            local_ordinal = int(item["ordinal"])
            global_ordinal = int(item["global_ordinal"])
            quality_root = shard_dir / "quality_images"
            paths = {
                "clean": quality_root / "clean" / f"{local_ordinal:06d}.png",
                **{
                    method: quality_root / method / f"{local_ordinal:06d}.png"
                    for method in METHODS[:7]
                },
                "trustmark_p": trustmark_dir / f"{local_ordinal:06d}.png",
                "ctqim_144p_tau1p6": ctqim_dir / f"{global_ordinal:06d}.png",
            }
            records.append(
                {
                    "global_ordinal": global_ordinal,
                    "image_id": int(item["image_id"]),
                    "prompt": str(item["prompt"]),
                    "coco": coco_images / f"{int(item['image_id']):012d}.jpg",
                    "paths": paths,
                }
            )
    records.sort(key=lambda item: item["global_ordinal"])
    if len(records) != 4000:
        raise ValueError(f"found {len(records)} test records, expected 4000")
    for record in records:
        candidates = [record["coco"], *record["paths"].values()]
        missing = [str(path) for path in candidates if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(missing[0])
    return records


def _psnr(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    mse = torch.mean((left - right) ** 2, dim=(1, 2, 3))
    return torch.where(mse == 0, torch.full_like(mse, torch.inf), -10.0 * torch.log10(mse))


def run(
    *,
    baseline_run: Path,
    coco_images: Path,
    ctqim_dir: Path,
    clip_checkpoint: Path,
    output_dir: Path,
    batch_size: int,
    device_name: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "QUALITY_EVALUATION_COMPLETE"
    if marker.is_file():
        print(f"completed: {output_dir}", flush=True)
        return output_dir
    records = _load_records(baseline_run, coco_images, ctqim_dir)
    device = torch.device(device_name)

    import lpips
    import open_clip
    from torchmetrics.functional.image import structural_similarity_index_measure
    from torchmetrics.image.fid import FrechetInceptionDistance

    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=str(clip_checkpoint.resolve())
    )
    clip_model = clip_model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    method_names = ("clean", *METHODS)
    results: dict[str, Any] = {}
    per_image_rows: list[dict[str, Any]] = []
    for method_index, method_name in enumerate(method_names):
        psnr_values: list[float] = []
        ssim_values: list[float] = []
        lpips_values: list[float] = []
        clip_prompt_values: list[float] = []
        clip_preservation_values: list[float] = []
        fid_coco = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        fid_clean = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        processed = 0
        for indices in _batches(list(range(len(records))), int(batch_size)):
            clean = torch.stack(
                [_image_tensor(records[index]["paths"]["clean"]) for index in indices]
            ).to(device)
            marked = torch.stack(
                [_image_tensor(records[index]["paths"][method_name]) for index in indices]
            ).to(device)
            with torch.inference_mode():
                batch_psnr = _psnr(clean, marked)
                batch_ssim = structural_similarity_index_measure(
                    marked, clean, data_range=1.0, reduction="none"
                )
                batch_lpips = lpips_model(
                    clean * 2.0 - 1.0, marked * 2.0 - 1.0
                ).flatten()
            psnr_values.extend(batch_psnr.float().cpu().tolist())
            ssim_values.extend(batch_ssim.float().cpu().tolist())
            lpips_values.extend(batch_lpips.float().cpu().tolist())

            marked_clip: list[torch.Tensor] = []
            clean_clip: list[torch.Tensor] = []
            for index in indices:
                with Image.open(records[index]["paths"][method_name]) as opened:
                    marked_clip.append(clip_preprocess(opened.convert("RGB")))
                with Image.open(records[index]["paths"]["clean"]) as opened:
                    clean_clip.append(clip_preprocess(opened.convert("RGB")))
            marked_clip_tensor = torch.stack(marked_clip).to(device)
            clean_clip_tensor = torch.stack(clean_clip).to(device)
            text = tokenizer([records[index]["prompt"] for index in indices]).to(device)
            with torch.inference_mode():
                marked_features = torch.nn.functional.normalize(
                    clip_model.encode_image(marked_clip_tensor), dim=-1
                )
                clean_features = torch.nn.functional.normalize(
                    clip_model.encode_image(clean_clip_tensor), dim=-1
                )
                text_features = torch.nn.functional.normalize(
                    clip_model.encode_text(text), dim=-1
                )
            clip_prompt_values.extend(
                (marked_features * text_features).sum(dim=-1).float().cpu().tolist()
            )
            clip_preservation_values.extend(
                (marked_features * clean_features).sum(dim=-1).float().cpu().tolist()
            )

            coco = torch.stack(
                [_image_tensor(records[index]["coco"], (299, 299)) for index in indices]
            ).to(device)
            clean_299 = torch.nn.functional.interpolate(
                clean, size=(299, 299), mode="bilinear", align_corners=False
            )
            marked_299 = torch.nn.functional.interpolate(
                marked, size=(299, 299), mode="bilinear", align_corners=False
            )
            fid_coco.update(coco, real=True)
            fid_coco.update(marked_299, real=False)
            fid_clean.update(clean_299, real=True)
            fid_clean.update(marked_299, real=False)
            processed += len(indices)
            if processed % 400 == 0 or processed == len(records):
                print(
                    f"stage=quality method={method_name} completed={processed}/{len(records)}",
                    flush=True,
                )

        for index, record in enumerate(records):
            per_image_rows.append(
                {
                    "method": method_name,
                    "global_ordinal": record["global_ordinal"],
                    "image_id": record["image_id"],
                    "psnr": psnr_values[index],
                    "ssim": ssim_values[index],
                    "lpips": lpips_values[index],
                    "clip_prompt": clip_prompt_values[index],
                    "clip_clean_cosine": clip_preservation_values[index],
                }
            )
        finite_psnr = np.asarray(psnr_values, dtype=np.float64)
        finite_psnr = finite_psnr[np.isfinite(finite_psnr)]
        results[method_name] = {
            "sample_count": len(records),
            "psnr_mean": float(np.mean(finite_psnr)) if finite_psnr.size else None,
            "ssim_mean": float(np.mean(ssim_values)),
            "lpips_mean": float(np.mean(lpips_values)),
            "clip_prompt_mean": float(np.mean(clip_prompt_values)),
            "clip_clean_cosine_mean": float(np.mean(clip_preservation_values)),
            "fid_coco": float(fid_coco.compute().item()),
            "fid_clean_watermark": float(fid_clean.compute().item()),
        }
        del fid_coco, fid_clean
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"stage=quality method_complete={method_index + 1}/{len(method_names)}", flush=True)

    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(records),
        "split": "test",
        "methods": results,
        "definitions": {
            "psnr_ssim_lpips": "paired clean generated image versus watermarked image",
            "clip_prompt": "OpenCLIP ViT-B-32 image-text cosine using the generation prompt",
            "clip_clean_cosine": "OpenCLIP image cosine between paired clean and watermarked images",
            "fid_coco": "FID between paired COCO source photographs and generated/watermarked images",
            "fid_clean_watermark": "FID between clean generated and watermarked image distributions",
        },
        "clip_checkpoint": str(clip_checkpoint),
        "fid_note": "Computed on the 4000 held-out test hosts; calibration hosts are excluded.",
    }
    temporary = output_dir / "quality_summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, output_dir / "quality_summary.json")
    fields = [
        "method",
        "sample_count",
        "psnr_mean",
        "ssim_mean",
        "lpips_mean",
        "clip_prompt_mean",
        "clip_clean_cosine_mean",
        "fid_coco",
        "fid_clean_watermark",
    ]
    with (output_dir / "quality_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method_name in method_names:
            writer.writerow({"method": method_name, **results[method_name]})
    with gzip.open(output_dir / "quality_per_image.csv.gz", "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image_rows[0]))
        writer.writeheader()
        writer.writerows(per_image_rows)
    marker.write_text("complete\n", encoding="utf-8")
    print(f"completed: {output_dir}", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--coco-images", type=Path, required=True)
    parser.add_argument("--ctqim-dir", type=Path, required=True)
    parser.add_argument("--clip-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(
        baseline_run=args.baseline_run,
        coco_images=args.coco_images,
        ctqim_dir=args.ctqim_dir,
        clip_checkpoint=args.clip_checkpoint,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
