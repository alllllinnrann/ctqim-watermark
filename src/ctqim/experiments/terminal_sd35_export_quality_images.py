"""Export held-out C-TQIM PNGs for baseline-matched image-quality evaluation."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from ctqim.attacks import parse_attacks
from ctqim.injection.gaussian_transport import make_low_frequency_dct_carriers

from .config import load_yaml, require
from .terminal_blur2_spatial import _write_images
from .terminal_sd35_baseline_matched import _load_baseline_records, _reference_images
from .terminal_sd35_locked_threshold_sweep import _generate_terminal, _load_frozen
from .terminal_sd35_robustness_sweep import _runtime


def _save_png(image: Image.Image, path: Path, *, compress_level: int) -> None:
    temporary = path.with_suffix(".tmp")
    image.convert("RGB").save(
        temporary,
        format="PNG",
        compress_level=int(compress_level),
    )
    os.replace(temporary, path)


def run(
    config: dict[str, Any],
    *,
    output_dir: Path,
    chunk_size: int,
    compress_level: int,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir.parent.parent / "QUALITY_IMAGES_COMPLETE"
    if marker.is_file():
        print(f"completed: {output_dir}", flush=True)
        return output_dir

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    attacks = parse_attacks(require(config, "attacks", "items"))
    writer, _unused_thresholds, verification = _load_frozen(config, attacks)
    records = [
        record for record in _load_baseline_records(config) if record["split"] == "test"
    ]
    runtime = _runtime(config)
    batch_size = int(require(config, "runtime", "batch_size"))
    maximum = int(require(config, "carrier", "max_frequency"))
    include_dc = bool(require(config, "carrier", "include_dc"))
    shape = [int(value) for value in require(config, "model", "latent_shape")]
    carriers = make_low_frequency_dct_carriers(
        *tuple(shape), maximum, include_dc=include_dc
    ).numpy()[:, writer["indices"]]

    began = time.perf_counter()
    for start in range(0, len(records), int(chunk_size)):
        chunk = records[start : start + int(chunk_size)]
        paths = [
            output_dir / f"{int(record['global_ordinal']):06d}.png" for record in chunk
        ]
        if all(path.is_file() for path in paths):
            print(f"stage=quality_export cached={min(start + len(chunk), len(records))}/{len(records)}", flush=True)
            continue
        terminal = _generate_terminal(
            runtime,
            chunk,
            latent_shape=shape,
            batch_size=batch_size,
        )
        clean_images = _reference_images(chunk)
        written = _write_images(
            runtime,
            terminal,
            clean_images,
            carriers=carriers,
            pilot=writer["pilot"],
            steps=writer["steps"],
            dither=writer["dither"],
            batch_size=batch_size,
        )
        for image, path in zip(written["images"], paths, strict=True):
            if not path.is_file():
                _save_png(image, path, compress_level=compress_level)
        print(f"stage=quality_export completed={min(start + len(chunk), len(records))}/{len(records)}", flush=True)

    count = sum(path.is_file() for path in output_dir.glob("*.png"))
    if count != len(records):
        raise RuntimeError(f"exported {count} PNGs, expected {len(records)}")
    manifest = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(records),
        "split": "test",
        "output_dir": str(output_dir),
        "elapsed_seconds": float(time.perf_counter() - began),
        "filename": "six-digit global_ordinal from the baseline host manifest",
        "writer": verification,
    }
    (output_dir.parent.parent / "quality_image_export.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    marker.write_text("complete\n", encoding="utf-8")
    print(f"completed: {output_dir}", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--compress-level", type=int, default=3)
    args = parser.parse_args()
    run(
        load_yaml(args.config),
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        compress_level=args.compress_level,
    )


if __name__ == "__main__":
    main()
