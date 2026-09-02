"""Package the same 20 held-out hosts for clean and all watermark methods."""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path


METHODS = (
    ("00_clean", "clean"),
    ("01_gaussian_shading", "gaussian_shading"),
    ("02_hsqr", "hsqr"),
    ("03_hstr", "hstr"),
    ("04_prc", "prc"),
    ("05_ringid", "ringid"),
    ("06_tree_ring", "tree_ring"),
    ("07_trustmark_p", "trustmark_p"),
    ("08_wind", "wind"),
    ("09_ctqim_144p_tau1p6", "ctqim_144p_tau1p6"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--ctqim-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()

    records = []
    for shard_dir in sorted((args.baseline_run / "latent").glob("shard_*_start_*")):
        manifest = json.loads((shard_dir / "host_manifest.json").read_text(encoding="utf-8"))
        trustmark_dir = args.baseline_run / "trustmark" / shard_dir.name / "quality_images" / "trustmark_p"
        for item in manifest:
            if item["split"] != "test":
                continue
            local_ordinal = int(item["ordinal"])
            global_ordinal = int(item["global_ordinal"])
            root = shard_dir / "quality_images"
            paths = {
                "clean": root / "clean" / f"{local_ordinal:06d}.png",
                "gaussian_shading": root / "gaussian_shading" / f"{local_ordinal:06d}.png",
                "hsqr": root / "hsqr" / f"{local_ordinal:06d}.png",
                "hstr": root / "hstr" / f"{local_ordinal:06d}.png",
                "prc": root / "prc" / f"{local_ordinal:06d}.png",
                "ringid": root / "ringid" / f"{local_ordinal:06d}.png",
                "tree_ring": root / "tree_ring" / f"{local_ordinal:06d}.png",
                "wind": root / "wind" / f"{local_ordinal:06d}.png",
                "trustmark_p": trustmark_dir / f"{local_ordinal:06d}.png",
                "ctqim_144p_tau1p6": args.ctqim_dir / f"{global_ordinal:06d}.png",
            }
            records.append({**item, "paths": paths})
    records.sort(key=lambda item: int(item["global_ordinal"]))
    records = records[: int(args.count)]
    if len(records) != int(args.count):
        raise ValueError(f"found {len(records)} test hosts, expected {args.count}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_rows = []
    for sample_index, record in enumerate(records, start=1):
        global_ordinal = int(record["global_ordinal"])
        filename = f"sample_{sample_index:02d}_global_{global_ordinal:06d}.png"
        for folder, method in METHODS:
            source = Path(record["paths"][method])
            if not source.is_file():
                raise FileNotFoundError(source)
            destination_dir = args.output_dir / folder
            destination_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination_dir / filename)
        manifest_rows.append(
            {
                "sample_index": sample_index,
                "global_ordinal": global_ordinal,
                "image_id": int(record["image_id"]),
                "seed": int(record["seed"]),
                "prompt": str(record["prompt"]),
                "filename": filename,
            }
        )
    (args.output_dir / "sample_manifest.json").write_text(
        json.dumps(
            {
                "count_per_folder": len(records),
                "folders": dict(METHODS),
                "same_hosts_across_folders": True,
                "samples": manifest_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    archive = args.output_dir.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(args.output_dir, arcname=args.output_dir.name)
    print(archive)


if __name__ == "__main__":
    main()
