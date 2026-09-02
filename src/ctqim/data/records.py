"""Filesystem records used by small and formal C-TQIM experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def save_images(images: Sequence[Image.Image], paths: Sequence[str | Path]) -> None:
    if len(images) != len(paths):
        raise ValueError("image and path counts differ")
    for image, path in zip(images, paths, strict=True):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target)

