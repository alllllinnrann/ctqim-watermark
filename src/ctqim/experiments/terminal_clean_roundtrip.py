"""Restartable clean terminal-latent and VAE round-trip cache builder."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ctqim.models.sd15 import SD15Runtime, make_initial_latents
from ctqim.models.sd35 import SD35Runtime

from .config import load_yaml, require
from .terminal_qim import _records


def _runtime(config: dict[str, Any]) -> SD15Runtime | SD35Runtime:
    model = require(config, "model")
    runtime = require(config, "runtime")
    architecture = str(model.get("architecture", "sd15"))
    cls = SD35Runtime if architecture == "sd35" else SD15Runtime
    return cls.load(
        model_path=require(model, "path"),
        device=require(runtime, "device"),
        dtype=require(runtime, "dtype"),
        resolution=int(require(model, "resolution")),
        steps=int(require(model, "num_inference_steps")),
        guidance_scale=float(require(model, "guidance_scale")),
        feature_pool_size=int(require(config, "reader", "feature_pool_size")),
        use_fp16_variant=bool(require(model, "use_fp16_variant")),
    )


def _chunk_path(directory: Path, split: str, start: int, stop: int) -> Path:
    return directory / f"{split}_{start:05d}_{stop:05d}.npz"


def _write_chunk(path: Path, terminal: np.ndarray, observation: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, terminal=terminal, observation=observation)
    os.replace(temporary, path)


def run(config: dict[str, Any], *, resume: bool = False) -> Path:
    run_dir = Path(require(config, "experiment", "output_root")) / str(
        require(config, "experiment", "name")
    )
    if run_dir.exists() and not resume:
        raise FileExistsError(f"run directory exists: {run_dir}")
    chunk_dir = run_dir / "cache" / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    resolved = run_dir / "config.resolved.json"
    if resolved.exists():
        if json.loads(resolved.read_text(encoding="utf-8")) != config:
            raise ValueError("resume config differs from existing config")
    else:
        resolved.write_text(json.dumps(config, indent=2), encoding="utf-8")

    seed = int(require(config, "experiment", "seed"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    runtime = _runtime(config)
    shape = tuple(int(value) for value in require(config, "model", "latent_shape"))
    batch_size = int(require(config, "runtime", "batch_size"))
    chunk_size = int(require(config, "runtime", "chunk_size"))
    prompt_seed = int(require(config, "experiment", "prompt_seed"))
    split_seed = seed + 101
    splits = {name: int(value) for name, value in require(config, "splits").items()}
    offset = 0
    paths: dict[str, list[Path]] = {}
    began = time.perf_counter()
    for split, count in splits.items():
        records = _records(
            split, count, seed=split_seed, prompt_seed=prompt_seed, offset=offset
        )
        offset += count
        paths[split] = []
        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            path = _chunk_path(chunk_dir, split, start, stop)
            paths[split].append(path)
            if path.exists():
                print(f"stage={split} cached={stop}/{count}", flush=True)
                continue
            terminal_parts: list[np.ndarray] = []
            observation_parts: list[np.ndarray] = []
            for batch_start in range(start, stop, batch_size):
                batch_stop = min(batch_start + batch_size, stop)
                batch = records[batch_start:batch_stop]
                source = make_initial_latents(
                    [int(item["seed"]) for item in batch],
                    channels=shape[0], height=shape[1], width=shape[2],
                )
                terminal = runtime.denoise_to_terminal_latents(
                    [str(item["prompt"]) for item in batch], source
                )
                images, _ = runtime.decode_terminal_latents(terminal)
                observation, _ = runtime.encode_features(images)
                terminal_parts.append(terminal.numpy().astype(np.float32, copy=False))
                observation_parts.append(observation.numpy().astype(np.float32, copy=False))
            _write_chunk(path, np.concatenate(terminal_parts), np.concatenate(observation_parts))
            print(f"stage={split} completed={stop}/{count}", flush=True)

    cache_values: dict[str, np.ndarray] = {}
    for split, split_paths in paths.items():
        terminal_parts, observation_parts = [], []
        for path in split_paths:
            with np.load(path, allow_pickle=False) as values:
                terminal_parts.append(values["terminal"])
                observation_parts.append(values["observation"])
        cache_values[f"{split}_terminal"] = np.concatenate(terminal_parts)
        observation = np.concatenate(observation_parts)
        cache_values[f"{split}_observation"] = observation
        cache_values[f"{split}_identity_observation"] = observation
    cache_path = run_dir / "cache" / "clean_terminal_roundtrip.npz"
    with cache_path.open("wb") as handle:
        np.savez_compressed(handle, **cache_values)
    summary = {
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(time.perf_counter() - began),
        "model": require(config, "model"),
        "runtime": require(config, "runtime"),
        "splits": splits,
        "cache": str(cache_path),
        "arrays": {key: list(value.shape) for key, value in cache_values.items()},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "EVALUATION_COMPLETE").write_text("completed\n", encoding="utf-8")
    print(f"completed: {run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(load_yaml(args.config), resume=args.resume)


if __name__ == "__main__":
    main()

