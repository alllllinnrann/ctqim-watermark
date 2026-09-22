# C-TQIM

## About

C-TQIM is an AI-generated image watermarking method with terminal-latent
embedding and inversion-free detection.

[Anonymous repository](https://anonymous.4open.science/r/ctqim-watermark-26B5/)

## Get started

Download the source from the anonymous repository above and extract it into
`ctqim-watermark`. The anonymous page is not a Git clone endpoint.

```bash
cd ctqim-watermark
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install torch
pip install -e ".[image]"
```

Requires Python 3.10+, a local SD3.5 Medium model, a calibrated watermark key
(`deployment_qim.npz`), and its locked detection threshold (`threshold_locked.json`).
Model weights and calibration files are not included in this repository.
Replace the paths below with your own files.

Generate a watermarked image:

```bash
python -m ctqim embed --model /path/to/sd35-medium --key /path/to/deployment_qim.npz --prompt "A cat sitting on a wooden table" --seed 42 --output watermarked.png
```

Detect the watermark (one VAE encode; prints the score and decision):

```bash
python -m ctqim detect --model /path/to/sd35-medium --key /path/to/deployment_qim.npz --threshold-config /path/to/threshold_locked.json --image watermarked.png
```

Use `--terminal /path/to/terminal.npz` instead of `--prompt` to watermark an
existing terminal latent. The SD3.5 commands use 1024x1024 images and default
to CUDA; use `--device cpu` if needed. Run `python -m ctqim --help` for options.
