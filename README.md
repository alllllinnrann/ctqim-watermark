# C-TQIM

C-TQIM (Cost-aware Terminal Quantization Index Modulation) writes a keyed QIM
pilot into the terminal latent of a diffusion model, immediately before VAE
decoding. Detection uses one VAE encode, analytic carrier projection, and a
clean-calibrated threshold; diffusion inversion is not required.

This private repository contains the implementation, fixed experiment
configurations, launch helpers, and tests. Model weights, datasets, baseline
repositories, generated images, caches, and experiment outputs are not
included.

## Setup

```bash
git clone https://github.com/alllllinnrann/ctqim-watermark.git
cd ctqim-watermark

python -m venv .venv
source .venv/bin/activate            # Linux/macOS
# .venv\Scripts\Activate.ps1         # Windows PowerShell

python -m pip install --upgrade pip
# Install a CUDA-compatible PyTorch build for the target machine first.
pip install torch torchvision
pip install -r requirements.txt
pip install -e .
```

Optional image-quality evaluation dependencies:

```bash
pip install -r requirements-quality.txt
```

The experiments expect a local Diffusers-format Stable Diffusion 3.5 Medium
directory. Change `model.path` in the selected YAML file to that directory.
Configurations that compare against other watermark baselines also require
their external run directory; change `baseline_run_dir` accordingly.

## Checks

CPU-side algebra and metric tests:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

All experiment commands are run from the repository root. On Linux/macOS:

```bash
export PYTHONPATH=src
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

## SD3.5 reproduction

The frozen formal operating point is 144 pilots with `tau=1.6`. The complete
from-scratch sequence is:

```bash
python -m owt.experiments.terminal_clean_roundtrip \
  --config configs/diagnostic/sd35_ctqim_clean_roundtrip_1000.yaml

python -m owt.experiments.terminal_clean_roundtrip \
  --config configs/diagnostic/sd35_ctqim_clean_roundtrip_test1000.yaml

python -m owt.experiments.terminal_quality_probe \
  --config configs/diagnostic/sd35_terminal_quality_probe_200.yaml

python -m owt.experiments.terminal_sd35_robustness_sweep \
  --config configs/diagnostic/sd35_ctqim_highpilot_sweep_test1000.yaml

python -m owt.experiments.terminal_sd35_locked_threshold_sweep \
  --config configs/diagnostic/sd35_ctqim_144p_tau1p6_locked_threshold_sweep_5000.yaml
```

Before running, verify every input path in the five YAML files. Runs are
restartable with `--resume` where the command supports it. The formal attack
suite contains identity, JPEG 90/70/40, resize 0.8/0.6/0.4, Gaussian blur
1/2/3, and Gaussian noise 0.01/0.02/0.04.

For the same-host comparison used with the eight external baselines, run:

```bash
python -m owt.experiments.terminal_sd35_baseline_matched \
  --config configs/diagnostic/sd35_ctqim_144p_tau1p6_baseline_matched_5000.yaml
```

The corresponding smoke configurations are under `configs/smoke/`. They still
require the model and any referenced upstream cache/frozen-run paths, but use
small host counts to validate integration before a long run.

## Repository layout

```text
src/owt/             C-TQIM implementation and experiment runners
configs/diagnostic/  fixed report-scale experiment definitions
configs/smoke/       small integration configurations
scripts/             optional quality-image export helpers
tests/               CPU-side unit tests
```

Outputs are written below `outputs/` and are intentionally ignored by Git.
