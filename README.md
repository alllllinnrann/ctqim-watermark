# C-TQIM

C-TQIM (Cost-aware Terminal Quantization Index Modulation) embeds a keyed QIM
pilot into the terminal latent of a diffusion model before VAE decoding.

Detection only requires one VAE encode followed by analytic carrier projection.
No diffusion inversion is needed.

## Setup

```bash
git clone https://github.com/alllllinnrann/ctqim-watermark.git
cd ctqim-watermark

python -m venv .venv
source .venv/bin/activate            # Linux/macOS
# .venv\Scripts\Activate.ps1         # Windows PowerShell

python -m pip install --upgrade pip

# Install the appropriate PyTorch build for your CUDA environment first.
pip install torch torchvision

pip install -r requirements.txt
pip install -e .
```

For image-quality evaluation:

```bash
pip install -r requirements-quality.txt
```

The SD3.5 experiments use a local Diffusers-format Stable Diffusion 3.5 Medium
checkpoint. Set `model.path` in the YAML configuration files before running.

## Carrier calibration

The QIM writer and analytic lattice reader live in
`src/ctqim/injection/qim.py`. Deployment-consistent carrier selection is
implemented in `src/ctqim/experiments/deployment_ranking.py`.

For each candidate carrier, the D variant evaluates the attack observation
using the same identity-calibrated affine transform as the deployed reader:

```text
estimate = (observed - beta_identity) / alpha_identity
error = estimate - source
cost = rgb_cost * max_attack(mean_host(error ** 2))
```

This retains gain/offset drift and error bias. Only explicitly allowed attack
conditions enter selection. It does not change QIM modulation or lattice
scoring. The historical L ranking instead uses attack-specific regression
residuals; its results must not be relabeled as D results. The experiment
commands below retain their original configurations and are not implicitly
converted to D by this helper update.

## Tests

Run the CPU-side unit tests with:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Run experiment commands from the repository root.

Linux/macOS:

```bash
export PYTHONPATH=src
```

Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
```

## SD3.5 experiments

The main operating point uses 144 pilots with `tau=1.6`.

Run the experiments in the following order:

```bash
python -m ctqim.experiments.terminal_clean_roundtrip \
  --config configs/diagnostic/sd35_ctqim_clean_roundtrip_1000.yaml

python -m ctqim.experiments.terminal_clean_roundtrip \
  --config configs/diagnostic/sd35_ctqim_clean_roundtrip_test1000.yaml

python -m ctqim.experiments.terminal_quality_probe \
  --config configs/diagnostic/sd35_terminal_quality_probe_200.yaml

python -m ctqim.experiments.terminal_sd35_robustness_sweep \
  --config configs/diagnostic/sd35_ctqim_highpilot_sweep_test1000.yaml

python -m ctqim.experiments.terminal_sd35_locked_threshold_sweep \
  --config configs/diagnostic/sd35_ctqim_144p_tau1p6_locked_threshold_sweep_5000.yaml
```

Check the model, cache, and run-directory paths in the YAML files before
launching the experiments.

Use `--resume` for experiment runners that support resuming interrupted runs.

The robustness evaluation includes:

- identity
- JPEG quality 90 / 70 / 40
- resize scale 0.8 / 0.6 / 0.4
- Gaussian blur σ = 1 / 2 / 3
- Gaussian noise σ = 0.01 / 0.02 / 0.04

Small integration configurations are available under `configs/smoke/` and can
be used to verify the setup before running the full experiments.

## Repository layout

```text
src/ctqim/            C-TQIM implementation and experiment runners
configs/diagnostic/   report-scale experiment configurations
configs/smoke/        small integration configurations
scripts/              quality-image export helpers
tests/                unit tests
outputs/              experiment outputs
```
