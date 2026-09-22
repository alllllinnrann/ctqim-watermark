# C-TQIM

Core algorithms for Cost-aware Terminal Quantization Index Modulation.
C-TQIM writes a fixed keyed pilot into a diffusion model's terminal latent,
before VAE decoding. Detection uses one frozen VAE encode and analytic QIM
scoring; diffusion inversion is not required.

This is an algorithm library, not the research experiment suite. Model weights,
calibrated keys, generation, sweeps, attacks, benchmarks, and quality evaluation
are not bundled.

## Install

Download the source from the [anonymous repository](https://anonymous.4open.science/r/ctqim-watermark-26B5/)
and extract it into `ctqim-watermark`.

```bash
cd ctqim-watermark
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\Activate.ps1

# Install the PyTorch build appropriate for your CPU/CUDA environment first.
pip install torch
pip install -e .
```

Python 3.10+, NumPy, and PyTorch are required. Bring your own diffusion model
and VAE; Diffusers is not a dependency of the tensor-level algorithms.

## Write and read

This integration example assumes an existing terminal latent batch `terminal`
and calibrated configuration `key`. It does not generate calibration data.

```python
import numpy as np
import torch

from ctqim.injection import (
    make_low_frequency_dct_carriers, project_latents,
    qim_soft_scores, qim_transport,
)
from ctqim.experiments.deployment_ranking import identity_coordinates

# SD3.5 Medium: terminal [B, 16, 128, 128]; 256 candidate DCT directions.
pool = make_low_frequency_dct_carriers(*terminal.shape[1:], max_frequency=4)
carriers = pool[:, key["indices"]]
watermarked = qim_transport(
    terminal, carriers, key["pilot"],
    steps=key["steps"], dither=key["dither"],
)

# Decode watermarked with your frozen VAE and quantize to RGB.
# For detection, obtain observed through one posterior-mean VAE encode.
# Apply the same model scaling/shift convention to terminal and observed.
projection = project_latents(observed, carriers).detach().cpu().numpy()
estimate = identity_coordinates(projection, key["alpha"], key["beta"])
soft = qim_soft_scores(
    torch.from_numpy(estimate.astype(np.float32)),
    steps=key["steps"], dither=key["dither"],
)
score = (soft * torch.as_tensor(key["pilot"], dtype=soft.dtype)).mean(dim=1)
detected = score >= key["threshold"]
```

`key` contains ordered carrier indices, identity affine parameters `alpha` and
`beta`, positive per-carrier `steps`, `dither`, a fixed +/-1 `pilot`, and a
separately calibrated `threshold`. These must be fitted/frozen for your model;
arbitrary parameters do not reproduce the paper. The SD3.5 operating point
uses 144 carriers and `steps = 1.6 * source_std`. These are known pilots,
not a claim of 144-bit arbitrary payload capacity.

The writer uses lattices `d + Delta * Z` and `d + Delta/2 + Delta * Z`.
Scores favor the +1 lattice; align them with the pilot before averaging.
Calibrate the threshold on held-out clean scores, not the test set.
A target calibration FPR does not guarantee test FPR.

## Deployment-consistent selection

```python
from ctqim.experiments.deployment_ranking import rank_deployment

indices, costs = rank_deployment(
    source, observations, alpha, beta, rgb_cost,
    allowed=["identity", "jpeg", "blur"], count=144,
)
```

`source` is an [N, K] array of clean terminal projections. `observations` maps
condition names to matching [N, K] encoded projections. Identity round trips
provide `alpha` and `beta`; `rgb_cost` holds per-direction RGB distortion costs.
This helper consumes offline measurements; it does not generate them or fit
the affine parameters.

The D ranking preserves bias using the deployed identity transform:

```text
estimate = (observed - beta_identity) / alpha_identity
error = estimate - source
cost = rgb_cost * max_allowed_condition(mean_host(error ** 2))
```

Only allowed conditions enter selection. Historical L ranking instead uses
attack-specific regression residuals; L results must not be relabeled as D.

## Core files

```text
src/ctqim/injection/qim.py                  QIM writer and lattice scoring
src/ctqim/injection/gaussian_transport.py   Carriers and latent projection
src/ctqim/experiments/deployment_ranking.py Identity transform and D ranking
```

Package initializers and installation metadata complete the dependency closure.
The carrier module retains its existing helpers to preserve implementation
compatibility. Historical runners/configurations remain in Git history, not
in this release.
