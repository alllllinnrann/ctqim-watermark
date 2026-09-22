# C-TQIM

## About

C-TQIM is an AI-generated image watermarking method with terminal-latent
embedding and inversion-free detection.

[Anonymous repository](https://anonymous.4open.science/r/ctqim-watermark-26B5/)

## Get started

Download the source from the anonymous page above, or clone a Git mirror
(replace `<git-url>` with its Git clone URL):

```bash
git clone <git-url> ctqim-watermark
cd ctqim-watermark
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install torch
pip install -e .
```

Requires Python 3.10+. Run this minimal latent-space example in Python:

```python
import torch
from ctqim.injection import (
    make_low_frequency_dct_carriers, qim_transport, source_qim_symbols,
)

latent = torch.randn(1, 1, 8, 8)
carriers = make_low_frequency_dct_carriers(1, 8, 8, max_frequency=2)
pilot = torch.tensor([1, -1, 1, -1])
marked = qim_transport(latent, carriers, pilot, steps=1.6)
print(source_qim_symbols(marked, carriers, steps=1.6))
```

This checks the core writer/reader on a synthetic latent. Image-level use
requires your diffusion model, VAE, and calibrated watermark parameters.
