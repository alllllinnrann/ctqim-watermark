# C-TQIM

C-TQIM writes a fixed-key pilot watermark into the final SD3.5 Medium latent and detects its presence from an RGB image with one frozen VAE encode. This repository provides a single-image embed/detect interface and an end-to-end command that creates the calibrated key, locks a clean-image threshold, runs 13 image conditions, and writes AUC/TPR/FPR and PSNR results.

[Download the anonymous source archive](https://anonymous.4open.science/r/ctqim-watermark-26B5/). Extract it and run the commands below from its root directory. The anonymous page provides an archive, not a Git clone endpoint.

## Requirements

- Python 3.10+ and a CUDA-capable GPU for practical generation. The full research-scale run is a long GPU experiment; the included 20-host example is a functional demonstration, not a statistical reproduction of the paper numbers.
- [Stability AI's official SD3.5 Medium Diffusers model](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium). Accept the model's access terms on Hugging Face and download its complete repository to a local directory. C-TQIM does not redistribute model weights.
- A CUDA-compatible PyTorch build. Select the matching command at [PyTorch Get Started](https://pytorch.org/get-started/locally/), then install this package:

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows PowerShell: .venv\Scripts\Activate.ps1
# Install a CUDA-compatible PyTorch build using the PyTorch selector first.
python -m pip install -e ".[reproduce]"
python -m ctqim --help
```

If you use the Hugging Face CLI to obtain the model after accepting its terms:

```bash
python -m pip install huggingface_hub
hf auth login
hf download stabilityai/stable-diffusion-3.5-medium --local-dir ./models/sd35-medium
```

Use the path containing `model_index.json` as `--model`. The code loads local files only and never downloads model weights implicitly. The model is large; allow sufficient disk space and GPU memory. CPU mode exists for debugging but is impractical for the full evaluation.

## One-command demonstration: generate calibration files and results

The included manifest has four offline hosts, eight threshold hosts, and eight test hosts. Run a reduced eight-pilot, 32-candidate check:

```bash
python -m ctqim.reproduce \
  --model ./models/sd35-medium \
  --manifest examples/prompts_demo.json \
  --output outputs/demo \
  --candidate-count 32 --pilots 8
```

In PowerShell, put the command on one line instead of using the Bash backslashes. The command resumes completed host caches if interrupted. Completion is marked by `outputs/demo/EVALUATION_COMPLETE`.

The command produces:

| File | Meaning |
|---|---|
| `outputs/demo/deployment_qim.npz` | Carrier indices, identity correction, steps, dither, and fixed pilot symbols generated from the offline hosts |
| `outputs/demo/threshold_locked.json` | One clean-only threshold from the validation hosts across all 13 conditions |
| `outputs/demo/summary.json` | Test macro AUC/TPR/FPR, worst-condition values, per-condition metrics, and identity PSNR |
| `outputs/demo/metrics.csv` and `scores.npz` | Per-condition metrics and raw validation/test scores |
| `outputs/demo/hosts/` | Clean/watermarked RGB and original/written terminal latents |
| `outputs/demo/ranking_diagnostics.npz` | RGB cost, fixed Identity parameters, allowed-condition MSE/bias, worst MSE and ranking arrays |

The 8-image threshold split is too small to estimate a 1% FPR reliably. The demonstration verifies the pipeline and file formats; its percentages should not be quoted as paper results.

## Embed and detect an image using the generated files

```bash
python -m ctqim embed \
  --model ./models/sd35-medium \
  --key outputs/demo/deployment_qim.npz \
  --prompt "A cat sitting on a wooden table" --seed 42 \
  --output outputs/demo/cat_watermarked.png

python -m ctqim detect \
  --model ./models/sd35-medium \
  --key outputs/demo/deployment_qim.npz \
  --threshold-config outputs/demo/threshold_locked.json \
  --image outputs/demo/cat_watermarked.png
```

`detect` prints JSON with `score`, `threshold`, and `watermarked`. Detection is fixed-key presence testing; the pilots are not a 144-bit arbitrary user message. For an existing source terminal latent, replace `--prompt` with `--terminal path/to/terminal.npz`; that NPZ must contain a `terminal` array of shape `[1,16,128,128]`.

## Evaluate with your own prompts

Create a JSON manifest with three disjoint lists. Every row contains a prompt and nonnegative integer seed:

```json
{
  "offline": [{"prompt": "A red fox in a forest", "seed": 101}],
  "validation": [{"prompt": "A sailboat on a lake", "seed": 202}],
  "test": [{"prompt": "A cat on a sofa", "seed": 303}]
}
```

The shown shape illustrates the format; a real run requires at least three offline rows. The code rejects duplicate prompt/seed pairs across splits. For the full 144-pilot, 256-candidate setting, use a substantial independent offline set, validation set, and test set. The research-scale protocol used 200 offline hosts, 1,000 clean threshold hosts, and 4,000 test hosts. Provide your manifest and run:

```bash
python -m ctqim.reproduce \
  --model ./models/sd35-medium \
  --manifest path/to/your_manifest.json \
  --output outputs/full \
  --candidate-count 256 --pilots 144 --tau 1.6 --target-fpr 0.01
```

The offline stage generates clean source latents and all attacked clean observations. It fits the fixed identity VAE correction, estimates the RGB cost of each candidate by symmetric `0.25 × source_std` probes on up to four offline hosts, ranks the 256 DCT directions by worst-condition deployment mean squared error times RGB cost, and exports `deployment_qim.npz`. The validation stage uses only clean images to set the conservative per-condition 1% thresholds and freezes their maximum. The test stage writes the watermark, applies Identity, JPEG 90/70/40, Resize 0.8/0.6/0.4, Blur 1/2/3, and RGB Gaussian Noise 0.01/0.02/0.04, then reports AUC, partial AUC≤1%, TPR, actual FPR, TP/FP, and paired identity PSNR.

For each allowed condition, the ranking error is `(observed - identity_beta) / identity_alpha - source`. MSE is the mean of its square with denominator N, without re-centering or per-attack affine refitting. The signed Identity gain is used for correction. Ranking is `RGB_cost × max_condition(MSE)`; there is no extra division by the QIM step. Source standard deviation separately uses `ddof=1` for `step = tau × source_std`. The QIM reader uses unsquared lattice distances and an unweighted pilot-aligned mean.

Experimental pilot and dither seeds default to **1201** and **337**, respectively, using NumPy `default_rng`. Symbols and fractions are generated for all 256 candidate IDs before gathering the selected ordered carriers. Shared candidate IDs therefore retain their symbols/fractions when rankings change; changing strength rescales the dither by the new step. These reproducible seeds are not a cryptographic key-generation scheme. Override them with `--pilot-seed` and `--dither-seed` if needed and recalibrate the threshold for the resulting key.

### Attack-family exclusion and cache compatibility

For the paper's exclusion protocol, add, for example, `--exclude-family blur` and use a separate output directory. Both carrier ranking and threshold selection then use Identity plus the other nine transformations; all 13 conditions are still evaluated and exported. The excluded validation-condition scores are diagnostic only and do not set the threshold. Other choices are `jpeg`, `resize`, and `noise`. This does not undo prior all-family development of the fixed pilot count and strength.

New runs record protocol version `fixed-identity-mse-candidate-key-v2`, seeds, candidate-ID binding, and calibration conditions. **Use a new output directory for runs created by older versions**: their seed/binding scheme differs, so their keys, thresholds and marked caches cannot be silently resumed. Existing explicit key files remain readable with `embed`/`detect` when paired with their own calibrated thresholds; they are not converted into new keys.

This is a fresh experiment generated from your prompt/seed manifest. Its exact numbers may differ from the paper's locked historical run because of host selection, model revision, PyTorch/CUDA, and numerical details. `--candidate-count` below 256 is intended only for quick checks, since it changes the candidate carrier pool.

## Reproduction boundaries

- The model path must be a full local Diffusers SD3.5 Medium repository. A VAE-only directory suffices for `detect`, but not for generation or the reproduction command.
- Every method uses one common threshold across its 13 test conditions. The requested 1% FPR is a validation target; report actual test FPR from `summary.json`.
- The full candidate probe decodes many images and the complete 13-condition evaluation encodes thousands more; plan for a long run and resume in the same output directory if interrupted.
- The released command reports PSNR, not LPIPS, CLIP, or FID. Those metrics are outside this standalone command.
- Fresh calibration selects carriers from the supplied offline data; it does not hard-code the paper's listed 144-carrier set or numeric threshold. Exact historical replication needs the corresponding frozen arrays and host records. The development-PSNR-matched control search and its bootstrap/marked-channel analysis are not automated by this standalone command.
- The tracked source and example manifests contain no private model paths or credentials. Locally generated outputs can contain your prompts and absolute model paths; inspect and anonymize them before sharing. Outputs, models and local environments are excluded from Git.
