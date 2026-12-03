# Installation and usage

## Install

```bash
pip install -e .
```

The score estimator needs only NumPy and SciPy. For image encoding, install the original model's dependencies and obtain its released checkpoint separately. In particular, `OpenPIReader` uses the JAX version of [OpenPI](https://github.com/Physical-Intelligence/openpi), including its PaliGemma tokenizer. Use the OpenPI environment compatible with your checkpoint. The PyTorch training example uses OpenPI's native PyTorch model (including the required transformers replacement). OpenVLA and the visual controls accept caller-loaded Hugging Face models and processors. Install `pip install -e ".[openvla]"` in a separate environment for the original OpenVLA-7B processor/model (Transformers 4.40.1); do not mix it with OpenPI's patched Transformers environment. `pip install -e ".[visual]"` supplies the image-model dependencies.

## Estimate progress

Given a matrix of frozen features from one successful rollout, and the original observation indices:

```python
from pivot import fit_reference, score_features

fit = fit_reference(reference_features, source_indices=reference_indices)
assert fit.status == "ok", fit.reason
score = score_features(fit, query_features)
print(score.progress)
```

`score.phase`, `score.log_strength`, and `score.progress` are the phase-only, density-only, and full PIVOT readouts. Score values are not clipped to [0, 1]. The calibration never uses the query. A reference with no eligible anchors is unidentified; a numerically unresolved fit is reported rather than silently substituted with another method.

To encode an observation sequence with a local π₀.₅ JAX checkpoint:

```python
from pivot.openpi_reader import OpenPIReader
reader = OpenPIReader("/path/to/pi05_base", layer=13)
features = reader.encode(front_images, wrist_images, "pick up the bowl")
```

Use `pi05=False` for a compatible π₀ checkpoint. For LIBERO scoring, use `OpenPIReader(..., layer=15, layer_only=True)` or `--layer-only` in the image-encoding CLI; this preserves the native single-layer readout. For OXE layer comparisons, the default full-stack readout matches the original evaluation. Images are aligned RGB uint8 arrays; the same instruction and camera convention must be used for both reference and queries. A missing wrist stream can be passed as `None` (masked camera slot). The included OpenVLA adapter takes a caller-loaded model and native processor. For OXE reproduction, `encode_openvla_batch` reads all 24 sampled observations per trajectory (matching the original native batch). `encode_openvla` is the single-observation convenience interface. See `pivot/encoders/visual.py` for SigLIP and DINOv2 comparison features.

### Small examples

These use invented features or a toy simulator to demonstrate the interfaces, not to report experimental results.

```bash
python examples/use_action_selection.py
python examples/use_bc_weights.py
```

For your own images, create an NPZ containing `image` (N x H x W x 3, uint8), `wrist_image` (optional), `prompt` (scalar Unicode), and `controls` or `source_indices` if available. Sample OXE-style reference nodes with `--uniform 24`; for a control-aligned reference, use actual times and the five-control cadence.

```bash
python examples/score_images.py ref_images.npz ref.npz --checkpoint /path/to/pi05_base --layer 13 --uniform 24
python examples/score_images.py query_images.npz query.npz --checkpoint /path/to/pi05_base --layer 13
python examples/score_features.py ref.npz query.npz --output progress.npz
```

The reference and query feature NPZ files contain `features` and `source_indices`. If using your own feature extractor, a plain `queries.npy` is also accepted by `score_features.py`.
