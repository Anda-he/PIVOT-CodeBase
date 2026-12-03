# PIVOT

**Reference-Calibrated Progress from Vision–Language–Action Representations**

PIVOT estimates fine-grained task progress from a frozen vision–language–action (VLA) model and one successful demonstration. It combines task phase with reference matching strength, without training a separate reward model.

<p align="center">
  <img src="assets/overview.png" alt="PIVOT method: reference-only calibration, phase estimation and matching strength" width="100%">
</p>

## Results

| Method | OXE VOC ↑ | LIBERO local progress accuracy ↑ |
|---|---:|---:|
| TOPReward | 0.798 | 64.6% |
| Robometer | 0.840 | 65.6% |
| **PIVOT (π₀.₅)** | **0.892** | **87.4%** |

The same progress estimator improves simulated action selection and provides feedback for offline reward-weighted behavior cloning.

## Quick start

Run PIVOT on a real robot trajectory from Open X-Embodiment using the included frozen π₀.₅ features. No GPU or model download is needed.

```bash
git clone https://github.com/Anda-he/PIVOT-CodeBase.git
cd PIVOT-CodeBase
pip install -e ".[plot]"
python examples/quickstart.py
```

<p align="center">
  <img src="assets/demo_progress.png" alt="PIVOT progress estimated along an actual cup-stacking trajectory" width="65%">
</p>

The demo saves a progress curve and CSV. See [demo data](assets/README.md) for the source.

## Usage

Given frozen features from one successful reference and a new trajectory:

```python
from pivot import fit_reference, score_features

fit = fit_reference(reference_features, source_indices=reference_indices)
assert fit.status == "ok", fit.reason
progress = score_features(fit, query_features).progress
```

PIVOT supports π₀, π₀.₅ and OpenVLA. See [installation and usage](docs/usage.md) for image encoding and custom observations.

## Reproduce the experiments

| Experiment | Entry point |
|---|---|
| Temporal progress (OXE) | [evaluate_temporal.py](examples/evaluate_temporal.py) |
| Local progress (LIBERO) | [evaluate_local.py](examples/evaluate_local.py) |
| Action selection | [run_libero.py](examples/run_libero.py) |
| Reward-weighted BC | [prepare_bc_weights.py](examples/prepare_bc_weights.py), [train_bc.py](examples/train_bc.py) |

See [reproduction](docs/reproduction.md) for data, checkpoints and settings. The paper configurations are in [configs/](configs/).

## Acknowledgements

PIVOT uses [OpenPI](https://github.com/Physical-Intelligence/openpi), [OpenVLA](https://github.com/openvla/openvla), [Open X-Embodiment](https://robotics-transformer-x.github.io/) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).

## License

The PIVOT code is released under the [MIT License](LICENSE). Third-party data
and models retain their original licenses; see [demo data](assets/README.md).
