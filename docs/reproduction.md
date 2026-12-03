# Reproducing the experiments

## Action selection

`pivot/action_selection.py` implements the 16-candidate, five-control simulator preview used in the paper. Each candidate is previewed from the same saved state. The chosen prefix is executed only after restoring that state. Base and Random skip previews. The actor receives explicit Gaussian noise; the seed recipe and candidate noise scales follow Appendix C/E.

An adapter for LIBERO and LIBERO-PRO is included. It requires a compatible installation of the simulator, its assets, OpenPI and a released actor checkpoint. The reference feature file must be for the same task and actual scoring checkpoint. LIBERO uses the RLinf few-shot actor, while LIBERO-PRO uses the official full-data `pi05_libero` actor; both use the latter as the PIVOT scorer at layer 15.

```bash
python examples/run_libero.py --suite libero_spatial --task 0 --initialization 5 \
  --actor /path/to/RLinf-Pi05-LIBERO-SFT --scorer /path/to/pi05_libero \
  --reference ref.npz --selector pivot --benchmark libero --seed 7
```

For SWAP-POSITION, use the corresponding `_swap` suite in a LIBERO-PRO installation and set `--benchmark libero-pro --seed 2026101907`. Use `--selector base` or `--selector random` for these controls. The simulator adapter targets the robosuite/MuJoCo API exposing `sim.data._data`; test snapshot restoration when using another simulator version. A simulator preview cannot be directly substituted with physical robot execution.

## Offline reward-weighted BC

`pivot/weighting.py` implements the paper's task-wide local progress weights and future-stage allocation. Feed it features from full recorded training rollouts on a five-control grid, plus the successful task reference. It returns one positive weight per ten-control action chunk. `usable_reference_nodes` permits the original last-node exclusion for future-stage construction, without changing the progress estimator.

```python
from pivot.weighting import compute_bc_weights
weights = compute_bc_weights(fit, rollout_features)
```

`examples/prepare_bc_weights.py` accepts a JSON manifest for one task and writes `rollout_0`, `rollout_1`, etc. arrays in order. Convert the corresponding arrays to NPY files to use in `examples/prepare_bc_cache.py`. This script turns a manifest of recorded LIBERO episodes into normalized OpenPI training chunks. `examples/train_bc.py` updates the LoRA text and action-expert adapters using those weights; `--uniform` provides the uniform BC control. To use native TOPReward weighting, compute its raw prefix scores and use `topreward_weights`.

```bash
python examples/prepare_bc_weights.py task.json chunk_weights.npz
python examples/prepare_bc_cache.py training_episodes.json /path/to/RLinf-Pi05-LIBERO-SFT data/train
python examples/train_bc.py /path/to/RLinf-Pi05-LIBERO-SFT data/train outputs/adapters.pt --seed 7
```

The prepared cache holds `image.npy` (N,2,224,224,3), `state.npy` (N,32), `actions.npy` (N,10,32), `tokens.npy` and `token_mask.npy` (N,200), `valid.npy`, `task.npy`, `episode.npy`, and `weight.npy`. The loss supervises the seven real LIBERO action coordinates, not the padded 32-dimensional action vector. The simple trainer uses the same batch size and numerical training parameters as the paper, with a configurable microbatch size to fit memory. It does not include the original distributed scheduling and rollout orchestration. A saved BC adapter can be evaluated with `run_libero.py --selector base --adapter outputs/adapters.pt` and the same student base checkpoint.

## Paper evaluation

- `examples/evaluate_temporal.py`: OXE VOC₀ and Kendall τb, averaged equally over task–domain groups. One reference and separate query arrays per group; variants `full`, `phase`, `density`.
- `examples/evaluate_local.py`: compare before/after or lost/retained branch features, averaging events equally.
- `examples/run_libero.py`: one simulator episode, suitable for iteration over the task/initialization lists.
- `configs/paper.json`: the main evaluation and weighting/training settings from the paper and appendix.
- `configs/oxe_episodes.json`: source record locators for the 45 references and 360 queries.
- `configs/libero_references.json`: scoring-reference actor, initialization and sampled control indices for the 40 LIBERO tasks.

The input manifests are described in the corresponding script docstrings. The full OXE and LIBERO data, third-party checkpoints, external reward scorer implementations and original run artifacts are not bundled. Reproducing aggregate paper numbers also requires retrieving the raw recordings identified by the manifests, the local-event recordings, the BC training data, and compatible external baseline implementations. The examples are deliberately small; they are not substitutes for those datasets or the original evaluation runs.

## Checks

```bash
python -m unittest discover -s tests
```

The numerical core has been compared against saved reference-bank and BC-weight outputs from the research implementation. The π₀, π₀.₅, OpenVLA, SigLIP and DINOv2 readers have been smoke-tested on actual paper-cohort images. The frozen-feature implementation was compared with historical reference/query results. Model inference can exhibit small numerical differences across batch sizes or environments. Full training and benchmark runs still require external data, models and simulator setup.

### Input manifests

For temporal evaluation, each task–domain entry points to one reference feature
file and a list of separate query feature files. Use the source records listed in
`configs/oxe_episodes.json` and the corresponding encoder/layer from
`configs/paper.json`.

```json
{"cell_001": {"reference": "ref.npz", "queries": ["query_01.npz"]}}
```

```bash
python examples/evaluate_temporal.py temporal.json --variant full
```

For local evaluation, each task entry points to a reference and arrays for each
event. Use the ground-truth event labels and sampling rules in the paper supplement.

```json
{"task_0": {"reference": "ref.npz", "events": [{"before": "before.npy", "after": "after.npy"}]}}
```

```bash
python examples/evaluate_local.py local.json --variant full
```

Both evaluation scripts also accept `--variant phase` or `--variant density`.
The supplied small demo is not a substitute for the paper's evaluation data.
