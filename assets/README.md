# Demo data

The example uses the first reference/query pair of the paper's OXE evaluation
(Berkeley AUTOLAB UR5, cell_001). Both trajectories contain 24 sampled observations.
The arrays are actual frozen pi0.5 base layer-13 features, without smoothing,
normalization of the resulting scores, or synthetic observations. Source record
identifiers are in [demo_source.json](demo_source.json).

Dataset: [Open X-Embodiment](https://robotics-transformer-x.github.io/)
([Berkeley AUTOLAB UR5 dataset card](https://huggingface.co/datasets/lerobot/berkeley_autolab_ur5),
CC BY 4.0). Model: [OpenPI](https://github.com/Physical-Intelligence/openpi).
The demo is a single trajectory, not an aggregate benchmark result.

Dataset credit: Lawrence Yunliang Chen, Simeon Adebola and Ken Goldberg,
[Berkeley UR5 Demonstration Dataset](https://sites.google.com/view/berkeley-ur5/home).
Features were extracted from the source observations with π₀.₅; see
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for dataset reuse.
The method illustration is from PIVOT.
