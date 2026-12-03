"""Estimate progress on a recorded OXE trajectory using cached pi0.5 features."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pivot import fit_reference, score_features


if __name__ == "__main__":
    demo = Path(__file__).resolve().parents[1] / "assets" / "demo_features.npz"
    with np.load(demo, allow_pickle=False) as data:
        fit = fit_reference(data["reference"], data["reference_indices"])
        if fit.status != "ok":
            raise RuntimeError(fit.reason)
        progress = score_features(fit, data["query"]).progress
        frames = data["query_indices"]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(frames, progress, color="#AC394B", marker="o", markersize=3,
            linewidth=2)
    ax.set(xlabel="Observation index", ylabel="PIVOT progress",
           title="Pick up the blue cup and put it into the brown cup")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig("demo_progress.png", dpi=180)
    np.savetxt("demo_progress.csv", np.column_stack([frames, progress]),
               delimiter=",", header="observation,progress", comments="")
    print("Saved demo_progress.png and demo_progress.csv")
