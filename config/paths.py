"""Centralised, environment-driven paths.

All dataset roots and artifact directories are resolved here from environment
variables, with local ``./data`` and ``./outputs`` defaults. This keeps the code
free of hard-coded cluster paths: set the variables (e.g. in a ``.env`` file or
your shell) to point at your local copies of the datasets.

Environment variables
----------------------
Datasets (download separately, see README):
    PADCHEST_CSV     Path to the PadChest label CSV
                     (PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv).
    PADCHEST_IMAGES  Directory of PadChest PNG images.
    EMBED_CSV        Path to the preprocessed EMBED metadata CSV
                     (produced by data_handling/csv_generation_code/generate_embed_csv.ipynb).
    EMBED_IMAGES     Directory of EMBED PNG images (e.g. .../png/1024x768).

Generated artifacts (created by the pipeline):
    CF_IMAGES_DIR    Root for counterfactual images written by the
                     causal_models/save_*_cf.py scripts.
    CHECKPOINTS_DIR  Trained classifier / DSCM checkpoints.
    PREDICTIONS_DIR  Per-sample .npz stress-test predictions.
    RESULTS_DIR      Evaluation CSVs and figures.
"""
from __future__ import annotations

import os
from pathlib import Path

# Repository root (this file is at <repo>/config/paths.py)
REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_path(var: str, default: Path | str) -> Path:
    return Path(os.environ.get(var, str(default)))


# --- Datasets (must be downloaded; see README) -----------------------------
DATA_ROOT = _env_path("DATA_ROOT", REPO_ROOT / "data")

PADCHEST_CSV = _env_path("PADCHEST_CSV", DATA_ROOT / "padchest" / "labels.csv")
PADCHEST_IMAGES = _env_path("PADCHEST_IMAGES", DATA_ROOT / "padchest" / "images")

EMBED_CSV = _env_path("EMBED_CSV", DATA_ROOT / "embed" / "embed_metadata.csv")
EMBED_IMAGES = _env_path("EMBED_IMAGES", DATA_ROOT / "embed" / "images")

# --- Generated artifacts ----------------------------------------------------
OUTPUTS_ROOT = _env_path("OUTPUTS_ROOT", REPO_ROOT / "outputs")

CF_IMAGES_DIR = _env_path("CF_IMAGES_DIR", OUTPUTS_ROOT / "counterfactual-images")
CHECKPOINTS_DIR = _env_path("CHECKPOINTS_DIR", OUTPUTS_ROOT / "checkpoints")
PREDICTIONS_DIR = _env_path("PREDICTIONS_DIR", OUTPUTS_ROOT / "predictions")
RESULTS_DIR = _env_path("RESULTS_DIR", OUTPUTS_ROOT / "results")


def as_dict() -> dict[str, str]:
    return {
        "PADCHEST_CSV": str(PADCHEST_CSV),
        "PADCHEST_IMAGES": str(PADCHEST_IMAGES),
        "EMBED_CSV": str(EMBED_CSV),
        "EMBED_IMAGES": str(EMBED_IMAGES),
        "CF_IMAGES_DIR": str(CF_IMAGES_DIR),
        "CHECKPOINTS_DIR": str(CHECKPOINTS_DIR),
        "PREDICTIONS_DIR": str(PREDICTIONS_DIR),
        "RESULTS_DIR": str(RESULTS_DIR),
    }


if __name__ == "__main__":
    print("Resolved paths (override via environment variables):")
    for k, v in as_dict().items():
        print(f"  {k:16s} = {v}")
