# Counterfactual Stress Testing for Image Classification Models

Code for the paper **"Counterfactual Stress Testing for Image Classification
Models"** (FAIMI-BRIDGE-EPIMI Workshop, MICCAI 2026).

![Counterfactual stress testing overview](figure1.png)

We use Deep Structural Causal Models (DSCMs) to generate anatomically consistent
counterfactual images by intervening on causal parent attributes (scanner type,
recorded sex), and show that the resulting performance changes track real
out-of-distribution (OOD) degradation more faithfully than classical perturbation
based stress tests, across chest X-ray (PadChest) and mammography (EMBED).

The counterfactual generation model builds on
[biomedia-mira/counterfactual-contrastive](https://github.com/biomedia-mira/counterfactual-contrastive)
and [biomedia-mira/causal-gen](https://github.com/biomedia-mira/causal-gen).

```bibtex
@inproceedings{stammel2026counterfactual,
  title     = {Counterfactual Stress Testing for Image Classification Models},
  author    = {Stammel, Moritz and De Sousa Ribeiro, Fabio and Mehta, Raghav
               and Roschewitz, M{\'e}lanie and Glocker, Ben},
  booktitle = {FAIMI-BRIDGE-EPIMI Workshop, MICCAI},
  year      = {2026}
}
```

## Overview

The repository is organised into five parts:

| Folder | Purpose |
|--------|---------|
| `causal_models/`  | Train the DSCM (HVAE) and generate/save counterfactual images. |
| `data_handling/`  | Dataset classes and data modules for PadChest and EMBED. |
| `classification/` | Train the downstream classifiers (ResNet-50, DenseNet-121, ViT-B/16). |
| `stress_testing/` | Run stress tests (real, counterfactual, classical perturbations), evaluate, and plot the paper figures. |
| `configs/`        | Configuration: the DSCM training config (Hydra: `config.yaml` + `data/`, `model/`, `trainer/`, `experiment/` groups) and the stress-testing experiment YAMLs (`config_{scanner,sex,embed}.yaml`). |
| `config/`         | Central, environment-driven path resolution (`config/paths.py`). |

## Prerequisites

### Environment

Dependencies are managed with [pixi](https://pixi.sh). From the repository root:

```bash
pixi install          # create the environment from pixi.toml / pixi.lock
pixi run python -c "import torch; print(torch.__version__)"
```

All commands below are run through `pixi run` so that the first-party packages
are importable (`PYTHONPATH` is set to the repo root by the pixi environment).

### Datasets

Download the datasets separately (both are publicly available on application):

- **PadChest** — chest radiographs, pneumonia labels.
  <https://bimcv.cipf.es/bimcv-projects/padchest/>
- **EMBED** — 2D mammography, BI-RADS breast-density labels.
  <https://github.com/Emory-HITI/EMBED_Open_Data>

For EMBED, build the metadata CSV once with
`data_handling/csv_generation_code/generate_embed_csv.ipynb`.

### Paths

All paths are resolved centrally in `config/paths.py` from environment
variables. Copy the template and edit it to point at your local dataset copies:

```bash
cp .env.example .env      # then edit PADCHEST_CSV, PADCHEST_IMAGES, EMBED_CSV, EMBED_IMAGES
pixi run paths            # print the resolved paths to sanity-check
```

Generated artifacts (counterfactual images, checkpoints, predictions, results)
default to `./outputs/` and can be redirected with the same mechanism. See
`config/paths.py` for the full list of variables.

## Full workflow example

The pipeline has four stages. The example below reproduces the **PadChest
scanner shift** experiment; the sex, composite, and EMBED experiments follow the
same pattern (swap the config / script noted in each step).

### 1. Train the counterfactual generation model (DSCM)

One DSCM is trained per dataset, using images and parent attributes (scanner
type, recorded sex) but no downstream task labels. Hyperparameters are selected
by `--hps` (`padchest` / `embed`, defined in `causal_models/hps.py`); the data
pipeline is configured through the Hydra configs in `configs/`. Checkpoints are
written under `CHECKPOINTS_DIR/dscm/`.

```bash
pixi run python causal_models/main.py --hps padchest   # or: --hps embed
```

### 2. Generate and save the counterfactual images

```bash
# PadChest (scanner and/or sex interventions)
pixi run python causal_models/save_padchest_scanner_cf.py
# PadChest composite (joint sex + scanner intervention)
pixi run python causal_models/save_padchest_dual_cf.py
# EMBED (scanner interventions to scanners 2, 3, 4)
pixi run python causal_models/save_embed_scanner_cf.py
```

Counterfactuals are written under `CF_IMAGES_DIR` (default
`outputs/counterfactual-images/`), where the data modules pick them up.

### 3. Train the classifiers

All training scripts are parameterised via `argparse`. The paper uses three
architectures (`resnet`, `densenet`, `vit`) × three seeds (`33 34 35`); sweep
them with a shell loop. Checkpoints are written under `CHECKPOINTS_DIR` with the
exact names the stress-test runners expect.

```bash
# PadChest single shift (scanner example; use --split_on Sex --trained_on M/F for sex)
for a in resnet densenet vit; do for s in 33 34 35; do for d in Imaging Phillips; do
  pixi run python classification/train_padchest.py --model $a --seed $s \
      --split_on ScannerType --trained_on $d
done; done; done

# EMBED (trained on the Selenia Dimensions scanner)
for a in resnet densenet vit; do for s in 33 34 35; do
  pixi run python classification/train_embed.py --model $a --seed $s
done; done

# PadChest composite shift (one training subgroup per run)
for a in resnet densenet vit; do for s in 33 34 35; do
  pixi run python classification/train_padchest_dual_shift.py \
      --train_sex M --train_scanner Imaging --model $a --seed $s
done; done
```

### 4. Run the stress tests → per-sample predictions

Each run writes per-image `.npz` predictions (probabilities + targets) for the
IID, real-OOD, counterfactual, and classical-perturbation test sets under
`PREDICTIONS_DIR`.

```bash
# PadChest scanner shift
pixi run python stress_testing/run_scanner_shift.py --config configs/config_scanner.yaml
# PadChest sex shift
pixi run python stress_testing/run_scanner_shift.py --config configs/config_sex.yaml
# PadChest composite shift
pixi run python stress_testing/run_dual_shift.py --train_sex M --train_scanner Imaging
# EMBED scanner shift
pixi run python stress_testing/run_embed.py --config configs/config_embed.yaml
```

### 5. Evaluate and plot the paper figures/tables

Evaluation computes ΔAP / ΔAUC, MAE, direction agreement, and Pearson/Kendall
correlations from the saved predictions.

Each evaluator reads the `.npz` predictions from `PREDICTIONS_DIR/{shift}` and
writes an `evaluation_results.csv` (plus scatter/summary plots) to
`RESULTS_DIR/{shift}` (default `outputs/results/{shift}`).

```bash
# PadChest scanner + sex (ΔAP)
pixi run python stress_testing/evaluate_predictions.py --shift scanner
pixi run python stress_testing/evaluate_predictions.py --shift sex
# PadChest composite
pixi run python stress_testing/evaluate_dual_shift.py
# EMBED (ΔAUC)
pixi run python stress_testing/evaluate_embed.py --config configs/config_embed.yaml

# Combined MAE table (Tab. 2) and pooled correlations across all experiments
pixi run python stress_testing/plotting/calculate_mae.py
pixi run python stress_testing/plotting/calculate_correlations.py

# Per-experiment ΔAP / ΔAUC figures
pixi run python stress_testing/plotting/plot_scanner_delta_ap.py
pixi run python stress_testing/plotting/plot_sex_delta_ap.py
pixi run python stress_testing/plotting/plot_dual_shift_delta_ap.py
pixi run python stress_testing/plotting/plot_embed_delta_ap.py
pixi run python stress_testing/plotting/plot_combined_cf_matrix.py   # qualitative CF examples
```

The `calculate_*` and `plot_*` scripts default to the `outputs/results/...` CSVs
written above; override with `--*_csv` / `--input_csv` if you relocate them.

An optional multi-severity perturbation ablation lives in
`stress_testing/ablation/`.

## Notes

- **Experimental unit.** Metrics are computed at the image level; each
  independently trained classifier (architecture × seed × training subgroup) is
  one unit for the model-level comparisons between synthetic and real OOD shifts.
- **OOD matching.** Real OOD cohorts are matched to their IID reference by
  stratified undersampling (pneumonia status × age band for PadChest, BI-RADS
  density for EMBED); see the `stratify_on` field in the configs.

## License

MIT — see [LICENSE](LICENSE).
