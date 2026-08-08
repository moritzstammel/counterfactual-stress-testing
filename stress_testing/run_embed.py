import sys

import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from sklearn.metrics import (
    roc_auc_score, recall_score, accuracy_score,
    confusion_matrix, balanced_accuracy_score, roc_curve,
    average_precision_score
)
import numpy as np
from pathlib import Path
from typing import Dict
from tqdm import tqdm
from torch.utils.data import DataLoader
import pandas as pd

from data_handling.data import EmbedDataModule

# --- Model Wrapper for PRE-LOADED Models ---
class FeatureModelWrapper(nn.Module):
    """
    Wraps a pre-loaded, standard torchvision model to provide the .get_features()
    and .classify_features() methods required by the inference pipeline.
    """
    def __init__(self, preloaded_model: nn.Module, model_type: str):
        super().__init__()
        self.model_type = model_type
        self._model = preloaded_model
        if model_type == "resnet":
            self._feature_extractor_module = nn.Sequential(*list(self._model.children())[:-1])
            self._classifier_module = self._model.fc
        elif model_type == "densenet":
            self._feature_extractor_module = self._model.features
            self._classifier_module = self._model.classifier
        elif model_type == "vit":
            self._feature_extractor_module = self._model
            self._classifier_module = self._model.heads.head
        else:
            raise NotImplementedError(f"Model type '{model_type}' is not supported.")

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_type == "vit":
            original_head = self._classifier_module
            self._model.heads.head = nn.Identity()
            features = self._feature_extractor_module(x)
            self._model.heads.head = original_head
            return features
        
        feats = self._feature_extractor_module(x)
        if self.model_type == 'densenet':
            feats = F.relu(feats, inplace=True)
            feats = F.adaptive_avg_pool2d(feats, (1, 1))
        return torch.flatten(feats, 1)

    def classify_features(self, feats: torch.Tensor) -> torch.Tensor:
        return self._classifier_module(feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.get_features(x)
        logits = self.classify_features(features)
        return logits


# --- Inference and Metric Calculation Functions ---
def run_inference(model: torch.nn.Module, dataloader: DataLoader, device: str, num_classes: int) -> Dict:
    """
    Main inference loop. Returns a dictionary with logits, probas, targets, and predictions.
    """
    if dataloader is None:
        return {
            "probas": torch.empty(0, num_classes),
            "predictions": torch.empty(0),
            "targets": torch.empty(0)
        }

    model = model.eval().to(device)
    all_probas, all_targets = [], []

    for batch in tqdm(dataloader, desc="Inference"):
        if batch is None:
            continue
        with torch.no_grad():
            data, target = batch["x"].to(device), batch["y"]
            feats = model.get_features(data)
            logits = model.classify_features(feats)
            probas = torch.softmax(logits, 1)
            all_probas.append(probas.cpu())
            all_targets.append(target.cpu())
    
    model.cpu()
    
    if not all_targets:
        return {
            "probas": torch.empty(0, num_classes),
            "predictions": torch.empty(0),
            "targets": torch.empty(0)
        }

    all_probas_cat = torch.cat(all_probas)
    return {
        "probas": all_probas_cat,
        "predictions": torch.argmax(all_probas_cat, 1),
        "targets": torch.cat(all_targets),
    }


def multiclass_specificity_score(y_true, y_pred, n_classes):
    """Calculates the average specificity for a multiclass classification problem."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    specificities = []
    for i in range(n_classes):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        specificities.append(specificity)
    return np.mean(specificities)


def calculate_metrics(results: Dict, num_classes: int) -> Dict:
    """Calculates all required metrics from an inference results dictionary."""
    targets = results["targets"]
    predictions = results["predictions"]
    probas = results["probas"]
    
    # Convert to numpy if tensors
    if torch.is_tensor(targets):
        targets = targets.numpy()
    if torch.is_tensor(predictions):
        predictions = predictions.numpy()
    if torch.is_tensor(probas):
        probas = probas.numpy()

    if len(targets) == 0:
        return {
            'accuracy': np.nan, 'auc': np.nan, 'ap': np.nan, 'recall': np.nan,
            'specificity': np.nan, 'balanced_accuracy': np.nan,
            'tpr_at_10%_fpr': np.nan, 'tpr_at_20%_fpr': np.nan
        }
    
    # Filter out samples with invalid labels (e.g., -1 for unknown tissue_density)
    # Only keep samples with labels in range [0, num_classes)
    valid_mask = (targets >= 0) & (targets < num_classes)
    targets_filtered = targets[valid_mask]
    predictions_filtered = predictions[valid_mask]
    probas_filtered = probas[valid_mask]
    
    if len(targets_filtered) == 0:
        return {
            'accuracy': np.nan, 'auc': np.nan, 'ap': np.nan, 'recall': np.nan,
            'specificity': np.nan, 'balanced_accuracy': np.nan,
            'tpr_at_10%_fpr': np.nan, 'tpr_at_20%_fpr': np.nan
        }
    
    # Multiclass AUC (one-vs-rest, macro average)
    try:
        unique_classes = np.unique(targets_filtered)
        if len(unique_classes) > 1:
            # Use labels parameter to ensure correct mapping
            auc = roc_auc_score(targets_filtered, probas_filtered, multi_class='ovr', average='macro', labels=list(range(num_classes)))
        else:
            auc = np.nan
    except ValueError as e:
        print(f"AUC calculation failed: {e}")
        auc = np.nan
    
    # Multiclass AP (one-vs-rest, macro average)
    try:
        unique_classes = np.unique(targets_filtered)
        if len(unique_classes) > 1:
            # One-hot encode targets for multiclass AP
            targets_onehot = np.zeros((len(targets_filtered), num_classes))
            targets_onehot[np.arange(len(targets_filtered)), targets_filtered] = 1
            ap = average_precision_score(targets_onehot, probas_filtered, average='macro')
        else:
            ap = np.nan
    except ValueError as e:
        print(f"AP calculation failed: {e}")
        ap = np.nan
    
    # Calculate per-class TPR at FPR thresholds
    tpr_at_10_fpr_list = []
    tpr_at_20_fpr_list = []
    
    if len(np.unique(targets_filtered)) > 1:
        for i in range(num_classes):
            y_true_class = (targets_filtered == i)
            y_score_class = probas_filtered[:, i]
            
            if np.sum(y_true_class) == 0 or np.sum(y_true_class) == len(y_true_class):
                tpr_at_10_fpr_list.append(np.nan)
                tpr_at_20_fpr_list.append(np.nan)
                continue
            
            fpr, tpr, _ = roc_curve(y_true_class, y_score_class)
            tpr_at_10_fpr_list.append(np.interp(0.10, fpr, tpr))
            tpr_at_20_fpr_list.append(np.interp(0.20, fpr, tpr))
    
    return {
        'accuracy': accuracy_score(targets_filtered, predictions_filtered),
        'auc': auc,
        'ap': ap,
        'recall': recall_score(targets_filtered, predictions_filtered, average='macro', zero_division=0),
        'specificity': multiclass_specificity_score(targets_filtered, predictions_filtered, num_classes),
        'balanced_accuracy': balanced_accuracy_score(targets_filtered, predictions_filtered),
        'tpr_at_10%_fpr': np.nanmean(tpr_at_10_fpr_list) if tpr_at_10_fpr_list else np.nan,
        'tpr_at_20%_fpr': np.nanmean(tpr_at_20_fpr_list) if tpr_at_20_fpr_list else np.nan
    }


def save_predictions(results: Dict, output_dir: Path, model_type: str, model_name: str, dataset_name: str):
    """Save raw predictions to a numpy file for later metric computation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filename = f"{model_type}_{model_name}_{dataset_name}_predictions.npz"
    output_path = output_dir / filename
    
    np.savez(
        output_path,
        probas=results["probas"].numpy() if torch.is_tensor(results["probas"]) else results["probas"],
        predictions=results["predictions"].numpy() if torch.is_tensor(results["predictions"]) else results["predictions"],
        targets=results["targets"].numpy() if torch.is_tensor(results["targets"]) else results["targets"],
        model_type=model_type,
        model_name=model_name,
        dataset_name=dataset_name
    )
    return output_path


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    # --- Parse Arguments ---
    parser = argparse.ArgumentParser(description="Run stress tests on EMBED models")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config_embed.yaml",
        help="Path to the YAML configuration file"
    )
    args = parser.parse_args()

    # --- Load Configuration from YAML ---
    config_path = Path(__file__).parent / args.config
    if not config_path.exists():
        config_path = Path(args.config)
    
    print(f"Loading configuration from: {config_path}")
    config = load_config(config_path)

    # --- Extract Configuration ---
    CSV_FILE = Path(config['data']['csv_file'])
    IMAGE_DIR = Path(config['data']['image_dir'])
    BATCH_SIZE = config['data']['batch_size']
    NUM_CLASSES = config['data'].get('num_classes', 4)
    N_SAMPLES = config['data'].get('n_samples', 5000)
    CHECKPOINT_DIR = config['checkpoint']['dir']
    PREDICTIONS_DIR = Path(config['output'].get('predictions_dir', 'predictions/embed'))
    
    split_on = config['split']['split_on']
    id_scanner = config['split']['id_scanner']
    ood_scanners = config['split']['ood_scanners']
    stratify_on = config['split'].get('stratify_on', ["label"])
    stratify_per_scanner = config['split'].get('stratify_per_scanner', None)
    
    # Generate models from model_config
    model_cfg = config['model_config']
    architectures = model_cfg['architectures']
    seeds = model_cfg['seeds']
    trained_on_list = model_cfg['trained_on']
    
    # Build models_to_test: (arch_type, model_name)
    # Model name format: {arch}_trained_on_{trained_on}_split_on_scanner_model_seed_{seed}_epoch_15_10000_more_augments
    models_to_test = []
    for trained_on in trained_on_list:
        for seed in seeds:
            for arch in architectures:
                model_name = f"{arch}_trained_on_{trained_on}_split_on_scanner_model_seed_{seed}_epoch_15_10000_more_augments"
                models_to_test.append((arch, model_name))

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Split on: {split_on}")
    print(f"ID scanner: {id_scanner}, OOD scanners: {ood_scanners}")
    print(f"Models: {len(architectures)} archs × {len(seeds)} seeds × {len(trained_on_list)} domains = {len(models_to_test)} total")
    print(f"Predictions will be saved to: {PREDICTIONS_DIR}")

    # --- Setup transforms ---
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    saved_predictions = []

    for model_t, model_name in models_to_test:
        print(f"\n===== Evaluating Model: {model_t.upper()} ({model_name}) =====")

        # --- Setup data module ---
        data_module = EmbedDataModule(
            csv_file=CSV_FILE,
            image_dir=IMAGE_DIR, 
            batch_size=BATCH_SIZE,
            transforms=data_transforms
        )
        data_module.setup(N_SAMPLES=N_SAMPLES, stratify_on=stratify_on, stratify_per_scanner=stratify_per_scanner)
        
        # Get all test dataloaders (ID, OOD, CF, perturbations)
        dataloaders_to_evaluate = data_module.get_all_test_dataloaders()
        print(f"Dataloaders: {list(dataloaders_to_evaluate.keys())}")

        # --- Model Loading ---
        base_model = None
        if model_t == "resnet":
            base_model = models.resnet50(weights=None)
            base_model.fc = nn.Linear(base_model.fc.in_features, NUM_CLASSES)
        elif model_t == "densenet":
            base_model = models.densenet121(weights=None)
            base_model.classifier = nn.Linear(base_model.classifier.in_features, NUM_CLASSES)
        elif model_t == "vit":
            base_model = models.vit_b_16(weights=None)
            base_model.heads.head = nn.Linear(base_model.heads.head.in_features, NUM_CLASSES)
        
        CHECKPOINT_TO_LOAD = Path(CHECKPOINT_DIR) / f"{model_name}.pth"
        if not os.path.exists(CHECKPOINT_TO_LOAD):
            print(f"--- WARNING: Checkpoint not found, skipping. Path: {CHECKPOINT_TO_LOAD} ---\n")
            continue
        
        print(f"--- Loading Checkpoint: {CHECKPOINT_TO_LOAD} ---")
        state_dict = torch.load(CHECKPOINT_TO_LOAD, map_location=device)
        base_model.load_state_dict(state_dict)
        model = FeatureModelWrapper(base_model, model_t)
        model.to(device)

        # --- Loop over dataloaders and save predictions ---
        for name, loader in dataloaders_to_evaluate.items():
            print(f"--- Processing dataset: {name} ---")
            if loader is None:
                print("Skipping empty dataloader.")
                continue
            
            inference_results = run_inference(model, loader, device, NUM_CLASSES)
            
            if len(inference_results["targets"]) == 0:
                print(f"No samples in {name}, skipping.")
                continue
            
            # Save raw predictions
            output_path = save_predictions(
                inference_results, 
                PREDICTIONS_DIR,
                model_t,
                model_name, 
                name
            )
            saved_predictions.append(str(output_path))
            
            # Calculate and display metrics for quick feedback
            metrics = calculate_metrics(inference_results, NUM_CLASSES)
            print(f"  AUC: {metrics['auc']:.4f}, AP: {metrics['ap']:.4f}, Acc: {metrics['accuracy']:.4f}, TPR@10%FPR: {metrics['tpr_at_10%_fpr']:.4f}")

    # --- Summary ---
    if saved_predictions:
        print(f"\n{'='*60}")
        print(f"Evaluation complete. Saved {len(saved_predictions)} prediction files to:")
        print(f"  {PREDICTIONS_DIR}")
        print(f"\nTo compute metrics later, load with: np.load('path/to/file.npz')")
        print(f"  - 'probas': probability scores for each class")
        print(f"  - 'predictions': predicted class labels")
        print(f"  - 'targets': ground truth labels")
    else:
        print("\nNo predictions were generated to save.")


if __name__ == "__main__":
    main()
