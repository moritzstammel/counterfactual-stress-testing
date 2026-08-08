import sys

import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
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

# Make sure this import points to the location of your updated datamodule file
from data_handling.data import PadChestDataModule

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
            # For ViT, we extract features before the final classification head
            self._feature_extractor_module = self._model
            self._classifier_module = self._model.heads.head
        else:
            raise NotImplementedError(f"Model type '{model_type}' is not supported.")

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_type == "vit":
            # Temporarily replace head with identity to get features
            original_head = self._classifier_module
            self._model.heads.head = nn.Identity()
            features = self._feature_extractor_module(x)
            self._model.heads.head = original_head # Restore it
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
def run_inference(model: torch.nn.Module, dataloader: DataLoader, device: str) -> Dict:
    """
    Main inference loop. Returns a dictionary with logits, probas, targets, and predictions.
    """
    if dataloader is None:
        return {"probas": torch.empty(0), "predictions": torch.empty(0), "targets": torch.empty(0)}

    model = model.eval().to(device)
    all_probas, all_targets = [], []

    for batch in tqdm(dataloader, desc="Inference"):
        if batch is None: continue
        with torch.no_grad():
            data, target = batch["x"].to(device), batch["y"]
            feats = model.get_features(data)
            logits = model.classify_features(feats)
            probas = torch.softmax(logits, 1)
            all_probas.append(probas.cpu())
            all_targets.append(target.cpu())
    
    model.cpu()
    
    if not all_targets:
        return {"probas": torch.empty(0), "predictions": torch.empty(0), "targets": torch.empty(0)}

    all_probas_cat = torch.cat(all_probas)
    return {
        "probas": all_probas_cat,
        "predictions": torch.argmax(all_probas_cat, 1),
        "targets": torch.cat(all_targets),
    }

def calculate_metrics(results: Dict) -> Dict:
    """Calculates all required metrics from an inference results dictionary."""
    targets = results["targets"]
    predictions = results["predictions"]
    probas = results["probas"]

    if len(targets) == 0:
        return {
            'accuracy': np.nan, 'auc': np.nan, 'ap': np.nan, 'recall': np.nan,
            'specificity': np.nan, 'balanced_accuracy': np.nan,
            'tpr_at_10%_fpr': np.nan, 'tpr_at_20%_fpr': np.nan
        }
    
    auc = roc_auc_score(targets, probas[:, 1]) if len(np.unique(targets)) > 1 else 0.5
    ap = average_precision_score(targets, probas[:, 1]) if len(np.unique(targets)) > 1 else 0.0
    fpr, tpr, _ = roc_curve(targets, probas[:, 1]) if len(np.unique(targets)) > 1 else ([0], [0], [])
    
    cm = confusion_matrix(targets, predictions)
    tn, fp, fn, tp = (cm.ravel() if len(cm.ravel()) == 4 else (cm[0,0], 0, 0, 0) if cm.shape == (1,1) else (0,0,0,0))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {
        'accuracy': accuracy_score(targets, predictions),
        'auc': auc,
        'ap': ap,
        'recall': recall_score(targets, predictions, zero_division=0),
        'specificity': specificity,
        'balanced_accuracy': balanced_accuracy_score(targets, predictions),
        'tpr_at_10%_fpr': np.interp(0.10, fpr, tpr),
        'tpr_at_20%_fpr':  np.interp(0.20, fpr, tpr)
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
    parser = argparse.ArgumentParser(description="Run stress tests on PadChest models")
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="config_scanner.yaml",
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
    CHECKPOINT_DIR = config['checkpoint']['dir']
    PREDICTIONS_DIR = Path(config['output'].get('predictions_dir', 'predictions'))
    
    split_on = config['split']['split_on']
    # Get domain values from config (e.g., ["Imaging", "Phillips"] for ScannerType, ["F", "M"] for Sex)
    domain_values = config['split'].get('domain_values', [])
    if not domain_values:
        raise ValueError(f"No 'domain_values' specified in config for split on '{split_on}'")
    stratify_on = config['split'].get('stratify_on', ["label", "sex", "age"])  # Default: full stratification
    
    # Build models_to_test: (arch_type, model_name, trained_on_domain)
    models_to_test = []
    
    # Option 1: Explicit models list (for inconsistent naming conventions)
    if 'models' in config:
        for model_entry in config['models']:
            arch = model_entry['type']
            model_name = model_entry['name']
            trained_on = model_entry['trained_on']
            models_to_test.append((arch, model_name, trained_on))
        print(f"Loaded {len(models_to_test)} explicit model definitions")
    
    # Option 2: Generate from model_config (for consistent naming conventions)
    elif 'model_config' in config:
        model_cfg = config['model_config']
        architectures = model_cfg['architectures']
        seeds = model_cfg['seeds']
        trained_on_list = model_cfg['trained_on']
        
        for trained_on in trained_on_list:
            for seed in seeds:
                for arch in architectures:
                    model_name = f"{arch}_trained_on_{trained_on}_seed_{seed}"
                    models_to_test.append((arch, model_name, trained_on))
        print(f"Models: {len(architectures)} archs × {len(seeds)} seeds × {len(trained_on_list)} domains = {len(models_to_test)} total")
    
    else:
        raise ValueError("Config must have either 'models' list or 'model_config' section")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Split on: {split_on}")
    print(f"Predictions will be saved to: {PREDICTIONS_DIR}")

    saved_predictions = []

    for model_t, model_name, id_domain in models_to_test:
        print(f"\n===== Evaluating Model: {model_t.upper()} ({model_name}) =====")

        # The trained_on domain is provided (either from explicit list or generated)
        # Set split_values: ID domain first, OOD domain second
        ood_domain = [d for d in domain_values if d != id_domain][0]
        split_values = (id_domain, ood_domain)
        print(f"Trained on {id_domain} (ID), OOD domain: {ood_domain}")

        # --- Setup data module for this model's split ---
        data_module = PadChestDataModule(csv_file=CSV_FILE, image_dir=IMAGE_DIR, batch_size=BATCH_SIZE)
        data_module.setup(split_on=split_on, split_values=split_values, stratify_on=stratify_on)
        print(f"Stratification on: {stratify_on if stratify_on else 'None'}")
        
        # Get all test dataloaders (IID, OOD, CF, label shifts, perturbations)
        dataloaders_to_evaluate = data_module.get_all_test_dataloaders()
        print(f"Dataloaders: {list(dataloaders_to_evaluate.keys())}")

        # --- Model Loading ---
        base_model = None
        if model_t == "resnet":
            base_model = models.resnet50(weights=None)
            base_model.fc = nn.Linear(base_model.fc.in_features, 2)
        elif model_t == "densenet":
            base_model = models.densenet121(weights=None)
            base_model.classifier = nn.Linear(base_model.classifier.in_features, 2)
        elif model_t == "vit":
            base_model = models.vit_b_16(weights=None)
            base_model.heads.head = nn.Linear(base_model.heads.head.in_features, 2)
        
        CHECKPOINT_TO_LOAD = Path(CHECKPOINT_DIR) / f"{model_name}.pth"
        if not os.path.exists(CHECKPOINT_TO_LOAD):
            print(f"--- WARNING: Checkpoint not found, skipping. Path: {CHECKPOINT_TO_LOAD} ---\n")
            continue
        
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
            
            inference_results = run_inference(model, loader, device)
            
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
            metrics = calculate_metrics(inference_results)
            print(f"  AUC: {metrics['auc']:.4f}, AP: {metrics['ap']:.4f}, TPR@10%FPR: {metrics['tpr_at_10%_fpr']:.4f}")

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
