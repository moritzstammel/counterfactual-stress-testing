#!/usr/bin/env python3
"""
Generate predictions from existing dual-shift trained models.

Loads checkpoints and generates predictions for:
- test_ID, test_OOD, cf_test_ID, cf_test_OOD
- perturbations (gamma, contrast, brightness, sharpness, blur)

Organizes output by training domain: predictions/dual_shift/{train_domain}/{model}/{seed}/
"""

import sys

import os
import argparse
import torch
import torch.nn as nn
from torch.amp import autocast
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
import numpy as np
from pathlib import Path
from tqdm import tqdm

from helpers.helpers import set_seed
from data_handling.data import PadChestDataModule
from config.paths import PADCHEST_CSV, PADCHEST_IMAGES, CHECKPOINTS_DIR, PREDICTIONS_DIR


def create_model(model_type: str) -> nn.Module:
    """Create a model architecture."""
    if model_type == "resnet":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_type == "vit":
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, 2)
    elif model_type == "densenet":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return model


def find_checkpoint(checkpoint_dir: Path, model_type: str, seed: int, train_sex: str, train_scanner: str) -> Path:
    """Find model checkpoint."""
    patterns = [
        f"seed_{seed}_trained_on_{train_sex}_{train_scanner}_{model_type}_best.pth",
        f"{model_type}_dual_shift_seed_{seed}_best.pth",
    ]
    for pattern in patterns:
        path = checkpoint_dir / pattern
        if path.exists():
            return path
    return None


def evaluate_dataloader(model, dataloader, device):
    """Run inference and return labels and probabilities."""
    if dataloader is None:
        return None, None
    
    model.eval()
    all_labels, all_probs = [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            if batch is None:
                continue
            
            inputs = batch['x'].to(device, non_blocking=True)
            labels = batch['y']
            
            with autocast('cuda'):
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)[:, 1]
            
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_labels), np.array(all_probs)


def save_predictions(labels, probs, output_path):
    """Save predictions to npz file."""
    np.savez(output_path, y_true=labels, y_probas=probs)
    
    # Compute and print metrics
    if len(labels) > 0 and len(np.unique(labels)) > 1:
        auc = roc_auc_score(labels, probs)
        ap = average_precision_score(labels, probs)
        acc = accuracy_score(labels, (probs >= 0.5).astype(int))
        return auc, ap, acc
    return None, None, None


def main():
    parser = argparse.ArgumentParser(description='Generate predictions from dual-shift models')
    parser.add_argument('--train_sex', type=str, required=True, choices=['M', 'F'])
    parser.add_argument('--train_scanner', type=str, required=True, choices=['Imaging', 'Phillips'])
    parser.add_argument('--models', nargs='+', default=['resnet', 'densenet', 'vit'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[33])
    parser.add_argument('--stratify_on', nargs='+', default=['label', 'age'],
                        help='Variables to stratify matching on (default: label age)')
    parser.add_argument('--batch_size', type=int, default=96)
    parser.add_argument('--num_workers', type=int, default=10)
    parser.add_argument('--checkpoint_dir', type=str,
                        default=str(Path(CHECKPOINTS_DIR) / "dual_shift"))
    parser.add_argument('--output_dir', type=str,
                        default=str(Path(PREDICTIONS_DIR) / "dual_shift"))
    args = parser.parse_args()
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_domain = f"{args.train_sex}_{args.train_scanner}"
    other_sex = "F" if args.train_sex == "M" else "M"
    other_scanner = "Phillips" if args.train_scanner == "Imaging" else "Imaging"
    
    print(f"\n{'='*60}")
    print(f"GENERATING PREDICTIONS")
    print(f"Training domain: {train_domain}")
    print(f"OOD domain: {other_sex}_{other_scanner}")
    print(f"Stratify on: {args.stratify_on}")
    print(f"Models: {args.models}, Seeds: {args.seeds}")
    print(f"{'='*60}\n")
    
    # Setup data
    CSV_FILE = Path(PADCHEST_CSV)
    IMAGE_DIR = Path(PADCHEST_IMAGES)
    
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    
    data_module = PadChestDataModule(
        csv_file=CSV_FILE,
        image_dir=IMAGE_DIR,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    data_module.transforms = data_transforms
    data_module.setup_dual_shift(
        train_sex=args.train_sex, 
        train_scanner=args.train_scanner,
        stratify_on=args.stratify_on
    )
    
    # Get all dataloaders (use dual shift specific method)
    all_loaders = data_module.get_dual_shift_dataloaders()
    print(f"Available dataloaders: {list(all_loaders.keys())}")
    
    checkpoint_dir = Path(args.checkpoint_dir)
    output_base = Path(args.output_dir) / train_domain
    
    for model_type in args.models:
        for seed in args.seeds:
            # Find checkpoint
            checkpoint_path = find_checkpoint(checkpoint_dir, model_type, seed, args.train_sex, args.train_scanner)
            
            if checkpoint_path is None or not checkpoint_path.exists():
                print(f"[SKIP] No checkpoint: {model_type} seed {seed} trained on {train_domain}")
                continue
            
            print(f"\n--- {model_type.upper()} / Seed {seed} ---")
            print(f"  Loading: {checkpoint_path.name}")
            
            # Load model
            model = create_model(model_type)
            state_dict = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(state_dict)
            model = model.to(device)
            
            # Output directory
            output_dir = output_base / model_type / f"seed_{seed}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate predictions for each dataloader
            results = []
            for loader_name, loader in all_loaders.items():
                if loader is None:
                    continue
                
                labels, probs = evaluate_dataloader(model, loader, device)
                if labels is None:
                    continue
                
                output_path = output_dir / f"{loader_name}.npz"
                auc, ap, acc = save_predictions(labels, probs, output_path)
                
                if auc is not None:
                    results.append(f"{loader_name}: AUC={auc:.4f}, AP={ap:.4f}, Acc={acc:.4f}")
                    print(f"  {loader_name}: AUC={auc:.4f}, AP={ap:.4f}")
            
            print(f"  Saved to: {output_dir}")
            
            # Clean up
            del model
            torch.cuda.empty_cache()
    
    print(f"\n{'='*60}")
    print(f"PREDICTIONS COMPLETE")
    print(f"Output: {output_base}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
