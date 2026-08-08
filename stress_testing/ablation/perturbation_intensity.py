#!/usr/bin/env python3
"""
Ablation study: Evaluate model performance under varying perturbation intensities.

This script systematically tests how model performance degrades as perturbation 
strength increases (e.g., contrast from 0.5 to 3.0).

Usage:
    python ablation_perturbation_intensity.py \
        --train_sex M --train_scanner Imaging \
        --models resnet densenet vit \
        --seeds 33 34 35 \
        --n_samples 250

Output:
    - CSV with performance at each intensity level
    - Plots showing performance vs perturbation intensity
"""

import sys

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as TF
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, models
from torchvision.transforms import functional as F
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from helpers.helpers import set_seed
from data_handling.data import PadChestDataModule, PadChestDataset
from config.paths import PADCHEST_CSV, PADCHEST_IMAGES, CHECKPOINTS_DIR, RESULTS_DIR


# Define perturbation intensity ranges
# intensity=0 means no perturbation (baseline/ID performance)
# Higher intensities = stronger perturbations
PERTURBATION_CONFIGS = {
    'gamma': {
        # Intensity 0 = no change (gamma=1.0), then increasingly extreme values
        'intensities': [0, 1, 2, 3, 4, 5, 6, 7, 8],
        'param_values': [1.0, 0.8, 0.6, 0.5, 1.3, 1.5, 1.7, 2.0, 2.5],  # 1.0 = no change
        'label': 'Intensity Level',
        'param_label': 'Gamma',
    },
    'contrast': {
        'intensities': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        'param_values': [1.0, 0.8, 0.6, 0.4, 0.3, 1.3, 1.5, 1.8, 2.2, 2.8],  # 1.0 = no change
        'label': 'Intensity Level',
        'param_label': 'Contrast Factor',
    },
    'brightness': {
        'intensities': [0, 1, 2, 3, 4, 5, 6, 7, 8],
        'param_values': [1.0, 0.8, 0.6, 0.4, 0.3, 1.3, 1.5, 1.8, 2.2],  # 1.0 = no change
        'label': 'Intensity Level',
        'param_label': 'Brightness Factor',
    },
    'sharpness': {
        'intensities': [0, 1, 2, 3, 4, 5, 6, 7, 8],
        'param_values': [1.0, 0.5, 0.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],  # 1.0 = no change
        'label': 'Intensity Level',
        'param_label': 'Sharpness Factor',
    },
    'blur': {
        # For blur, sigma=0.1 is essentially no blur, higher = more blur
        'intensities': [0, 1, 2, 3, 4, 5, 6, 7, 8],
        'param_values': [0.1, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
        'label': 'Intensity Level',
        'param_label': 'Blur Sigma',
    },
}

# Perturbation functions
PERTURB_FUNCS = {
    'gamma': lambda img, v: F.adjust_gamma(img, gamma=v),
    'contrast': lambda img, v: F.adjust_contrast(img, contrast_factor=v),
    'brightness': lambda img, v: F.adjust_brightness(img, brightness_factor=v),
    'sharpness': lambda img, v: F.adjust_sharpness(img, sharpness_factor=v),
    'blur': lambda img, sigma: F.gaussian_blur(img, kernel_size=[7, 7], sigma=[sigma, sigma]),
}


class PerturbedDataset(torch.utils.data.Dataset):
    """Dataset wrapper that applies a specific perturbation at a given intensity."""
    
    def __init__(self, base_dataset, perturb_func, perturb_value, base_transform):
        self.base_dataset = base_dataset
        self.perturb_func = perturb_func
        self.perturb_value = perturb_value
        self.base_transform = base_transform
        
        # Create transform pipeline: resize -> perturb -> tensor -> normalize
        self.resize = transforms.Resize((224, 224), antialias=True)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        sample = self.base_dataset[idx]
        if sample is None:
            return None
        
        # Get the raw image before transforms
        df_row = self.base_dataset.df.iloc[idx]
        img_path = self.base_dataset.image_dir / df_row['ImageID']
        
        try:
            from PIL import Image
            img = Image.open(img_path).convert('RGB')
            
            # Apply: resize -> to_tensor -> perturbation -> normalize
            img = self.resize(img)
            img_tensor = self.to_tensor(img)
            img_tensor = self.perturb_func(img_tensor, self.perturb_value)
            img_tensor = self.normalize(img_tensor)
            
            return {
                'x': img_tensor,
                'y': sample['y'],
            }
        except Exception as e:
            return None


def create_model(model_type: str, device: torch.device) -> nn.Module:
    """Create a model architecture."""
    if model_type == "resnet":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif model_type == "vit":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        model.heads.head = nn.Linear(model.heads.head.in_features, 2)
    elif model_type == "densenet":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model.to(device)


def load_checkpoint(model: nn.Module, checkpoint_path: Path) -> nn.Module:
    """Load model weights from a checkpoint."""
    state_dict = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(state_dict)
    return model


def evaluate_model(model: nn.Module, dataloader: DataLoader, device: torch.device) -> dict:
    """Evaluate model and return metrics."""
    if dataloader is None:
        return {'auc': np.nan, 'accuracy': np.nan, 'ap': np.nan}
    
    model.eval()
    all_labels, all_probs = [], []
    
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            
            inputs = batch['x'].to(device, non_blocking=True)
            labels = batch['y']
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    if len(all_labels) == 0 or len(np.unique(all_labels)) < 2:
        return {'auc': np.nan, 'accuracy': np.nan, 'ap': np.nan}
    
    all_preds = (np.array(all_probs) > 0.5).astype(int)
    
    return {
        'auc': roc_auc_score(all_labels, all_probs),
        'accuracy': accuracy_score(all_labels, all_preds),
        'ap': average_precision_score(all_labels, all_probs),
    }


def collate_fn_skip_none(batch):
    """Collate function that skips None samples."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return {
        'x': torch.stack([b['x'] for b in batch]),
        'y': torch.tensor([b['y'] for b in batch]),
    }


def find_checkpoint(checkpoint_dir: Path, model_type: str, seed: int, train_sex: str, train_scanner: str) -> Path:
    """Find model checkpoint with various naming conventions."""
    
    # Try different naming patterns
    patterns = [
        # Pattern 1: seed_33_trained_on_M_Imaging_densenet_best.pth (dual shift)
        f"seed_{seed}_trained_on_{train_sex}_{train_scanner}_{model_type}_best.pth",
        # Pattern 2: densenet_trained_on_Imaging_seed_33.pth (scanner unified)
        f"{model_type}_trained_on_{train_scanner}_seed_{seed}.pth",
        # Pattern 3: densenet_dual_shift_seed_33_best.pth  
        f"{model_type}_dual_shift_seed_{seed}_best.pth",
        # Pattern 4: In subdirectory - model_type/seed_X/best_model.pth
        f"{model_type}/seed_{seed}/best_model.pth",
        # Pattern 5: In subdirectory alternative
        f"{model_type}/seed_{seed}.pth",
    ]
    
    for pattern in patterns:
        path = checkpoint_dir / pattern
        if path.exists():
            return path
    
    # Return first pattern for error message
    return checkpoint_dir / patterns[0]


def run_ablation(args):
    """Main ablation study."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Setup paths
    CSV_FILE = Path(PADCHEST_CSV)
    IMAGE_DIR = Path(PADCHEST_IMAGES)
    CHECKPOINT_BASE = Path(args.checkpoint_dir)
    OUTPUT_DIR = Path(args.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Derive training domain string for checkpoint paths
    train_domain = f"{args.train_sex}_{args.train_scanner}"
    
    print(f"\n{'='*60}")
    print(f"PERTURBATION INTENSITY ABLATION STUDY")
    print(f"Training domain: Sex={args.train_sex}, Scanner={args.train_scanner}")
    print(f"Models: {args.models}")
    print(f"Seeds: {args.seeds}")
    print(f"Samples: {args.n_samples}")
    print(f"Perturbations: {args.perturbations}")
    print(f"{'='*60}\n")
    
    # Setup data
    set_seed(42)  # Fixed seed for reproducibility of sampling
    
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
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
    data_module.setup_dual_shift(train_sex=args.train_sex, train_scanner=args.train_scanner)
    
    # Sample from ID test data
    test_df = data_module.test_df_id.copy()
    print(f"Total ID test samples available: {len(test_df)}")
    
    if args.n_samples < len(test_df):
        # Stratified sampling to maintain class balance
        from sklearn.model_selection import train_test_split
        _, sampled_df = train_test_split(
            test_df, test_size=args.n_samples, random_state=42, stratify=test_df['pneumonia']
        )
        test_df = sampled_df.reset_index(drop=True)
    
    print(f"Using {len(test_df)} samples for ablation")
    print(f"Class distribution: {test_df['pneumonia'].value_counts().to_dict()}")
    
    # Create base dataset (without perturbation)
    base_dataset = PadChestDataset(test_df, IMAGE_DIR, data_transforms['val'])
    
    # Store all results
    all_results = []
    
    # Run ablation for each model, seed, perturbation, and intensity
    for model_type in args.models:
        for seed in args.seeds:
            # Find model checkpoint using various naming conventions
            checkpoint_path = find_checkpoint(
                CHECKPOINT_BASE, model_type, seed, args.train_sex, args.train_scanner
            )
            
            if not checkpoint_path.exists():
                print(f"  [SKIP] Checkpoint not found: {checkpoint_path}")
                continue
            
            print(f"\n--- {model_type.upper()} / Seed {seed} ---")
            print(f"  Loading: {checkpoint_path.name}")
            
            model = create_model(model_type, device)
            model = load_checkpoint(model, checkpoint_path)
            model.eval()
            
            # Run ablation for each perturbation type
            # Note: intensity=0 provides baseline (ID) performance for each perturbation
            for perturb_name in args.perturbations:
                if perturb_name not in PERTURBATION_CONFIGS:
                    print(f"  [SKIP] Unknown perturbation: {perturb_name}")
                    continue
                
                config = PERTURBATION_CONFIGS[perturb_name]
                perturb_func = PERTURB_FUNCS[perturb_name]
                print(f"  {perturb_name}: ", end="", flush=True)
                
                for intensity, param_value in zip(config['intensities'], config['param_values']):
                    # Create perturbed dataset
                    perturbed_dataset = PerturbedDataset(
                        base_dataset=base_dataset,
                        perturb_func=perturb_func,
                        perturb_value=param_value,
                        base_transform=data_transforms['val']
                    )
                    
                    perturbed_loader = DataLoader(
                        perturbed_dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_fn_skip_none,
                        pin_memory=True
                    )
                    
                    metrics = evaluate_model(model, perturbed_loader, device)
                    
                    all_results.append({
                        'model': model_type,
                        'seed': seed,
                        'perturbation': perturb_name,
                        'intensity': intensity,
                        'param_value': param_value,
                        'auc': metrics['auc'],
                        'accuracy': metrics['accuracy'],
                        'ap': metrics['ap'],
                    })
                    
                    print(f"{intensity}({metrics['auc']:.3f}) ", end="", flush=True)
                
                print()
            
            # Clean up GPU memory
            del model
            torch.cuda.empty_cache()
    
    # Save results to CSV
    results_df = pd.DataFrame(all_results)
    results_csv = OUTPUT_DIR / f"ablation_results_{train_domain}.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"\nResults saved to: {results_csv}")
    
    # Generate plots
    generate_plots(results_df, OUTPUT_DIR, train_domain, args)
    
    return results_df


def generate_plots(results_df: pd.DataFrame, output_dir: Path, train_domain: str, args):
    """Generate ablation plots."""
    print("\nGenerating plots...")
    
    # All data - intensity=0 is baseline for each perturbation
    plot_df = results_df.copy()
    
    if plot_df.empty:
        print("No perturbation data to plot")
        return
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 13
    
    # 1. Plot for each perturbation type (aggregated across models and seeds)
    perturbations = plot_df['perturbation'].unique()
    n_perturbs = len(perturbations)
    
    fig, axes = plt.subplots(2, (n_perturbs + 1) // 2, figsize=(4 * ((n_perturbs + 1) // 2), 8))
    axes = axes.flatten() if n_perturbs > 1 else [axes]
    
    for idx, perturb in enumerate(perturbations):
        ax = axes[idx]
        perturb_data = plot_df[plot_df['perturbation'] == perturb]
        
        # Plot each model type
        for model_type in perturb_data['model'].unique():
            model_data = perturb_data[perturb_data['model'] == model_type]
            
            # Aggregate over seeds
            agg_data = model_data.groupby('intensity').agg({
                'auc': ['mean', 'std']
            }).reset_index()
            agg_data.columns = ['intensity', 'auc_mean', 'auc_std']
            
            ax.plot(agg_data['intensity'], agg_data['auc_mean'], 
                   marker='o', label=model_type, linewidth=2, markersize=5)
            ax.fill_between(agg_data['intensity'], 
                           agg_data['auc_mean'] - agg_data['auc_std'],
                           agg_data['auc_mean'] + agg_data['auc_std'],
                           alpha=0.2)
        
        # Mark intensity=0 as baseline
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='ID baseline')
        
        ax.set_xlabel('Perturbation Intensity')
        ax.set_ylabel('AUC')
        ax.set_title(f'{perturb.capitalize()}')
        ax.legend(loc='lower left', fontsize=9)
        ax.set_ylim([0.4, 1.0])
    
    # Hide unused subplots
    for idx in range(len(perturbations), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(f'Performance vs Perturbation Intensity\n(Trained on {train_domain})', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f"ablation_all_perturbations_{train_domain}.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Combined plot (all perturbations on one figure per model)
    for model_type in plot_df['model'].unique():
        fig, ax = plt.subplots(figsize=(10, 6))
        model_data = plot_df[plot_df['model'] == model_type]
        
        colors = plt.cm.tab10.colors
        for idx, perturb in enumerate(perturbations):
            perturb_data = model_data[model_data['perturbation'] == perturb]
            
            # Aggregate over seeds
            agg_data = perturb_data.groupby('intensity').agg({
                'auc': ['mean', 'std']
            }).reset_index()
            agg_data.columns = ['intensity', 'auc_mean', 'auc_std']
            
            ax.plot(agg_data['intensity'], agg_data['auc_mean'],
                   marker='o', label=perturb, color=colors[idx % len(colors)],
                   linewidth=2, markersize=5)
            ax.fill_between(agg_data['intensity'],
                           agg_data['auc_mean'] - agg_data['auc_std'],
                           agg_data['auc_mean'] + agg_data['auc_std'],
                           color=colors[idx % len(colors)], alpha=0.15)
        
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, label='ID baseline')
        ax.set_xlabel('Perturbation Intensity (0 = ID, higher = stronger)')
        ax.set_ylabel('AUC')
        ax.set_title(f'{model_type.upper()} - All Perturbations (Trained on {train_domain})')
        ax.legend(loc='lower left')
        ax.set_ylim([0.4, 1.0])
        
        plt.tight_layout()
        plt.savefig(output_dir / f"ablation_{model_type}_{train_domain}.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    # 3. Summary statistics
    print("\n=== Summary Statistics ===")
    for model in plot_df['model'].unique():
        # Get baseline (intensity=0) performance
        baseline_data = plot_df[(plot_df['model'] == model) & (plot_df['intensity'] == 0)]
        if not baseline_data.empty:
            model_baseline = baseline_data['auc'].mean()
        else:
            model_baseline = np.nan
        
        print(f"\n{model.upper()} (baseline AUC at intensity=0: {model_baseline:.4f}):")
        
        for perturb in perturbations:
            perturb_data = plot_df[(plot_df['model'] == model) & (plot_df['perturbation'] == perturb)]
            
            # Find worst case (max degradation, excluding baseline)
            non_baseline = perturb_data[perturb_data['intensity'] > 0]
            if not non_baseline.empty:
                worst_auc = non_baseline['auc'].min()
                worst_idx = non_baseline['auc'].idxmin()
                worst_intensity = non_baseline.loc[worst_idx, 'intensity']
                worst_param = non_baseline.loc[worst_idx, 'param_value'] if 'param_value' in non_baseline.columns else 'N/A'
                drop = model_baseline - worst_auc if not np.isnan(model_baseline) else np.nan
                print(f"  {perturb}: worst AUC={worst_auc:.4f} at intensity={worst_intensity} (param={worst_param}, drop: {drop:.4f})")
    
    print(f"\nPlots saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Perturbation Intensity Ablation Study')
    
    # Domain configuration
    parser.add_argument('--train_sex', type=str, default='M', choices=['M', 'F'],
                        help='Sex of training domain')
    parser.add_argument('--train_scanner', type=str, default='Imaging', choices=['Imaging', 'Phillips'],
                        help='Scanner of training domain')
    
    # Model configuration
    parser.add_argument('--models', nargs='+', default=['resnet', 'densenet', 'vit'],
                        help='Model architectures to test')
    parser.add_argument('--seeds', nargs='+', type=int, default=[33, 34, 35],
                        help='Seeds to test')
    
    # Perturbation configuration
    parser.add_argument('--perturbations', nargs='+', 
                        default=['gamma', 'contrast', 'brightness', 'sharpness', 'blur'],
                        help='Perturbation types to test')
    
    # Data configuration
    parser.add_argument('--n_samples', type=int, default=250,
                        help='Number of samples to use for ablation')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    # Path configuration
    parser.add_argument('--checkpoint_dir', type=str,
                        default=str(Path(CHECKPOINTS_DIR) / "dual_shift"),
                        help='Directory containing model checkpoints')
    parser.add_argument('--output_dir', type=str,
                        default=str(Path(RESULTS_DIR) / "ablation"),
                        help='Directory to save results')
    
    args = parser.parse_args()
    run_ablation(args)


if __name__ == '__main__':
    main()
