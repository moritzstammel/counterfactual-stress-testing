#!/usr/bin/env python3
"""
Evaluation script for EMBED multiclass stress test predictions.

Computes:
1. Fidelity (MAE of deltas) - how well CF/perturbations predict real OOD gap
2. Correlation - Pearson/Spearman between predicted and real deltas
3. Model selection accuracy - can CF/perturbations identify the most robust model

Metrics (multiclass):
- AUC (macro-averaged, one-vs-rest)
- AP (macro-averaged)
- Accuracy
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    average_precision_score, roc_auc_score, accuracy_score,
    balanced_accuracy_score, roc_curve
)
from scipy.stats import pearsonr, spearmanr, kendalltau
import matplotlib.pyplot as plt
import argparse
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from config.paths import PREDICTIONS_DIR, RESULTS_DIR

NUM_CLASSES = 4  # EMBED tissue density classes: 0, 1, 2, 3
OOD_SCANNERS = [2, 3, 4]  # All OOD scanners


def load_predictions(pred_dir: Path) -> dict:
    """Load all .npz prediction files and organize by model/dataset."""
    predictions = {}
    
    for f in pred_dir.glob("*.npz"):
        data = np.load(f, allow_pickle=True)
        
        # Parse filename format for EMBED:
        # {arch}_{model_name}_{dataset}_predictions.npz
        # model_name: {arch}_trained_on_0_split_on_scanner_model_seed_{seed}_epoch_15_10000_more_augments
        # dataset: test_ID, test_ID_{perturb}, cf_ID_s{2,3,4}, test_OOD_s{2,3,4}
        
        stem = f.stem.replace("_predictions", "")
        parts = stem.split("_")
        
        # Find architecture and seed
        arch = parts[0]
        
        try:
            seed_idx = parts.index("seed")
            seed = int(parts[seed_idx + 1])
        except (ValueError, IndexError):
            print(f"Skipping file with unexpected format: {f.name}")
            continue
        
        # Find dataset name - everything after "more_augments_"
        try:
            augments_idx = parts.index("augments")
            dataset_parts = parts[augments_idx + 1:]
            dataset_name = "_".join(dataset_parts)
        except ValueError:
            print(f"Skipping file with unexpected format: {f.name}")
            continue
        
        # Create model key
        model_key = f"{arch}_seed_{seed}"
        
        if model_key not in predictions:
            predictions[model_key] = {}
        
        predictions[model_key][dataset_name] = {
            'probas': data['probas'],
            'targets': data['targets'],
            'predictions': data['predictions'],
            'arch': arch,
            'seed': seed
        }
    
    return predictions


def compute_multiclass_metrics(y_true, y_probas, y_pred, num_classes=NUM_CLASSES):
    """Compute multiclass metrics."""
    # Filter valid labels
    valid_mask = (y_true >= 0) & (y_true < num_classes)
    y_true = y_true[valid_mask]
    y_probas = y_probas[valid_mask]
    y_pred = y_pred[valid_mask]
    
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {'auc': np.nan, 'ap': np.nan, 'accuracy': np.nan, 'balanced_accuracy': np.nan}
    
    # AUC (macro-averaged, one-vs-rest)
    try:
        auc = roc_auc_score(y_true, y_probas, multi_class='ovr', average='macro', labels=list(range(num_classes)))
    except Exception as e:
        auc = np.nan
    
    # AP (macro-averaged)
    try:
        # One-hot encode targets
        y_true_onehot = np.zeros((len(y_true), num_classes))
        y_true_onehot[np.arange(len(y_true)), y_true] = 1
        ap = average_precision_score(y_true_onehot, y_probas, average='macro')
    except Exception as e:
        ap = np.nan
    
    # Accuracy
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    
    return {'auc': auc, 'ap': ap, 'accuracy': accuracy, 'balanced_accuracy': balanced_acc}


def evaluate_all(predictions: dict):
    """
    Main evaluation function for EMBED.
    
    For each model (arch, seed):
    - ID = test_ID (scanner 0)
    - OOD = test_OOD_s{2,3,4} (real scanner shift)
    - CF = cf_ID_s{2,3,4} (counterfactual scanner shift)
    - Perturbations = test_ID_{perturb}
    """
    results = []
    
    for model_key, datasets in predictions.items():
        parts = model_key.split("_")
        arch = parts[0]
        seed = int(parts[2])
        
        # Check for ID dataset
        if "test_ID" not in datasets:
            print(f"Missing test_ID for {model_key}")
            continue
        
        id_data = datasets["test_ID"]
        id_metrics = compute_multiclass_metrics(
            id_data['targets'], id_data['probas'], id_data['predictions']
        )
        
        result = {
            'model_key': model_key,
            'arch': arch,
            'seed': seed,
            'id_auc': id_metrics['auc'],
            'id_ap': id_metrics['ap'],
            'id_accuracy': id_metrics['accuracy'],
            'id_balanced_accuracy': id_metrics['balanced_accuracy'],
        }
        
        # OOD metrics for each scanner (2, 3, 4)
        for scanner_id in OOD_SCANNERS:
            ood_key = f"test_OOD_s{scanner_id}"
            cf_key = f"cf_ID_s{scanner_id}"
            
            if ood_key in datasets:
                ood_data = datasets[ood_key]
                ood_metrics = compute_multiclass_metrics(
                    ood_data['targets'], ood_data['probas'], ood_data['predictions']
                )
                result[f'ood_s{scanner_id}_auc'] = ood_metrics['auc']
                result[f'ood_s{scanner_id}_ap'] = ood_metrics['ap']
                result[f'ood_s{scanner_id}_accuracy'] = ood_metrics['accuracy']
                result[f'delta_real_s{scanner_id}_auc'] = ood_metrics['auc'] - id_metrics['auc']
                result[f'delta_real_s{scanner_id}_ap'] = ood_metrics['ap'] - id_metrics['ap']
            
            if cf_key in datasets:
                cf_data = datasets[cf_key]
                cf_metrics = compute_multiclass_metrics(
                    cf_data['targets'], cf_data['probas'], cf_data['predictions']
                )
                result[f'cf_s{scanner_id}_auc'] = cf_metrics['auc']
                result[f'cf_s{scanner_id}_ap'] = cf_metrics['ap']
                result[f'cf_s{scanner_id}_accuracy'] = cf_metrics['accuracy']
                result[f'delta_cf_s{scanner_id}_auc'] = cf_metrics['auc'] - id_metrics['auc']
                result[f'delta_cf_s{scanner_id}_ap'] = cf_metrics['ap'] - id_metrics['ap']
        
        # Perturbation metrics
        perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
        for perturb in perturbations:
            perturb_key = f"test_ID_{perturb}"
            if perturb_key in datasets:
                p_data = datasets[perturb_key]
                p_metrics = compute_multiclass_metrics(
                    p_data['targets'], p_data['probas'], p_data['predictions']
                )
                result[f'{perturb}_auc'] = p_metrics['auc']
                result[f'{perturb}_ap'] = p_metrics['ap']
                result[f'{perturb}_accuracy'] = p_metrics['accuracy']
                result[f'delta_{perturb}_auc'] = p_metrics['auc'] - id_metrics['auc']
                result[f'delta_{perturb}_ap'] = p_metrics['ap'] - id_metrics['ap']
        
        results.append(result)
    
    return pd.DataFrame(results)


def compute_fidelity(df: pd.DataFrame, metric: str = 'auc'):
    """
    Compute fidelity (MAE) for CF and each perturbation.
    Fidelity = |Δ_method - Δ_real|
    """
    fidelity = {}
    
    # For each OOD scanner
    for scanner_id in OOD_SCANNERS:
        delta_real = f'delta_real_s{scanner_id}_{metric}'
        delta_cf = f'delta_cf_s{scanner_id}_{metric}'
        
        if delta_real not in df.columns or delta_cf not in df.columns:
            continue
        
        valid = df[delta_real].notna() & df[delta_cf].notna()
        if valid.sum() == 0:
            continue
        
        err_cf = np.abs(df.loc[valid, delta_cf] - df.loc[valid, delta_real])
        fidelity[f'CF_s{scanner_id}'] = {'mean': err_cf.mean(), 'std': err_cf.std(), 'n': len(err_cf)}
    
    # Perturbation fidelity (compared to average OOD delta)
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    
    # Calculate average real delta across scanners
    real_deltas = []
    for scanner_id in OOD_SCANNERS:
        delta_real = f'delta_real_s{scanner_id}_{metric}'
        if delta_real in df.columns:
            real_deltas.append(df[delta_real])
    
    if real_deltas:
        avg_real_delta = pd.concat(real_deltas, axis=1).mean(axis=1)
        
        for perturb in perturbations:
            delta_p = f'delta_{perturb}_{metric}'
            if delta_p in df.columns:
                valid_p = df[delta_p].notna() & avg_real_delta.notna()
                if valid_p.sum() > 0:
                    err_p = np.abs(df.loc[valid_p, delta_p] - avg_real_delta.loc[valid_p])
                    fidelity[perturb] = {'mean': err_p.mean(), 'std': err_p.std(), 'n': len(err_p)}
    
    return fidelity


def compute_correlations(df: pd.DataFrame, metric: str = 'auc'):
    """Compute Pearson and Spearman correlations between deltas."""
    correlations = {}
    
    # For each OOD scanner
    for scanner_id in OOD_SCANNERS:
        delta_real = f'delta_real_s{scanner_id}_{metric}'
        delta_cf = f'delta_cf_s{scanner_id}_{metric}'
        
        if delta_real not in df.columns or delta_cf not in df.columns:
            continue
        
        valid = df[delta_real].notna() & df[delta_cf].notna()
        if valid.sum() < 3:
            continue
        
        try:
            pearson, p_pearson = pearsonr(df.loc[valid, delta_cf], df.loc[valid, delta_real])
            spearman, p_spearman = spearmanr(df.loc[valid, delta_cf], df.loc[valid, delta_real])
            correlations[f'CF_s{scanner_id}'] = {
                'pearson': pearson, 'p_pearson': p_pearson,
                'spearman': spearman, 'p_spearman': p_spearman
            }
        except:
            pass
    
    return correlations


def print_summary_table(df: pd.DataFrame, fidelity_auc: dict, fidelity_ap: dict, corr_auc: dict, corr_ap: dict):
    """Print formatted summary tables."""
    print("\n" + "="*80)
    print("EMBED MULTICLASS EVALUATION SUMMARY")
    print("="*80)
    
    # Performance summary by architecture
    print("\n--- ID Performance by Architecture ---")
    arch_summary = df.groupby('arch').agg({
        'id_auc': ['mean', 'std'],
        'id_ap': ['mean', 'std'],
        'id_accuracy': ['mean', 'std']
    })
    print(arch_summary.round(4))
    
    # OOD Performance
    print("\n--- OOD Performance by Scanner ---")
    for scanner_id in OOD_SCANNERS:
        ood_col = f'ood_s{scanner_id}_auc'
        cf_col = f'cf_s{scanner_id}_auc'
        if ood_col in df.columns and cf_col in df.columns:
            print(f"\nScanner {scanner_id}:")
            print(f"  Real OOD AUC: {df[ood_col].mean():.4f} ± {df[ood_col].std():.4f}")
            print(f"  CF AUC:       {df[cf_col].mean():.4f} ± {df[cf_col].std():.4f}")
    
    # Fidelity
    print("\n--- Fidelity (MAE of Deltas) ---")
    print(f"{'Method':<15} {'AUC MAE':<15} {'AP MAE':<15}")
    print("-" * 45)
    all_methods = set(list(fidelity_auc.keys()) + list(fidelity_ap.keys()))
    for method in sorted(all_methods):
        auc_val = fidelity_auc.get(method, {}).get('mean', np.nan)
        ap_val = fidelity_ap.get(method, {}).get('mean', np.nan)
        print(f"{method:<15} {auc_val:.4f} {'':8} {ap_val:.4f}")
    
    # Correlations
    print("\n--- Correlations (with Real OOD Deltas) ---")
    print(f"{'Method':<15} {'Spearman (AUC)':<18} {'Spearman (AP)':<18}")
    print("-" * 55)
    all_methods = set(list(corr_auc.keys()) + list(corr_ap.keys()))
    for method in sorted(all_methods):
        auc_corr = corr_auc.get(method, {}).get('spearman', np.nan)
        ap_corr = corr_ap.get(method, {}).get('spearman', np.nan)
        print(f"{method:<15} {auc_corr:.4f} {'':12} {ap_corr:.4f}")


def create_scatter_plots(df: pd.DataFrame, output_dir: Path, metric: str = 'auc'):
    """Create scatter plots comparing CF deltas to real OOD deltas."""
    n_scanners = len(OOD_SCANNERS)
    fig, axes = plt.subplots(1, n_scanners, figsize=(7*n_scanners, 5))
    if n_scanners == 1:
        axes = [axes]
    
    for idx, scanner_id in enumerate(OOD_SCANNERS):
        ax = axes[idx]
        delta_real = f'delta_real_s{scanner_id}_{metric}'
        delta_cf = f'delta_cf_s{scanner_id}_{metric}'
        
        if delta_real not in df.columns or delta_cf not in df.columns:
            ax.set_title(f'Scanner {scanner_id}\n(No data)')
            continue
        
        valid = df[delta_real].notna() & df[delta_cf].notna()
        
        # Color by architecture
        colors = {'resnet': 'C0', 'densenet': 'C1', 'vit': 'C2'}
        for arch in df['arch'].unique():
            mask = valid & (df['arch'] == arch)
            ax.scatter(df.loc[mask, delta_real], df.loc[mask, delta_cf], 
                      c=colors.get(arch, 'gray'), label=arch, alpha=0.7, s=50)
        
        # Perfect prediction line
        lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), 
                max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lims, lims, 'k--', alpha=0.5, label='y=x')
        
        ax.set_xlabel(f'Real OOD Delta ({metric.upper()})')
        ax.set_ylabel(f'CF Delta ({metric.upper()})')
        ax.set_title(f'Scanner {scanner_id}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'CF vs Real OOD Deltas ({metric.upper()})', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f'scatter_cf_vs_ood_{metric}.pdf', bbox_inches='tight')
    plt.savefig(output_dir / f'scatter_cf_vs_ood_{metric}.png', dpi=150, bbox_inches='tight')
    plt.close()


def create_scatter_plots_all_methods(df: pd.DataFrame, output_dir: Path, metric: str = 'auc'):
    """
    Create scatter plots of predicted vs real deltas for ALL methods.
    - One combined CF plot with all scanners
    - One plot per perturbation combining all scanners
    """
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    method_names = {
        'gamma': 'Gamma',
        'contrast': 'Contrast',
        'brightness': 'Brightness',
        'sharpness': 'Sharpness',
        'blur': 'Blur',
        'cf': 'Counterfactual'
    }
    
    # Methods: CF (combined) + perturbations
    all_methods = ['cf'] + perturbations
    
    n_methods = len(all_methods)
    n_cols = 3
    n_rows = 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
    axes = axes.flatten()
    
    # Colors for architectures, markers for scanners
    arch_colors = {'resnet': '#1f77b4', 'densenet': '#d4a017', 'vit': '#2ca02c'}
    scanner_markers = {2: 'o', 3: 's', 4: '^', 5: 'D'}
    
    for idx, method in enumerate(all_methods):
        ax = axes[idx]
        
        all_x = []
        all_y = []
        all_arch = []
        all_scanner = []
        
        if method == 'cf':
            # CF: combine all scanners - each scanner's CF delta vs its real OOD delta
            for scanner_id in OOD_SCANNERS:
                delta_cf = f'delta_cf_s{scanner_id}_{metric}'
                delta_real = f'delta_real_s{scanner_id}_{metric}'
                
                if delta_cf not in df.columns or delta_real not in df.columns:
                    continue
                
                valid = df[delta_cf].notna() & df[delta_real].notna()
                for _, row in df[valid].iterrows():
                    all_x.append(row[delta_real])
                    all_y.append(row[delta_cf])
                    all_arch.append(row['arch'])
                    all_scanner.append(scanner_id)
        else:
            # Perturbation: combine all scanners
            # For each scanner, compare perturbation delta vs real OOD delta for that scanner
            delta_method = f'delta_{method}_{metric}'
            
            if delta_method not in df.columns:
                ax.set_visible(False)
                continue
            
            for scanner_id in OOD_SCANNERS:
                delta_real = f'delta_real_s{scanner_id}_{metric}'
                
                if delta_real not in df.columns:
                    continue
                
                valid = df[delta_method].notna() & df[delta_real].notna()
                for _, row in df[valid].iterrows():
                    all_x.append(row[delta_real])
                    all_y.append(row[delta_method])
                    all_arch.append(row['arch'])
                    all_scanner.append(scanner_id)
        
        if len(all_x) < 2:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(method_names.get(method, method))
            continue
        
        all_x = np.array(all_x)
        all_y = np.array(all_y)
        all_arch = np.array(all_arch)
        all_scanner = np.array(all_scanner)
        
        # Scatter by architecture and scanner
        legend_handles = []
        legend_labels = []
        
        for arch in df['arch'].unique():
            for scanner_id in OOD_SCANNERS:
                mask = (all_arch == arch) & (all_scanner == scanner_id)
                if mask.sum() == 0:
                    continue
                scatter = ax.scatter(all_x[mask], all_y[mask],
                          c=arch_colors.get(arch, 'gray'), 
                          marker=scanner_markers.get(scanner_id, 'o'),
                          alpha=0.7, s=60, edgecolors='white', linewidths=0.5)
        
        # Create legend entries (architecture colors + scanner markers separately)
        for arch, color in arch_colors.items():
            if arch in df['arch'].unique():
                legend_handles.append(plt.scatter([], [], c=color, s=60, label=arch))
                legend_labels.append(arch)
        
        for scanner_id in OOD_SCANNERS:
            legend_handles.append(plt.scatter([], [], c='gray', marker=scanner_markers.get(scanner_id, 'o'), s=60, label=f'S{scanner_id}'))
            legend_labels.append(f'S{scanner_id}')
        
        # Calculate correlations
        try:
            pearson_r, pearson_p = pearsonr(all_x, all_y)
            spearman_r, spearman_p = spearmanr(all_x, all_y)
            corr_text = f'Pearson: r={pearson_r:.3f} (p={pearson_p:.3f})\nSpearman: ρ={spearman_r:.3f} (p={spearman_p:.3f})'
        except:
            corr_text = 'Correlation: N/A'
        
        # Identity line
        all_vals = np.concatenate([all_x, all_y])
        lims = [np.nanmin(all_vals) - 0.02, np.nanmax(all_vals) + 0.02]
        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        
        # Correlation text box
        ax.text(0.05, 0.95, corr_text, transform=ax.transAxes, fontsize=9,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel(f'Δ{metric.upper()} Real OOD')
        ax.set_ylabel(f'Δ{metric.upper()} Predicted')
        ax.set_title(method_names.get(method, method))
        ax.legend(legend_handles, legend_labels, loc='lower right', fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
    
    # Hide unused axes
    for idx in range(len(all_methods), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(f'Predicted vs Real {metric.upper()} Gap (All Methods, All Scanners)', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / f'scatter_all_methods_{metric}.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / f'scatter_all_methods_{metric}.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved scatter plot: {output_dir / f'scatter_all_methods_{metric}.png'}")


def create_bar_plots(df: pd.DataFrame, output_dir: Path):
    """Create bar plots showing performance across conditions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Build column list dynamically based on OOD_SCANNERS
    agg_cols = {'id_auc': 'mean'}
    labels = ['ID']
    cols = ['id_auc']
    
    for s in OOD_SCANNERS:
        agg_cols[f'ood_s{s}_auc'] = 'mean'
        agg_cols[f'cf_s{s}_auc'] = 'mean'
        labels.extend([f'OOD S{s}', f'CF S{s}'])
        cols.extend([f'ood_s{s}_auc', f'cf_s{s}_auc'])
    
    # Prepare data - only aggregate columns that exist
    existing_cols = {k: v for k, v in agg_cols.items() if k in df.columns}
    arch_data = df.groupby('arch').agg(existing_cols)
    
    # Plot AUC
    ax = axes[0]
    x = np.arange(len(arch_data))
    width = 0.10
    
    bars = []
    for i, (label, col) in enumerate(zip(labels, cols)):
        if col in arch_data.columns:
            bars.append(ax.bar(x + i*width, arch_data[col], width, label=label))
    
    ax.set_xlabel('Architecture')
    ax.set_ylabel('AUC')
    ax.set_title('AUC by Condition')
    ax.set_xticks(x + width * len(labels) / 2)
    ax.set_xticklabels(arch_data.index)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, axis='y', alpha=0.3)
    
    # Plot perturbation effects
    ax = axes[1]
    perturb_cols = ['id_auc', 'gamma_auc', 'contrast_auc', 'brightness_auc', 'sharpness_auc', 'blur_auc']
    perturb_labels = ['ID', 'Gamma', 'Contrast', 'Brightness', 'Sharpness', 'Blur']
    
    perturb_data = df.groupby('arch')[[c for c in perturb_cols if c in df.columns]].mean()
    
    for i, (label, col) in enumerate(zip(perturb_labels, perturb_cols)):
        if col in perturb_data.columns:
            ax.bar(x + i*width, perturb_data[col], width, label=label)
    
    ax.set_xlabel('Architecture')
    ax.set_ylabel('AUC')
    ax.set_title('AUC under Perturbations')
    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(perturb_data.index)
    ax.legend(fontsize=8)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'bar_plots_performance.pdf', bbox_inches='tight')
    plt.savefig(output_dir / 'bar_plots_performance.png', dpi=150, bbox_inches='tight')
    plt.close()


def create_correlation_summary_plot(df: pd.DataFrame, output_dir: Path):
    """Create a summary bar plot showing correlations for all methods and metrics."""
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    scanners = OOD_SCANNERS
    
    # CF methods (one per scanner) + perturbations
    all_methods = [f'cf_s{s}' for s in scanners] + perturbations
    method_names = {
        'gamma': 'Gamma', 'contrast': 'Contrast', 
        'brightness': 'Bright.', 'sharpness': 'Sharp.', 'blur': 'Blur'
    }
    # Add CF method names dynamically
    for s in scanners:
        method_names[f'cf_s{s}'] = f'CF→S{s}'
    metrics = [('auc', 'AUC'), ('ap', 'AP')]
    
    # Compute average OOD delta for perturbations
    avg_real_delta = {}
    for metric, _ in metrics:
        real_deltas = []
        for scanner_id in scanners:
            delta_real = f'delta_real_s{scanner_id}_{metric}'
            if delta_real in df.columns:
                real_deltas.append(df[delta_real])
        if real_deltas:
            avg_real_delta[metric] = pd.concat(real_deltas, axis=1).mean(axis=1)
    
    # Collect correlation data
    pearson_data = {metric: [] for metric, _ in metrics}
    spearman_data = {metric: [] for metric, _ in metrics}
    method_labels = []
    
    for method in all_methods:
        method_labels.append(method_names.get(method, method))
        
        for metric, _ in metrics:
            if method.startswith('cf_s'):
                # CF method: correlate with corresponding scanner
                scanner_id = int(method.split('_s')[1])
                delta_real = f'delta_real_s{scanner_id}_{metric}'
                delta_method = f'delta_cf_s{scanner_id}_{metric}'
                
                if delta_real in df.columns and delta_method in df.columns:
                    valid = df[delta_real].notna() & df[delta_method].notna()
                    if valid.sum() >= 3:
                        try:
                            pr, _ = pearsonr(df.loc[valid, delta_real], df.loc[valid, delta_method])
                            sr, _ = spearmanr(df.loc[valid, delta_real], df.loc[valid, delta_method])
                            pearson_data[metric].append(pr)
                            spearman_data[metric].append(sr)
                            continue
                        except:
                            pass
            else:
                # Perturbation: correlate with average OOD delta
                delta_method = f'delta_{method}_{metric}'
                
                if delta_method in df.columns and metric in avg_real_delta:
                    valid = avg_real_delta[metric].notna() & df[delta_method].notna()
                    if valid.sum() >= 3:
                        try:
                            pr, _ = pearsonr(avg_real_delta[metric][valid], df.loc[valid, delta_method])
                            sr, _ = spearmanr(avg_real_delta[metric][valid], df.loc[valid, delta_method])
                            pearson_data[metric].append(pr)
                            spearman_data[metric].append(sr)
                            continue
                        except:
                            pass
            
            pearson_data[metric].append(np.nan)
            spearman_data[metric].append(np.nan)
    
    # Create bar plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(method_labels))
    width = 0.35
    colors = ['#1f77b4', '#ff7f0e']
    
    # Pearson plot
    ax = axes[0]
    for i, (metric, metric_name) in enumerate(metrics):
        offset = (i - 0.5) * width
        ax.bar(x + offset, pearson_data[metric], width, label=metric_name, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Method')
    ax.set_ylabel('Pearson Correlation (r)')
    ax.set_title('Pearson Correlation: Predicted vs Real Δ')
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, rotation=45, ha='right')
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylim(-1, 1)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Spearman plot
    ax = axes[1]
    for i, (metric, metric_name) in enumerate(metrics):
        offset = (i - 0.5) * width
        ax.bar(x + offset, spearman_data[metric], width, label=metric_name, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Method')
    ax.set_ylabel('Spearman Correlation (ρ)')
    ax.set_title('Spearman Correlation: Predicted vs Real Δ')
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, rotation=45, ha='right')
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylim(-1, 1)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'correlation_summary.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / 'correlation_summary.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved correlation summary: {output_dir / 'correlation_summary.png'}")


def create_bar_plots_by_scanner(df: pd.DataFrame, output_dir: Path, metric: str = 'auc'):
    """
    Create bar plots showing delta metrics grouped by scanner shift.
    Groups: CF_s2 OOD_s2 | CF_s3 OOD_s3 | CF_s4 OOD_s4 | perturbations
    """
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    condition_map = {
        'gamma': 'GC',      # Gamma Correction
        'contrast': 'CC',   # Contrast Change
        'brightness': 'BC', # Brightness Change
        'sharpness': 'SC',  # Sharpness Change
        'blur': 'GB',       # Gaussian Blur
    }
    
    arch_colors = {
        'resnet': '#1f77b4',    # blue
        'densenet': '#d4a017',  # gold/yellow
        'vit': '#2ca02c'        # green
    }
    
    metric_name = metric.upper()
    
    # Collect data grouped by scanner shift
    conditions = []
    arch_means = {arch: [] for arch in df['arch'].unique()}
    arch_stds = {arch: [] for arch in df['arch'].unique()}
    
    # Add CF and OOD pairs for each scanner
    for scanner_id in OOD_SCANNERS:
        # CF delta for this scanner
        delta_cf = f'delta_cf_s{scanner_id}_{metric}'
        if delta_cf in df.columns:
            has_data = False
            for arch in df['arch'].unique():
                arch_data = df[df['arch'] == arch][delta_cf].dropna()
                if len(arch_data) > 0:
                    arch_means[arch].append(arch_data.mean())
                    arch_stds[arch].append(arch_data.std() if len(arch_data) > 1 else 0)
                    has_data = True
                else:
                    arch_means[arch].append(np.nan)
                    arch_stds[arch].append(np.nan)
            if has_data:
                conditions.append(f'CF_s{scanner_id}')
            else:
                for arch in arch_means:
                    arch_means[arch].pop()
                    arch_stds[arch].pop()
        
        # OOD (real) delta for this scanner
        delta_real = f'delta_real_s{scanner_id}_{metric}'
        if delta_real in df.columns:
            has_data = False
            for arch in df['arch'].unique():
                arch_data = df[df['arch'] == arch][delta_real].dropna()
                if len(arch_data) > 0:
                    arch_means[arch].append(arch_data.mean())
                    arch_stds[arch].append(arch_data.std() if len(arch_data) > 1 else 0)
                    has_data = True
                else:
                    arch_means[arch].append(np.nan)
                    arch_stds[arch].append(np.nan)
            if has_data:
                conditions.append(f'OOD_s{scanner_id}')
            else:
                for arch in arch_means:
                    arch_means[arch].pop()
                    arch_stds[arch].pop()
    
    # Add perturbation deltas
    for perturb in perturbations:
        delta_col = f'delta_{perturb}_{metric}'
        if delta_col in df.columns:
            has_data = False
            for arch in df['arch'].unique():
                arch_data = df[df['arch'] == arch][delta_col].dropna()
                if len(arch_data) > 0:
                    arch_means[arch].append(arch_data.mean())
                    arch_stds[arch].append(arch_data.std() if len(arch_data) > 1 else 0)
                    has_data = True
                else:
                    arch_means[arch].append(np.nan)
                    arch_stds[arch].append(np.nan)
            if has_data:
                conditions.append(condition_map.get(perturb, perturb.upper()))
            else:
                for arch in arch_means:
                    arch_means[arch].pop()
                    arch_stds[arch].pop()
    
    if len(conditions) == 0:
        return
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = np.arange(len(conditions))
    n_archs = len(arch_means)
    width = 0.8 / n_archs
    
    for i, (arch, means) in enumerate(arch_means.items()):
        stds = arch_stds[arch]
        offset = (i - n_archs/2 + 0.5) * width
        color = arch_colors.get(arch, f'C{i}')
        
        bars = ax.bar(x + offset, means, width, 
                     label=arch.capitalize(), color=color, alpha=0.8)
        ax.errorbar(x + offset, means, yerr=stds, 
                   fmt='none', color='black', capsize=3)
    
    ax.set_xlabel('Test Condition', fontsize=12)
    ax.set_ylabel(f'Δ{metric_name} vs ID', fontsize=12)
    ax.set_title(f'Performance Gap Predictions by Scanner Shift ({metric_name})', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=10, rotation=45, ha='right')
    ax.legend(loc='best')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add vertical separators between scanner groups
    for sep_pos in [1.5, 3.5, 5.5]:
        if sep_pos < len(conditions):
            ax.axvline(x=sep_pos, color='gray', linestyle=':', alpha=0.5)
    
    # Invert y-axis if most values are negative (performance drops)
    all_means = [m for arch_m in arch_means.values() for m in arch_m if not np.isnan(m)]
    if all_means and np.mean(all_means) < 0:
        ax.invert_yaxis()
    
    plt.tight_layout()
    filename = f'bar_delta_{metric}_by_scanner.png'
    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / filename.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved bar plot: {output_dir / filename}")


def create_fidelity_comparison_plot(df: pd.DataFrame, output_dir: Path):
    """Create bar plot comparing fidelity (MAE) across methods for each scanner."""
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    scanners = OOD_SCANNERS
    metrics = [('auc', 'AUC'), ('ap', 'AP')]
    
    for metric, metric_name in metrics:
        # Compute MAE for each method vs each scanner's real OOD
        fidelity_data = {}
        
        for scanner_id in scanners:
            delta_real = f'delta_real_s{scanner_id}_{metric}'
            delta_cf = f'delta_cf_s{scanner_id}_{metric}'
            
            if delta_real not in df.columns:
                continue
            
            # CF fidelity
            if delta_cf in df.columns:
                valid = df[delta_real].notna() & df[delta_cf].notna()
                if valid.sum() > 0:
                    mae = np.abs(df.loc[valid, delta_cf] - df.loc[valid, delta_real]).mean()
                    fidelity_data[f'CF→S{scanner_id}'] = fidelity_data.get(f'CF→S{scanner_id}', [])
                    fidelity_data[f'CF→S{scanner_id}'].append(mae)
            
            # Perturbation fidelity
            for perturb in perturbations:
                delta_p = f'delta_{perturb}_{metric}'
                if delta_p in df.columns:
                    valid = df[delta_real].notna() & df[delta_p].notna()
                    if valid.sum() > 0:
                        mae = np.abs(df.loc[valid, delta_p] - df.loc[valid, delta_real]).mean()
                        fidelity_data[perturb.capitalize()] = fidelity_data.get(perturb.capitalize(), [])
                        fidelity_data[perturb.capitalize()].append(mae)
        
        if not fidelity_data:
            continue
        
        # Average fidelity across scanners for perturbations
        avg_fidelity = {k: np.mean(v) for k, v in fidelity_data.items()}
        
        # Create bar plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        methods = list(avg_fidelity.keys())
        values = list(avg_fidelity.values())
        
        # Color CF methods differently
        colors = ['#2ca02c' if 'CF' in m else '#1f77b4' for m in methods]
        
        bars = ax.bar(methods, values, color=colors, alpha=0.8)
        
        ax.set_xlabel('Method')
        ax.set_ylabel(f'Mean Absolute Error (MAE)')
        ax.set_title(f'Fidelity Comparison: Predicted vs Real OOD Δ{metric_name}')
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f'{val:.4f}',
                   ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_dir / f'fidelity_comparison_{metric}.png', dpi=150, bbox_inches='tight')
        plt.savefig(output_dir / f'fidelity_comparison_{metric}.pdf', bbox_inches='tight')
        plt.close()
        print(f"Saved fidelity comparison plot: {output_dir / f'fidelity_comparison_{metric}.png'}")


def create_correlation_heatmap(df: pd.DataFrame, output_dir: Path, metric: str = 'auc'):
    """Create a heatmap showing correlations between all methods."""
    scanners = OOD_SCANNERS
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    
    # Columns to correlate
    columns = []
    col_labels = []
    
    # Add CF deltas
    for s in scanners:
        col = f'delta_cf_s{s}_{metric}'
        if col in df.columns:
            columns.append(col)
            col_labels.append(f'CF→S{s}')
    
    # Add real OOD deltas
    for s in scanners:
        col = f'delta_real_s{s}_{metric}'
        if col in df.columns:
            columns.append(col)
            col_labels.append(f'OOD S{s}')
    
    # Add perturbation deltas
    for p in perturbations:
        col = f'delta_{p}_{metric}'
        if col in df.columns:
            columns.append(col)
            col_labels.append(p.capitalize())
    
    if len(columns) < 2:
        print(f"Not enough columns for correlation heatmap ({metric})")
        return
    
    # Compute correlation matrix
    corr_matrix = df[columns].corr(method='spearman')
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    
    im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Spearman Correlation', rotation=-90, va="bottom")
    
    # Axis labels
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha='right')
    ax.set_yticklabels(col_labels)
    
    # Add correlation values as text
    for i in range(len(col_labels)):
        for j in range(len(col_labels)):
            val = corr_matrix.values[i, j]
            color = 'white' if abs(val) > 0.5 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=8)
    
    ax.set_title(f'Delta Correlation Heatmap ({metric.upper()})', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'correlation_heatmap_{metric}.png', dpi=150, bbox_inches='tight')
    plt.savefig(output_dir / f'correlation_heatmap_{metric}.pdf', bbox_inches='tight')
    plt.close()
    print(f"Saved correlation heatmap: {output_dir / f'correlation_heatmap_{metric}.png'}")


def main():
    import yaml
    
    parser = argparse.ArgumentParser(description='Evaluate EMBED multiclass stress test predictions')
    parser.add_argument('--config', type=str,
                        default='config_embed.yaml',
                        help='Path to config YAML file')
    parser.add_argument('--pred_dir', type=str, 
                        default=None,
                        help='Directory containing prediction .npz files (overrides config)')
    parser.add_argument('--output_dir', type=str,
                        default=None,
                        help='Directory for output plots and tables (overrides config)')
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = Path(__file__).parent
    
    # Load config
    config_path = script_dir / args.config if not Path(args.config).is_absolute() else Path(args.config)
    print(f"Loading configuration from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Predictions and output directories default to the central config paths,
    # matching where stress_testing/run_embed.py writes the .npz predictions.
    if args.pred_dir:
        pred_dir = Path(args.pred_dir)
    else:
        pred_dir = Path(PREDICTIONS_DIR) / "embed"

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(RESULTS_DIR) / "embed"
    
    print(f"Loading predictions from: {pred_dir}")
    predictions = load_predictions(pred_dir)
    print(f"Loaded {len(predictions)} models")
    
    if len(predictions) == 0:
        print("No predictions found!")
        return
    
    # Print dataset names for first model
    first_model = list(predictions.keys())[0]
    print(f"\nDatasets for {first_model}:")
    for ds in sorted(predictions[first_model].keys()):
        print(f"  - {ds}")
    
    # Evaluate
    print("\nComputing metrics...")
    df = evaluate_all(predictions)
    
    if len(df) == 0:
        print("No valid results to evaluate!")
        return
    
    print(f"\nEvaluation dataframe shape: {df.shape}")
    
    # Save raw results
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'evaluation_results.csv', index=False)
    print(f"Saved raw results to: {output_dir / 'evaluation_results.csv'}")
    
    # Compute fidelity
    fidelity_auc = compute_fidelity(df, 'auc')
    fidelity_ap = compute_fidelity(df, 'ap')
    
    # Compute correlations
    corr_auc = compute_correlations(df, 'auc')
    corr_ap = compute_correlations(df, 'ap')
    
    # Print summary
    print_summary_table(df, fidelity_auc, fidelity_ap, corr_auc, corr_ap)
    
    # Create plots
    print("\nGenerating plots...")
    
    # Basic CF scatter plots
    create_scatter_plots(df, output_dir, 'auc')
    create_scatter_plots(df, output_dir, 'ap')
    
    # Comprehensive scatter plots for all methods
    create_scatter_plots_all_methods(df, output_dir, 'auc')
    create_scatter_plots_all_methods(df, output_dir, 'ap')
    
    # Basic bar plots
    create_bar_plots(df, output_dir)
    
    # Bar plots grouped by scanner shift (CF_s2 OOD_s2 | CF_s3 OOD_s3 | ...)
    create_bar_plots_by_scanner(df, output_dir, 'auc')
    create_bar_plots_by_scanner(df, output_dir, 'ap')
    
    # Correlation summary
    create_correlation_summary_plot(df, output_dir)
    
    # Fidelity comparison
    create_fidelity_comparison_plot(df, output_dir)
    
    # Correlation heatmap
    create_correlation_heatmap(df, output_dir, 'auc')
    create_correlation_heatmap(df, output_dir, 'ap')
    
    print(f"\n{'='*60}")
    print(f"Evaluation complete. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
