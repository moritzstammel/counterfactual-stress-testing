#!/usr/bin/env python3
"""
Evaluate dual shift predictions and generate:
1. Delta AP bar plots (one per trained_on domain)
2. Correlation plots for AP (CF delta vs Real OOD delta)
"""

import sys

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import warnings
warnings.filterwarnings('ignore')

from config.paths import PREDICTIONS_DIR, RESULTS_DIR


def load_dual_shift_predictions(pred_dir: Path, train_domain: str = None, seeds: list = None) -> pd.DataFrame:
    """
    Load all dual shift predictions and compute metrics.
    
    Structure (with train_domain): pred_dir/{train_domain}/{model_type}/{seed_X}/*.npz
    Structure (legacy): pred_dir/{model_type}/{seed_X}/*.npz
    
    Files: test_ID.npz, test_OOD.npz, cf_test_ID.npz, cf_test_OOD.npz, test_ID_{perturb}.npz
    
    Args:
        seeds: List of seeds to include (default: all seeds found)
    """
    records = []
    
    # If train_domain specified, look in that subdirectory
    if train_domain:
        search_dir = pred_dir / train_domain
    else:
        search_dir = pred_dir
    
    for model_type in ['resnet', 'densenet', 'vit']:
        model_dir = search_dir / model_type
        if not model_dir.exists():
            continue
            
        for seed_dir in model_dir.iterdir():
            if not seed_dir.is_dir() or not seed_dir.name.startswith('seed_'):
                continue
            
            seed = int(seed_dir.name.split('_')[1])
            
            # Filter by seed if specified
            if seeds is not None and seed not in seeds:
                continue
            
            # Load all prediction files for this model/seed
            metrics = {}
            for npz_file in seed_dir.glob('*.npz'):
                dataset_name = npz_file.stem  # e.g., test_ID, cf_test_OOD, test_ID_gamma
                
                try:
                    data = np.load(npz_file)
                    
                    # Handle different key naming conventions
                    if 'labels' in data.files:
                        labels = data['labels']
                        probs = data['probs']
                    elif 'y_true' in data.files:
                        labels = data['y_true']
                        probs = data['y_probas']
                    else:
                        print(f"Unknown keys in {npz_file}: {data.files}")
                        continue
                    
                    # Compute metrics
                    if len(labels) > 0 and len(np.unique(labels)) > 1:
                        auc = roc_auc_score(labels, probs)
                        ap = average_precision_score(labels, probs)
                        preds = (probs >= 0.5).astype(int)
                        acc = accuracy_score(labels, preds)
                    else:
                        auc, ap, acc = np.nan, np.nan, np.nan
                    
                    metrics[dataset_name] = {'auc': auc, 'ap': ap, 'acc': acc, 'n_samples': len(labels)}
                except Exception as e:
                    print(f"Error loading {npz_file}: {e}")
                    continue
            
            if not metrics:
                continue
            
            # Build record
            record = {
                'model': model_type,
                'seed': seed,
                'model_key': f'{model_type}_seed_{seed}',
            }
            
            # ID metrics
            if 'test_ID' in metrics:
                record['id_auc'] = metrics['test_ID']['auc']
                record['id_ap'] = metrics['test_ID']['ap']
                record['id_acc'] = metrics['test_ID']['acc']
                record['id_n'] = metrics['test_ID']['n_samples']
            
            # OOD metrics
            if 'test_OOD' in metrics:
                record['ood_auc'] = metrics['test_OOD']['auc']
                record['ood_ap'] = metrics['test_OOD']['ap']
                record['ood_acc'] = metrics['test_OOD']['acc']
                record['ood_n'] = metrics['test_OOD']['n_samples']
            
            # CF metrics
            if 'cf_test_ID' in metrics:
                record['cf_id_auc'] = metrics['cf_test_ID']['auc']
                record['cf_id_ap'] = metrics['cf_test_ID']['ap']
                record['cf_id_acc'] = metrics['cf_test_ID']['acc']
            
            if 'cf_test_OOD' in metrics:
                record['cf_ood_auc'] = metrics['cf_test_OOD']['auc']
                record['cf_ood_ap'] = metrics['cf_test_OOD']['ap']
                record['cf_ood_acc'] = metrics['cf_test_OOD']['acc']
            
            # Perturbation metrics
            perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
            for perturb in perturbations:
                key = f'test_ID_{perturb}'
                if key in metrics:
                    record[f'{perturb}_auc'] = metrics[key]['auc']
                    record[f'{perturb}_ap'] = metrics[key]['ap']
                    record[f'{perturb}_acc'] = metrics[key]['acc']
            
            records.append(record)
    
    df = pd.DataFrame(records)
    
    # Compute deltas (OOD - ID and CF - ID)
    if 'id_auc' in df.columns and 'ood_auc' in df.columns:
        df['delta_real_auc'] = df['ood_auc'] - df['id_auc']
        df['delta_real_ap'] = df['ood_ap'] - df['id_ap']
        df['delta_real_acc'] = df['ood_acc'] - df['id_acc']
    
    # CF delta should use cf_test_OOD (counterfactual of OOD domain) - test_ID
    # This predicts: "how much would performance drop on CF-transformed OOD images"
    if 'id_auc' in df.columns and 'cf_ood_auc' in df.columns:
        df['delta_cf_auc'] = df['cf_ood_auc'] - df['id_auc']
        df['delta_cf_ap'] = df['cf_ood_ap'] - df['id_ap']
        df['delta_cf_acc'] = df['cf_ood_acc'] - df['id_acc']
    
    # Perturbation deltas
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    for perturb in perturbations:
        if f'{perturb}_auc' in df.columns and 'id_auc' in df.columns:
            df[f'delta_{perturb}_auc'] = df[f'{perturb}_auc'] - df['id_auc']
            df[f'delta_{perturb}_ap'] = df[f'{perturb}_ap'] - df['id_ap']
            df[f'delta_{perturb}_acc'] = df[f'{perturb}_acc'] - df['id_acc']
    
    return df


def create_delta_bar_plot(df: pd.DataFrame, metric: str, output_dir: Path, title_suffix: str = ""):
    """Create bar plot showing deltas for different stress tests."""
    
    # Collect delta data
    delta_cols = ['delta_real', 'delta_cf'] + [f'delta_{p}' for p in ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']]
    delta_labels = ['Real OOD', 'CF'] + ['Gamma', 'Contrast', 'Brightness', 'Sharpness', 'Blur']
    
    # Filter to existing columns
    metric_suffix = f'_{metric}'
    existing_cols = [col for col in [f'{d}{metric_suffix}' for d in delta_cols] if col in df.columns]
    existing_labels = [delta_labels[i] for i, col in enumerate([f'{d}{metric_suffix}' for d in delta_cols]) if col in df.columns]
    
    if not existing_cols:
        print(f"No delta columns found for metric {metric}")
        return
    
    # Aggregate by model type
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = df['model'].unique()
    x = np.arange(len(existing_labels))
    width = 0.25
    
    colors = {'resnet': '#1f77b4', 'densenet': '#ff7f0e', 'vit': '#2ca02c'}
    
    for i, model in enumerate(models):
        model_df = df[df['model'] == model]
        means = [model_df[col].mean() for col in existing_cols]
        stds = [model_df[col].std() for col in existing_cols]
        
        bars = ax.bar(x + i * width, means, width, label=model.upper(), 
                     color=colors.get(model, f'C{i}'), yerr=stds, capsize=3)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Stress Test')
    ax.set_ylabel(f'Δ {metric.upper()}')
    ax.set_title(f'Performance Drop (Δ {metric.upper()}) by Stress Test{title_suffix}')
    ax.set_xticks(x + width)
    ax.set_xticklabels(existing_labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filename = f'bar_delta_{metric}{title_suffix.replace(" ", "_").replace("(", "").replace(")", "")}.png'
    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / filename}")


def create_correlation_scatter(df: pd.DataFrame, metric: str, output_dir: Path, title_suffix: str = ""):
    """Create scatter plot showing CF delta vs Real OOD delta with correlation."""
    
    real_col = f'delta_real_{metric}'
    cf_col = f'delta_cf_{metric}'
    
    if real_col not in df.columns or cf_col not in df.columns:
        print(f"Missing columns for correlation: {real_col} or {cf_col}")
        return
    
    # Filter valid data
    valid = df[real_col].notna() & df[cf_col].notna()
    plot_df = df[valid].copy()
    
    if len(plot_df) < 3:
        print(f"Not enough data points for correlation ({len(plot_df)})")
        return
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Plot by model type
    colors = {'resnet': '#1f77b4', 'densenet': '#ff7f0e', 'vit': '#2ca02c'}
    markers = {'resnet': 'o', 'densenet': 's', 'vit': '^'}
    
    for model in plot_df['model'].unique():
        model_data = plot_df[plot_df['model'] == model]
        ax.scatter(model_data[real_col], model_data[cf_col], 
                  c=colors.get(model, 'gray'), marker=markers.get(model, 'o'),
                  s=100, label=model.upper(), alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # Compute correlation
    r_pearson, p_pearson = pearsonr(plot_df[real_col], plot_df[cf_col])
    r_spearman, p_spearman = spearmanr(plot_df[real_col], plot_df[cf_col])
    
    # Add regression line
    z = np.polyfit(plot_df[real_col], plot_df[cf_col], 1)
    p = np.poly1d(z)
    x_line = np.linspace(plot_df[real_col].min(), plot_df[real_col].max(), 100)
    ax.plot(x_line, p(x_line), 'r--', alpha=0.8, label='Regression')
    
    # Perfect prediction line
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, 'k:', alpha=0.5, label='y=x (perfect)')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    
    # Add correlation text
    corr_text = f'Pearson r = {r_pearson:.3f} (p={p_pearson:.3f})\nSpearman ρ = {r_spearman:.3f} (p={p_spearman:.3f})\nN = {len(plot_df)}'
    ax.text(0.05, 0.95, corr_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel(f'Real OOD Δ {metric.upper()}')
    ax.set_ylabel(f'CF Δ {metric.upper()}')
    ax.set_title(f'CF vs Real OOD Performance Drop{title_suffix}')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = f'correlation_{metric}{title_suffix.replace(" ", "_").replace("(", "").replace(")", "")}.png'
    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / filename}")


def create_perturbation_correlation_plot(df: pd.DataFrame, metric: str, output_dir: Path, title_suffix: str = ""):
    """Create scatter plot comparing perturbation deltas vs Real OOD delta."""
    
    real_col = f'delta_real_{metric}'
    if real_col not in df.columns:
        return
    
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    perturb_cols = [f'delta_{p}_{metric}' for p in perturbations if f'delta_{p}_{metric}' in df.columns]
    perturb_names = [p for p in perturbations if f'delta_{p}_{metric}' in df.columns]
    
    if not perturb_cols:
        return
    
    n_plots = len(perturb_cols)
    n_cols = min(3, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
    axes = np.atleast_1d(axes).flatten()
    
    colors = {'resnet': '#1f77b4', 'densenet': '#ff7f0e', 'vit': '#2ca02c'}
    markers = {'resnet': 'o', 'densenet': 's', 'vit': '^'}
    
    for idx, (perturb_col, perturb_name) in enumerate(zip(perturb_cols, perturb_names)):
        ax = axes[idx]
        
        valid = df[real_col].notna() & df[perturb_col].notna()
        plot_df = df[valid]
        
        if len(plot_df) < 3:
            ax.set_visible(False)
            continue
        
        for model in plot_df['model'].unique():
            model_data = plot_df[plot_df['model'] == model]
            ax.scatter(model_data[real_col], model_data[perturb_col],
                      c=colors.get(model, 'gray'), marker=markers.get(model, 'o'),
                      s=80, label=model.upper(), alpha=0.7)
        
        # Correlation
        r, p = pearsonr(plot_df[real_col], plot_df[perturb_col])
        
        # Regression line
        z = np.polyfit(plot_df[real_col], plot_df[perturb_col], 1)
        poly = np.poly1d(z)
        x_line = np.linspace(plot_df[real_col].min(), plot_df[real_col].max(), 50)
        ax.plot(x_line, poly(x_line), 'r--', alpha=0.7)
        
        ax.set_xlabel(f'Real OOD Δ {metric.upper()}')
        ax.set_ylabel(f'{perturb_name.capitalize()} Δ {metric.upper()}')
        ax.set_title(f'{perturb_name.capitalize()} (r={r:.3f}, p={p:.3f})')
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc='best', fontsize=8)
    
    # Hide unused axes
    for idx in range(len(perturb_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(f'Perturbation Deltas vs Real OOD Delta ({metric.upper()}){title_suffix}', fontsize=14)
    plt.tight_layout()
    filename = f'perturbation_correlations_{metric}{title_suffix.replace(" ", "_").replace("(", "").replace(")", "")}.png'
    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / filename}")


def print_summary(df: pd.DataFrame):
    """Print summary statistics."""
    print("\n" + "="*60)
    print("DUAL SHIFT EVALUATION SUMMARY")
    print("="*60)
    
    print(f"\nTotal models: {len(df)}")
    print(f"Architectures: {df['model'].value_counts().to_dict()}")
    
    print("\n--- ID Performance ---")
    for metric in ['auc', 'ap', 'acc']:
        col = f'id_{metric}'
        if col in df.columns:
            print(f"  {metric.upper()}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    
    print("\n--- OOD Performance ---")
    for metric in ['auc', 'ap', 'acc']:
        col = f'ood_{metric}'
        if col in df.columns:
            print(f"  {metric.upper()}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    
    print("\n--- Real OOD Delta (OOD - ID) ---")
    for metric in ['auc', 'ap', 'acc']:
        col = f'delta_real_{metric}'
        if col in df.columns:
            print(f"  Δ {metric.upper()}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    
    print("\n--- CF Delta (CF - ID) ---")
    for metric in ['auc', 'ap', 'acc']:
        col = f'delta_cf_{metric}'
        if col in df.columns:
            print(f"  Δ {metric.upper()}: {df[col].mean():.4f} ± {df[col].std():.4f}")
    
    print("\n--- Correlations (CF delta vs Real OOD delta) ---")
    for metric in ['auc', 'ap']:
        real_col = f'delta_real_{metric}'
        cf_col = f'delta_cf_{metric}'
        if real_col in df.columns and cf_col in df.columns:
            valid = df[real_col].notna() & df[cf_col].notna()
            if valid.sum() >= 3:
                r_pearson, p_pearson = pearsonr(df.loc[valid, real_col], df.loc[valid, cf_col])
                r_spearman, p_spearman = spearmanr(df.loc[valid, real_col], df.loc[valid, cf_col])
                print(f"  {metric.upper()}: Pearson r={r_pearson:.4f} (p={p_pearson:.4f}), Spearman ρ={r_spearman:.4f} (p={p_spearman:.4f})")
    
    # MAE for each stress testing method
    print("\n--- MAE (Prediction Error vs Real OOD Delta) ---")
    methods = ['cf', 'gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    method_names = ['Counterfactual', 'Gamma', 'Contrast', 'Brightness', 'Sharpness', 'Blur']
    
    for metric in ['auc', 'ap']:
        print(f"\n  {metric.upper()}:")
        real_col = f'delta_real_{metric}'
        if real_col not in df.columns:
            continue
        
        for method, method_name in zip(methods, method_names):
            pred_col = f'delta_{method}_{metric}'
            if pred_col in df.columns:
                valid = df[real_col].notna() & df[pred_col].notna()
                if valid.sum() > 0:
                    mae = np.abs(df.loc[valid, pred_col] - df.loc[valid, real_col]).mean()
                    std = np.abs(df.loc[valid, pred_col] - df.loc[valid, real_col]).std()
                    print(f"    {method_name:<15}: MAE = {mae:.4f} ± {std:.4f}")
    
    print("\n--- Per-Architecture Breakdown ---")
    for model in df['model'].unique():
        model_df = df[df['model'] == model]
        print(f"\n{model.upper()} (n={len(model_df)}):")
        for metric in ['auc', 'ap']:
            real_col = f'delta_real_{metric}'
            cf_col = f'delta_cf_{metric}'
            if real_col in model_df.columns and cf_col in model_df.columns:
                print(f"  Δ Real {metric.upper()}: {model_df[real_col].mean():.4f} ± {model_df[real_col].std():.4f}")
                print(f"  Δ CF {metric.upper()}:   {model_df[cf_col].mean():.4f} ± {model_df[cf_col].std():.4f}")
                # MAE for this model
                valid = model_df[real_col].notna() & model_df[cf_col].notna()
                if valid.sum() > 0:
                    mae = np.abs(model_df.loc[valid, cf_col] - model_df.loc[valid, real_col]).mean()
                    print(f"  MAE CF {metric.upper()}:  {mae:.4f}")


def compute_mae_table(df: pd.DataFrame, output_dir: Path, title_suffix: str = ""):
    """Compute MAE for each stress testing method and save as CSV + bar plot."""
    
    methods = ['cf', 'gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    method_names = ['Counterfactual', 'Gamma', 'Contrast', 'Brightness', 'Sharpness', 'Blur']
    
    mae_records = []
    
    for metric in ['auc', 'ap']:
        real_col = f'delta_real_{metric}'
        if real_col not in df.columns:
            continue
        
        for method, method_name in zip(methods, method_names):
            pred_col = f'delta_{method}_{metric}'
            if pred_col not in df.columns:
                continue
            
            valid = df[real_col].notna() & df[pred_col].notna()
            if valid.sum() == 0:
                continue
            
            errors = np.abs(df.loc[valid, pred_col] - df.loc[valid, real_col])
            mae = errors.mean()
            mae_std = errors.std()
            
            # Also compute correlation
            r, p = pearsonr(df.loc[valid, real_col], df.loc[valid, pred_col]) if valid.sum() >= 3 else (np.nan, np.nan)
            
            mae_records.append({
                'method': method_name,
                'metric': metric.upper(),
                'mae': mae,
                'mae_std': mae_std,
                'pearson_r': r,
                'pearson_p': p,
                'n_samples': valid.sum()
            })
    
    if not mae_records:
        return None
    
    mae_df = pd.DataFrame(mae_records)
    
    # Save separate CSVs for AP and AUC
    suffix_clean = title_suffix.replace(" ", "_").replace("(", "").replace(")", "")
    
    for metric in ['AUC', 'AP']:
        metric_df = mae_df[mae_df['metric'] == metric]
        if not metric_df.empty:
            csv_path = output_dir / f'mae_table_{metric.lower()}{suffix_clean}.csv'
            metric_df.to_csv(csv_path, index=False)
            print(f"Saved MAE table ({metric}): {csv_path}")
    
    # Create bar plot
    create_mae_bar_plot(mae_df, output_dir, title_suffix)
    
    return mae_df


def create_mae_bar_plot(mae_df: pd.DataFrame, output_dir: Path, title_suffix: str = ""):
    """Create bar plot comparing MAE across stress testing methods."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, metric in enumerate(['AUC', 'AP']):
        ax = axes[idx]
        metric_df = mae_df[mae_df['metric'] == metric]
        
        if metric_df.empty:
            ax.set_visible(False)
            continue
        
        x = np.arange(len(metric_df))
        bars = ax.bar(x, metric_df['mae'], yerr=metric_df['mae_std'], capsize=5,
                     color=['#2ca02c' if 'Counterfactual' in m else '#1f77b4' for m in metric_df['method']])
        
        ax.set_xlabel('Stress Testing Method')
        ax.set_ylabel(f'MAE (Δ{metric} prediction error)')
        ax.set_title(f'MAE for {metric} Prediction{title_suffix}')
        ax.set_xticks(x)
        ax.set_xticklabels(metric_df['method'], rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)
        
        # Add correlation values as text
        for i, (_, row) in enumerate(metric_df.iterrows()):
            if not np.isnan(row['pearson_r']):
                ax.annotate(f"r={row['pearson_r']:.2f}", 
                           (i, row['mae'] + row['mae_std'] + 0.005),
                           ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    suffix_clean = title_suffix.replace(" ", "_").replace("(", "").replace(")", "")
    filename = f'mae_comparison{suffix_clean}.png'
    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / filename}")
    
    # Also create AP-only plot
    create_mae_ap_only_plot(mae_df, output_dir, title_suffix)


def create_mae_ap_only_plot(mae_df: pd.DataFrame, output_dir: Path, title_suffix: str = ""):
    """Create bar plot for AP MAE only."""
    
    metric_df = mae_df[mae_df['metric'] == 'AP']
    if metric_df.empty:
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(metric_df))
    colors = ['#2ca02c' if 'Counterfactual' in m else '#1f77b4' for m in metric_df['method']]
    bars = ax.bar(x, metric_df['mae'], yerr=metric_df['mae_std'], capsize=5, color=colors)
    
    ax.set_xlabel('Stress Testing Method', fontsize=12)
    ax.set_ylabel('MAE (ΔAP prediction error)', fontsize=12)
    ax.set_title(f'MAE for AP Prediction{title_suffix}', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_df['method'], rotation=45, ha='right', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    # Add MAE values as text on bars
    for i, (_, row) in enumerate(metric_df.iterrows()):
        ax.annotate(f'{row["mae"]:.4f}', 
                   (i, row['mae'] + row['mae_std'] + 0.002),
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    suffix_clean = title_suffix.replace(" ", "_").replace("(", "").replace(")", "")
    filename = f'mae_ap_only{suffix_clean}.png'
    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / filename}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate dual shift predictions')
    parser.add_argument('--predictions_dir', type=str,
                        default=str(Path(PREDICTIONS_DIR) / "dual_shift"),
                        help='Directory containing dual shift predictions')
    parser.add_argument('--output_dir', type=str,
                        default=str(Path(RESULTS_DIR) / "dual_shift"),
                        help='Directory to save evaluation results')
    parser.add_argument('--trained_on', type=str, nargs='+', 
                        default=['M_Imaging', 'F_Imaging', 'M_Phillips', 'F_Phillips'],
                        help='Training domains to evaluate (default: all 4)')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Seeds to evaluate (default: all seeds found)')
    args = parser.parse_args()
    
    pred_dir = Path(args.predictions_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.seeds:
        print(f"Filtering to seeds: {args.seeds}")
    
    all_dfs = []
    
    # Process each training domain
    for train_domain in args.trained_on:
        print(f"\n{'='*60}")
        print(f"EVALUATING: {train_domain}")
        print(f"{'='*60}")
        
        print(f"Loading predictions from: {pred_dir / train_domain}")
        df = load_dual_shift_predictions(pred_dir, train_domain=train_domain, seeds=args.seeds)
        
        if df.empty:
            print(f"No predictions found for {train_domain}, skipping...")
            continue
        
        # Add train_domain column
        df['train_domain'] = train_domain
        all_dfs.append(df)
        
        print(f"Loaded {len(df)} model evaluations")
        
        # Save results CSV for this domain
        csv_path = output_dir / f'evaluation_results_{train_domain}.csv'
        df.to_csv(csv_path, index=False)
        print(f"Saved results to: {csv_path}")
        
        # Print summary
        print_summary(df)
        
        # Create plots for this domain
        title_suffix = f" (Trained on {train_domain})"
        
        # Delta bar plots for both AUC and AP
        for metric in ['auc', 'ap']:
            create_delta_bar_plot(df, metric, output_dir, title_suffix)
        
        # Correlation plots for both metrics
        for metric in ['auc', 'ap']:
            create_correlation_scatter(df, metric, output_dir, title_suffix)
            create_perturbation_correlation_plot(df, metric, output_dir, title_suffix)
        
        # Compute and save MAE table for this domain
        compute_mae_table(df, output_dir, title_suffix)
    
    # Combine all results and save
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_csv = output_dir / 'evaluation_results_all_domains.csv'
        combined_df.to_csv(combined_csv, index=False)
        print(f"\n{'='*60}")
        print(f"COMBINED RESULTS")
        print(f"{'='*60}")
        print(f"Total evaluations: {len(combined_df)}")
        print(f"Saved combined results to: {combined_csv}")
        
        # Create combined plots across all domains
        create_combined_domain_comparison(combined_df, output_dir)
        
        # Compute combined MAE table across all domains
        compute_mae_table(combined_df, output_dir, " (All Domains)")
    
    print(f"\nAll results saved to: {output_dir}")


def create_combined_domain_comparison(df: pd.DataFrame, output_dir: Path):
    """Create plots comparing performance across all training domains."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, metric in enumerate(['auc', 'ap']):
        ax = axes[idx]
        
        id_col = f'test_ID_{metric}'
        ood_col = f'test_OOD_{metric}'
        
        if id_col not in df.columns or ood_col not in df.columns:
            continue
        
        # Group by train_domain and model
        grouped = df.groupby(['train_domain', 'model']).agg({
            id_col: ['mean', 'std'],
            ood_col: ['mean', 'std']
        }).reset_index()
        
        grouped.columns = ['train_domain', 'model', 'id_mean', 'id_std', 'ood_mean', 'ood_std']
        
        domains = grouped['train_domain'].unique()
        models = ['resnet', 'densenet', 'vit']
        x = np.arange(len(domains))
        width = 0.25
        
        colors = {'resnet': '#1f77b4', 'densenet': '#ff7f0e', 'vit': '#2ca02c'}
        
        for i, model in enumerate(models):
            model_data = grouped[grouped['model'] == model]
            if len(model_data) == 0:
                continue
            
            # Match order of domains
            vals = []
            errs = []
            for domain in domains:
                row = model_data[model_data['train_domain'] == domain]
                if len(row) > 0:
                    vals.append(row['ood_mean'].values[0])
                    errs.append(row['ood_std'].values[0])
                else:
                    vals.append(0)
                    errs.append(0)
            
            ax.bar(x + i * width, vals, width, label=model.upper(), 
                   color=colors.get(model, f'C{i}'), yerr=errs, capsize=3)
        
        ax.set_xlabel('Training Domain')
        ax.set_ylabel(f'OOD {metric.upper()}')
        ax.set_title(f'OOD {metric.upper()} by Training Domain')
        ax.set_xticks(x + width)
        ax.set_xticklabels(domains, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_ood_by_domain.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'comparison_ood_by_domain.png'}")
    
    # Create delta comparison across domains
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, metric in enumerate(['auc', 'ap']):
        ax = axes[idx]
        
        delta_col = f'delta_real_{metric}'
        if delta_col not in df.columns:
            continue
        
        grouped = df.groupby(['train_domain', 'model']).agg({
            delta_col: ['mean', 'std']
        }).reset_index()
        grouped.columns = ['train_domain', 'model', 'delta_mean', 'delta_std']
        
        domains = grouped['train_domain'].unique()
        x = np.arange(len(domains))
        
        for i, model in enumerate(models):
            model_data = grouped[grouped['model'] == model]
            if len(model_data) == 0:
                continue
            
            vals = []
            errs = []
            for domain in domains:
                row = model_data[model_data['train_domain'] == domain]
                if len(row) > 0:
                    vals.append(row['delta_mean'].values[0])
                    errs.append(row['delta_std'].values[0])
                else:
                    vals.append(0)
                    errs.append(0)
            
            ax.bar(x + i * width, vals, width, label=model.upper(),
                   color=colors.get(model, f'C{i}'), yerr=errs, capsize=3)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_xlabel('Training Domain')
        ax.set_ylabel(f'Δ {metric.upper()} (ID → OOD)')
        ax.set_title(f'Performance Drop by Training Domain')
        ax.set_xticks(x + width)
        ax.set_xticklabels(domains, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_delta_by_domain.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'comparison_delta_by_domain.png'}")


if __name__ == '__main__':
    main()
