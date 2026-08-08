#!/usr/bin/env python3
"""
Plot AP (Average Precision) from ablation results CSV.

Generates separate plots for AP vs perturbation intensity for all models.

Usage:
    python plot_ablation_ap.py \
        --input_csv ablation_results/Imaging/ablation_results_M_Imaging.csv \
        --output_dir ablation_results/Imaging \
        --train_domain M_Imaging
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def create_ap_plots(results_df: pd.DataFrame, output_dir: Path, train_domain: str):
    """Generate AP plots from ablation results."""
    
    print(f"\nGenerating AP plots for {train_domain}...")
    print(f"Data shape: {results_df.shape}")
    print(f"Models: {results_df['model'].unique()}")
    print(f"Perturbations: {results_df['perturbation'].unique()}")
    print(f"Seeds: {results_df['seed'].unique()}")
    
    plot_df = results_df.copy()
    
    if plot_df.empty:
        print("No data to plot")
        return
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 13
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['legend.fontsize'] = 11
    plt.rcParams['figure.facecolor'] = 'white'
    
    perturbations = sorted(plot_df['perturbation'].unique())
    n_perturbs = len(perturbations)
    
    # Color palette for models
    model_colors = {
        'resnet': '#1f77b4',
        'densenet': '#ff7f0e', 
        'vit': '#2ca02c'
    }
    
    # 1. Plot for each perturbation type (aggregated across seeds)
    n_cols = min(3, n_perturbs)
    n_rows = (n_perturbs + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_perturbs == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for idx, perturb in enumerate(perturbations):
        ax = axes[idx]
        perturb_data = plot_df[plot_df['perturbation'] == perturb]
        
        # Plot each model type
        for model_type in sorted(perturb_data['model'].unique()):
            model_data = perturb_data[perturb_data['model'] == model_type]
            
            # Aggregate over seeds
            agg_data = model_data.groupby('intensity').agg({
                'ap': ['mean', 'std']
            }).reset_index()
            agg_data.columns = ['intensity', 'ap_mean', 'ap_std']
            
            color = model_colors.get(model_type, 'gray')
            ax.plot(agg_data['intensity'], agg_data['ap_mean'], 
                   marker='o', label=model_type.upper(), linewidth=2.5, 
                   markersize=7, color=color)
            ax.fill_between(agg_data['intensity'], 
                           agg_data['ap_mean'] - agg_data['ap_std'],
                           agg_data['ap_mean'] + agg_data['ap_std'],
                           alpha=0.2, color=color)
        
        # Mark intensity=0 as baseline
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
        
        ax.set_xlabel('Perturbation Intensity')
        ax.set_ylabel('Average Precision (AP)')
        ax.set_title(f'{perturb.capitalize()}')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        # Set y-axis limits based on data
        ap_min = agg_data['ap_mean'].min() - 0.01
        ap_max = agg_data['ap_mean'].max() + 0.02
        ax.set_ylim([max(0, ap_min * 0.8), min(1, ap_max * 1.2)])
    
    # Hide unused subplots
    for idx in range(len(perturbations), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(f'AP vs Perturbation Intensity\n(Trained on {train_domain})', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / f"ablation_ap_all_perturbations_{train_domain}.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: ablation_ap_all_perturbations_{train_domain}.png")
    
    # 2. Combined plot (all perturbations on one figure per model)
    perturb_colors = plt.cm.Set2.colors
    
    for model_type in sorted(plot_df['model'].unique()):
        fig, ax = plt.subplots(figsize=(12, 7))
        model_data = plot_df[plot_df['model'] == model_type]
        
        for idx, perturb in enumerate(perturbations):
            perturb_data = model_data[model_data['perturbation'] == perturb]
            
            # Aggregate over seeds
            agg_data = perturb_data.groupby('intensity').agg({
                'ap': ['mean', 'std']
            }).reset_index()
            agg_data.columns = ['intensity', 'ap_mean', 'ap_std']
            
            color = perturb_colors[idx % len(perturb_colors)]
            ax.plot(agg_data['intensity'], agg_data['ap_mean'],
                   marker='o', label=perturb.capitalize(), color=color,
                   linewidth=2.5, markersize=7)
            ax.fill_between(agg_data['intensity'],
                           agg_data['ap_mean'] - agg_data['ap_std'],
                           agg_data['ap_mean'] + agg_data['ap_std'],
                           color=color, alpha=0.15)
        
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, linewidth=1.5, label='ID baseline')
        ax.set_xlabel('Perturbation Intensity (0 = ID, higher = stronger)', fontsize=13)
        ax.set_ylabel('Average Precision (AP)', fontsize=13)
        ax.set_title(f'{model_type.upper()} Model - AP vs Perturbation Intensity\n(Trained on {train_domain})', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / f"ablation_ap_{model_type}_{train_domain}.png", dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Saved: ablation_ap_{model_type}_{train_domain}.png")
    
    # 3. Create a combined comparison plot with all models and perturbations
    fig, axes = plt.subplots(1, len(plot_df['model'].unique()), figsize=(6 * len(plot_df['model'].unique()), 5))
    if len(plot_df['model'].unique()) == 1:
        axes = [axes]
    
    for ax_idx, model_type in enumerate(sorted(plot_df['model'].unique())):
        ax = axes[ax_idx]
        model_data = plot_df[plot_df['model'] == model_type]
        
        for idx, perturb in enumerate(perturbations):
            perturb_data = model_data[model_data['perturbation'] == perturb]
            
            agg_data = perturb_data.groupby('intensity').agg({
                'ap': ['mean', 'std']
            }).reset_index()
            agg_data.columns = ['intensity', 'ap_mean', 'ap_std']
            
            color = perturb_colors[idx % len(perturb_colors)]
            ax.plot(agg_data['intensity'], agg_data['ap_mean'],
                   marker='o', label=perturb.capitalize(), color=color,
                   linewidth=2, markersize=5)
        
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax.set_xlabel('Perturbation Intensity')
        ax.set_ylabel('AP')
        ax.set_title(f'{model_type.upper()}')
        ax.legend(loc='best', fontsize=9, framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'AP Comparison Across Models\n(Trained on {train_domain})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / f"ablation_ap_comparison_{train_domain}.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved: ablation_ap_comparison_{train_domain}.png")
    
    # 4. Summary statistics for AP
    print("\n" + "="*60)
    print("AP SUMMARY STATISTICS")
    print("="*60)
    
    for model in sorted(plot_df['model'].unique()):
        # Get baseline (intensity=0) performance
        baseline_data = plot_df[(plot_df['model'] == model) & (plot_df['intensity'] == 0)]
        if not baseline_data.empty:
            model_baseline = baseline_data['ap'].mean()
        else:
            model_baseline = np.nan
        
        print(f"\n{model.upper()} (baseline AP at intensity=0: {model_baseline:.6f}):")
        
        for perturb in perturbations:
            perturb_data = plot_df[(plot_df['model'] == model) & (plot_df['perturbation'] == perturb)]
            
            # Find worst case (max degradation, excluding baseline)
            non_baseline = perturb_data[perturb_data['intensity'] > 0]
            if not non_baseline.empty:
                # For AP, worst could be highest (overfitting?) or lowest depending on context
                worst_ap = non_baseline['ap'].max()  # Usually higher AP under perturbation is unusual
                worst_idx = non_baseline['ap'].idxmax()
                worst_intensity = non_baseline.loc[worst_idx, 'intensity']
                worst_param = non_baseline.loc[worst_idx, 'param_value']
                change = worst_ap - model_baseline if not np.isnan(model_baseline) else np.nan
                print(f"  {perturb}: max AP={worst_ap:.6f} at intensity={worst_intensity} (param={worst_param}, change: {change:+.6f})")


def main():
    parser = argparse.ArgumentParser(description='Plot AP from ablation results')
    
    parser.add_argument('--input_csv', type=str, required=True,
                        help='Path to ablation results CSV file')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save plots')
    parser.add_argument('--train_domain', type=str, required=True,
                        help='Training domain identifier (e.g., M_Imaging)')
    
    args = parser.parse_args()
    
    # Load data
    input_path = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from: {input_path}")
    df = pd.read_csv(input_path)
    
    # Generate plots
    create_ap_plots(df, output_dir, args.train_domain)
    
    print(f"\nAll plots saved to: {output_dir}")


if __name__ == '__main__':
    main()
