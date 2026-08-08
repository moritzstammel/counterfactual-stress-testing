#!/usr/bin/env python3
"""
Create polished delta AUC bar plots for embed (mammography) scanner shift experiments.

Generates a single PDF with all scanner shifts.

Trained on Selenia Dimensions (s0).

Usage:
    python plot_embed_delta_ap.py \
        --input_csv outputs/results/embed/evaluation_results.csv \
        --output_dir plots
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path


def create_embed_delta_ap_plot(df: pd.DataFrame, output_path: Path):
    """Create polished delta AUC bar plot for embed scanner shifts."""
    
    # Architecture mapping for display names
    arch_names = {
        'densenet': 'DenseNet-121',
        'resnet': 'ResNet-50',
        'vit': 'ViT-B/16'
    }
    
    # Scanner mapping for display names
    scanner_names = {
        's2': 'S. 2000D',
        's3': 'Lorad S.',
        's4': 'Clearview'
    }
    
    # Colors for architectures
    arch_colors = {
        'densenet': '#E69F00',  # Orange
        'resnet': '#56B4E9',    # Sky blue
        'vit': '#009E73',       # Teal/green
    }
    
    # Architecture order
    arch_order = ['densenet', 'resnet', 'vit']
    
    # Method columns and labels for x-axis
    # Format: (column_name, display_label)
    methods = [
        ('delta_gamma_auc', 'GC'),
        ('delta_contrast_auc', 'CC'),
        ('delta_brightness_auc', 'BC'),
        ('delta_sharpness_auc', 'SC'),
        ('delta_blur_auc', 'GB'),
        ('delta_cf_s2_auc', f'CF\n{scanner_names["s2"]}'),
        ('delta_real_s2_auc', f'OOD\n{scanner_names["s2"]}'),
        ('delta_cf_s3_auc', f'CF\n{scanner_names["s3"]}'),
        ('delta_real_s3_auc', f'OOD\n{scanner_names["s3"]}'),
        ('delta_cf_s4_auc', f'CF\n{scanner_names["s4"]}'),
        ('delta_real_s4_auc', f'OOD\n{scanner_names["s4"]}'),
    ]
    
    # Set up figure with single plot (wider)
    fig, ax = plt.subplots(1, 1, figsize=(12, 3))
    
    # Plot settings
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10
    
    bar_width = 0.25
    n_archs = len(arch_order)
    n_methods = len(methods)
    x_positions = np.arange(n_methods)
    
    for arch_idx, arch in enumerate(arch_order):
        arch_data = df[df['arch'] == arch]
        
        if arch_data.empty:
            continue
        
        # Calculate mean and std for each method
        means = []
        stds = []
        for col, _ in methods:
            values = arch_data[col].values
            means.append(np.mean(values))
            stds.append(np.std(values))
        
        # Bar positions (offset by architecture index)
        offset = (arch_idx - (n_archs - 1) / 2) * bar_width
        positions = x_positions + offset
        
        # Plot bars with error bars
        ax.bar(positions, means, bar_width, 
               label=arch_names[arch],
               color=arch_colors[arch],
               edgecolor='black',
               linewidth=0.5,
               yerr=stds,
               capsize=2,
               error_kw={'linewidth': 0.8, 'capthick': 0.8})
    
    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    # Grid
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax.set_xlim(-0.5, n_methods - 0.5)
    
    # Consistent y-axis tick formatting (2 decimal places)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    
    # Set x-tick labels
    ax.set_xticks(x_positions)
    ax.set_xticklabels([label for _, label in methods], fontsize=9)
    
    # Y-axis label
    ax.set_ylabel(r'$\Delta$ AUC vs IID', fontsize=12, fontweight='bold')
    
    # Create legend
    legend_handles = [
        mpatches.Patch(facecolor=arch_colors[arch], edgecolor='black', 
                       linewidth=0.5, label=arch_names[arch])
        for arch in arch_order
    ]
    
    ax.legend(handles=legend_handles, loc='lower left', 
              ncol=1, frameon=True, fontsize=10)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.savefig(output_path.with_suffix('.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description='Create polished delta AUC bar plots for embed scanner shift')
    parser.add_argument('--input_csv', type=str, 
                        default='outputs/results/embed/evaluation_results.csv',
                        help='Path to evaluation results CSV')
    parser.add_argument('--output_dir', type=str, default='outputs/results/figures',
                        help='Output directory for plots')
    parser.add_argument('--output_name', type=str, default='embed_delta_auc.pdf',
                        help='Output filename')
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.input_csv)
    print(f"Loaded {len(df)} rows from {args.input_csv}")
    print(f"Architectures: {df['arch'].unique()}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create plot
    output_path = output_dir / args.output_name
    create_embed_delta_ap_plot(df, output_path)


if __name__ == '__main__':
    main()
