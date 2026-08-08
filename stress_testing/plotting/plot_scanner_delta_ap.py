#!/usr/bin/env python3
"""
Create polished delta AP bar plots for scanner shift experiments.

Generates a single PDF with two subplots stacked vertically:
- Top: Tested on Phillips (models trained on Imaging)
- Bottom: Tested on Imaging (models trained on Phillips)

Usage:
    python plot_scanner_delta_ap.py \
        --input_csv outputs/results/scanner/evaluation_results.csv \
        --output_dir plots
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path


def create_scanner_delta_ap_plot(df: pd.DataFrame, output_path: Path):
    """Create polished delta AP bar plot for scanner shifts."""
    
    # Architecture mapping for display names
    arch_names = {
        'densenet': 'DenseNet-121',
        'resnet': 'ResNet-50',
        'vit': 'ViT-B/16'
    }
    
    # Method columns and display labels
    methods = [
        ('delta_gamma_ap', 'GC'),
        ('delta_contrast_ap', 'CC'),
        ('delta_brightness_ap', 'BC'),
        ('delta_sharpness_ap', 'SC'),
        ('delta_blur_ap', 'GB'),
        ('delta_cf_ap', 'CF'),
        ('delta_real_ap', 'OOD'),
    ]
    
    # Colors for architectures
    arch_colors = {
        'densenet': '#E69F00',  # Orange
        'resnet': '#56B4E9',    # Sky blue
        'vit': '#009E73',       # Teal/green
    }
    
    # Architecture order
    arch_order = ['densenet', 'resnet', 'vit']
    
    # Set up figure with two subplots
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    
    # Plot settings
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10
    
    bar_width = 0.25
    n_methods = len(methods)
    n_archs = len(arch_order)
    
    # Subplot configurations: (trained_on, title)
    subplot_configs = [
        ('Imaging', 'Tested on Philips'),   # Trained on Imaging, tested on Phillips
        ('Phillips', 'Tested on IDC'),   # Trained on Phillips, tested on Imaging
    ]
    
    for ax_idx, (trained_on, title) in enumerate(subplot_configs):
        ax = axes[ax_idx]
        
        # Filter data for this trained_on value
        subset = df[df['trained_on'] == trained_on]
        
        # X positions for groups
        x_positions = np.arange(n_methods)
        
        for arch_idx, arch in enumerate(arch_order):
            arch_data = subset[subset['arch'] == arch]
            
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
                   label=arch_names[arch] if ax_idx == 0 else '',
                   color=arch_colors[arch],
                   edgecolor='black',
                   linewidth=0.5,
                   yerr=stds,
                   capsize=2,
                   error_kw={'linewidth': 0.8, 'capthick': 0.8})
        
        # Add horizontal line at y=0
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
        # Set title on right side
        ax.text(1.02, 0.5, title, transform=ax.transAxes, 
                fontsize=11, fontweight='bold', va='center', rotation=-90)
        
        # Grid
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linestyle='--', alpha=0.3)
        ax.set_xlim(-0.5, n_methods - 0.5)
        
        # Consistent y-axis tick formatting (2 decimal places)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    
    # Set x-tick labels on bottom subplot only
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels([label for _, label in methods], fontsize=10)
    
    # Shared y-axis label
    fig.text(0.02, 0.5, r'$\Delta$ AP vs IID', va='center', rotation='vertical', 
             fontsize=12, fontweight='bold')
    
    # Create legend
    legend_handles = [
        mpatches.Patch(facecolor=arch_colors[arch], edgecolor='black', 
                       linewidth=0.5, label=arch_names[arch])
        for arch in arch_order
    ]
    
    fig.legend(handles=legend_handles, loc='upper center', 
               ncol=3, frameon=True, fontsize=10,
               bbox_to_anchor=(0.55, 0.98))
    
    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(left=0.12, top=0.90, hspace=0.08, right=0.92)
    
    # Save
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.savefig(output_path.with_suffix('.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description='Create polished delta AP bar plots for scanner shift')
    parser.add_argument('--input_csv', type=str, 
                        default='outputs/results/scanner/evaluation_results.csv',
                        help='Path to evaluation results CSV')
    parser.add_argument('--output_dir', type=str, default='outputs/results/figures',
                        help='Output directory for plots')
    parser.add_argument('--output_name', type=str, default='scanner_delta_ap.pdf',
                        help='Output filename')
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.input_csv)
    print(f"Loaded {len(df)} rows from {args.input_csv}")
    print(f"Architectures: {df['arch'].unique()}")
    print(f"Trained on: {df['trained_on'].unique()}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create plot
    output_path = output_dir / args.output_name
    create_scanner_delta_ap_plot(df, output_path)


if __name__ == '__main__':
    main()
