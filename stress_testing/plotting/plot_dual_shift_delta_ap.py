#!/usr/bin/env python3
"""
Create polished delta AP bar plots for dual shift experiments.

Generates two PDFs:
1. Female shifts: Tested on Phillips (top) + Tested on Imaging (bottom)
2. Male shifts: Tested on Phillips (top) + Tested on Imaging (bottom)

Usage:
    python plot_dual_shift_delta_ap.py \
        --input_csv outputs/results/dual_shift/evaluation_results_all_domains.csv \
        --output_dir plots
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FormatStrFormatter
from pathlib import Path


def create_dual_shift_delta_ap_plot(df: pd.DataFrame, output_path: Path, 
                                     sex: str, train_domain_top: str, 
                                     train_domain_bottom: str,
                                     title_top: str, title_bottom: str,
                                     y_axis_label: str, supertitle: str = None):
    """Create polished delta AP bar plot for dual shifts."""
    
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
    
    # Subplot configurations: (train_domain, title)
    subplot_configs = [
        (train_domain_top, title_top),
        (train_domain_bottom, title_bottom),
    ]
    
    for ax_idx, (train_domain, title) in enumerate(subplot_configs):
        ax = axes[ax_idx]
        
        # Filter data for this train_domain
        subset = df[df['train_domain'] == train_domain]
        
        # X positions for groups
        x_positions = np.arange(n_methods)
        
        for arch_idx, arch in enumerate(arch_order):
            arch_data = subset[subset['model'] == arch]
            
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
    fig.text(0.02, 0.5, y_axis_label, va='center', rotation='vertical', 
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
    
    # Add supertitle if provided
    if supertitle:
        fig.suptitle(supertitle, fontsize=14, fontweight='bold', y=1.02)
    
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
    parser = argparse.ArgumentParser(description='Create polished delta AP bar plots for dual shift')
    parser.add_argument('--input_csv', type=str, 
                        default='outputs/results/dual_shift/evaluation_results_all_domains.csv',
                        help='Path to evaluation results CSV')
    parser.add_argument('--output_dir', type=str, default='outputs/results/figures',
                        help='Output directory for plots')
    args = parser.parse_args()
    
    # Load data
    df = pd.read_csv(args.input_csv)
    print(f"Loaded {len(df)} rows from {args.input_csv}")
    print(f"Models: {df['model'].unique()}")
    print(f"Train domains: {df['train_domain'].unique()}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create Female plot
    # Top: models trained on F_Imaging -> tested on F_Phillips
    # Bottom: models trained on F_Phillips -> tested on F_Imaging
    print("\n" + "="*50)
    print("Creating Female Dual Shift Plot")
    print("="*50)
    create_dual_shift_delta_ap_plot(
        df, 
        output_dir / 'dual_shift_delta_ap_female.pdf',
        sex='F',
        train_domain_top='F_Imaging',
        train_domain_bottom='F_Phillips',
        title_top='Tested on Philips',
        title_bottom='Tested on IDC',
        y_axis_label=r'$\Delta$ AP vs IID',
        supertitle='Tested on Female'
    )
    
    # Create Male plot
    # Top: models trained on M_Imaging -> tested on M_Phillips
    # Bottom: models trained on M_Phillips -> tested on M_Imaging
    print("\n" + "="*50)
    print("Creating Male Dual Shift Plot")
    print("="*50)
    create_dual_shift_delta_ap_plot(
        df,
        output_dir / 'dual_shift_delta_ap_male.pdf',
        sex='M',
        train_domain_top='M_Imaging',
        train_domain_bottom='M_Phillips',
        title_top='Tested on Philips',
        title_bottom='Tested on IDC',
        y_axis_label=r'$\Delta$ AP vs IID',
        supertitle='Tested on Male'
    )


if __name__ == '__main__':
    main()
