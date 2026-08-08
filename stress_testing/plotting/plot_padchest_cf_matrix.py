#!/usr/bin/env python3
"""
Create a 4x4 matrix showing PadChest images with different counterfactual swaps.

Rows (original domain):
- Male, Philips
- Female, Philips
- Male, IDC
- Female, IDC

Columns (transformation type):
- Original
- Scanner swap
- Sex swap
- Composite swap

Usage:
    python plot_padchest_cf_matrix.py --output_dir plots
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from PIL import Image
from skimage import io
import os
import sys

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from data_handling.data import prepare_padchest_csv
from config.paths import PADCHEST_CSV, PADCHEST_IMAGES, CF_IMAGES_DIR


# Paths
IMAGE_DIR = Path(PADCHEST_IMAGES)
CF_DIR = Path(CF_IMAGES_DIR)


def load_image(image_path):
    """Load and normalize an image."""
    try:
        img_array = io.imread(image_path, as_gray=True)
    except Exception:
        from PIL import ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        pil_img = Image.open(image_path).convert('L')
        img_array = np.array(pil_img)
        ImageFile.LOAD_TRUNCATED_IMAGES = False
    
    max_val = img_array.max()
    if max_val > 0:
        img_array = img_array / max_val
    
    return img_array


def get_image_paths(image_id, sex, scanner):
    """
    Given an image_id, sex, and scanner, return paths to:
    - Original image
    - Scanner counterfactual
    - Sex counterfactual
    - Composite (dual) counterfactual
    
    sex: 'M' or 'F'
    scanner: 'Phillips' or 'Imaging'
    """
    original_path = IMAGE_DIR / image_id
    
    # Sex CF: folder named by original sex (male/female)
    sex_folder = "male" if sex == "M" else "female"
    sex_cf_path = CF_DIR / "sex" / sex_folder / image_id
    
    # Scanner CF: folder named by original scanner (phillips/imaging)
    scanner_folder = "phillips" if scanner == "Phillips" else "imaging"
    scanner_cf_path = CF_DIR / "scanner" / scanner_folder / image_id
    
    # Dual CF: folder named by original {sex}_{scanner}
    dual_folder = f"{sex_folder}_{scanner_folder}"
    dual_cf_path = CF_DIR / "dual" / dual_folder / image_id
    
    return {
        'original': original_path,
        'scanner_cf': scanner_cf_path,
        'sex_cf': sex_cf_path,
        'dual_cf': dual_cf_path
    }


def find_sample_image(df, target_sex, target_scanner, cf_dir):
    """
    Find a sample image ID that exists in all required counterfactual directories.
    """
    # Filter by sex and scanner
    subset = df[(df['Sex'] == target_sex) & (df['ScannerType'] == target_scanner)]
    
    sex_folder = "male" if target_sex == "M" else "female"
    scanner_folder = "phillips" if target_scanner == "Phillips" else "imaging"
    dual_folder = f"{sex_folder}_{scanner_folder}"
    
    # Check which images exist in all CF directories
    for _, row in subset.iterrows():
        image_id = row['ImageID']
        paths = get_image_paths(image_id, target_sex, target_scanner)
        
        # Check if all paths exist
        all_exist = all(p.exists() for p in paths.values())
        if all_exist:
            return image_id
    
    print(f"Warning: No complete sample found for {target_sex}/{target_scanner}")
    return None


def create_cf_matrix_plot(df, output_path, seed=42):
    """Create the 4x4 counterfactual matrix plot."""
    
    np.random.seed(seed)
    
    # Define the 4 domains (rows)
    domains = [
        ('M', 'Phillips', 'Male, Philips'),
        ('F', 'Phillips', 'Female, Philips'),
        ('M', 'Imaging', 'Male, IDC'),
        ('F', 'Imaging', 'Female, IDC'),
    ]
    
    # Column labels
    col_labels = ['Original', 'Scanner Swap', 'Sex Swap', 'Composite Swap']
    
    # Set up figure
    fig = plt.figure(figsize=(12, 12))
    gs = GridSpec(4, 4, figure=fig, wspace=0.02, hspace=0.02)
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 11
    
    # Find sample images for each domain
    sample_images = {}
    for sex, scanner, _ in domains:
        image_id = find_sample_image(df, sex, scanner, CF_DIR)
        if image_id:
            sample_images[(sex, scanner)] = image_id
            print(f"Found sample for {sex}/{scanner}: {image_id}")
        else:
            print(f"ERROR: No sample found for {sex}/{scanner}")
    
    # Create the grid
    for row_idx, (sex, scanner, row_label) in enumerate(domains):
        key = (sex, scanner)
        if key not in sample_images:
            continue
        
        image_id = sample_images[key]
        paths = get_image_paths(image_id, sex, scanner)
        
        # Load images for this row
        images = {
            'original': load_image(paths['original']),
            'scanner_cf': load_image(paths['scanner_cf']),
            'sex_cf': load_image(paths['sex_cf']),
            'dual_cf': load_image(paths['dual_cf']),
        }
        
        # Plot each column
        col_keys = ['original', 'scanner_cf', 'sex_cf', 'dual_cf']
        for col_idx, col_key in enumerate(col_keys):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(images[col_key], cmap='gray', aspect='auto')
            ax.axis('off')
            
            # Add column labels on top row
            if row_idx == 0:
                ax.set_title(col_labels[col_idx], fontsize=12, fontweight='bold', pad=10)
            
            # Add row labels on left column
            if col_idx == 0:
                ax.text(-0.05, 0.5, row_label, transform=ax.transAxes,
                       fontsize=11, fontweight='bold', va='center', ha='right',
                       rotation=90)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.savefig(output_path.with_suffix('.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description='Create 4x4 PadChest CF matrix plot')
    parser.add_argument('--csv_file', type=str,
                        default=str(PADCHEST_CSV),
                        help='Path to PadChest CSV file')
    parser.add_argument('--output_dir', type=str, default='outputs/results/figures',
                        help='Output directory for plots')
    parser.add_argument('--output_name', type=str, default='padchest_cf_matrix.pdf',
                        help='Output filename')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sample selection')
    args = parser.parse_args()
    
    # Load and prepare data
    print("Loading PadChest metadata...")
    df = prepare_padchest_csv(args.csv_file)
    print(f"Total samples: {len(df)}")
    
    # Print domain counts
    for sex in ['M', 'F']:
        for scanner in ['Phillips', 'Imaging']:
            count = len(df[(df['Sex'] == sex) & (df['ScannerType'] == scanner)])
            print(f"  {sex}/{scanner}: {count}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create plot
    output_path = output_dir / args.output_name
    create_cf_matrix_plot(df, output_path, seed=args.seed)


if __name__ == '__main__':
    main()
