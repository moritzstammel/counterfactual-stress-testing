#!/usr/bin/env python3
"""
Create a 4x2 matrix showing EMBED mammography images with scanner counterfactuals.

Rows (scanner domain):
- S. Dimensions (original)
- S. 2000D
- Lorad S.
- Clearview

Columns:
- Observation 1
- Observation 2

Usage:
    python plot_embed_cf_matrix.py --output_dir plots
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from PIL import Image
import cv2
import sys

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.paths import EMBED_CSV, EMBED_IMAGES, CF_IMAGES_DIR


# Paths
IMAGE_DIR = Path(EMBED_IMAGES)
CF_DIR = Path(CF_IMAGES_DIR) / "EMBED" / "scanner"

# Scanner mapping
SCANNER_ID_MAP = {
    "Selenia Dimensions": 0,
    "Senographe Pristina": 1,
    "Senograph 2000D ADS_17.4.5": 2,
    "Senograph 2000D ADS_17.5": 2,
    "Lorad Selenia": 3,
    "Clearview CSm": 4,
}


def load_image(image_path):
    """Load and process a mammogram image."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Isolate the largest connected component (the breast tissue)
    thresh = cv2.threshold(image, 5, 255, cv2.THRESH_BINARY)[1]
    nb_components, output, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=4)
    if nb_components > 1:
        max_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (output == max_label).astype(np.uint8)
        img_array = (image * mask)
    else:
        img_array = image
    
    # Normalize
    max_val = img_array.max()
    if max_val > 0:
        img_array = img_array / max_val
    
    return img_array


def find_sample_images(df, n_samples=2, seed=42):
    """
    Find sample images from scanner 0 (Selenia Dimensions) that have CFs for all target scanners.
    """
    np.random.seed(seed)
    
    # Get patient IDs that exist in scanner 0 CF directory
    s0_patients = set(os.listdir(CF_DIR / "0"))
    s2_patients = set(os.listdir(CF_DIR / "2"))
    s3_patients = set(os.listdir(CF_DIR / "3"))
    s4_patients = set(os.listdir(CF_DIR / "4"))
    
    # Find patients that exist in all scanner directories
    common_patients = s0_patients & s2_patients & s3_patients & s4_patients
    print(f"Found {len(common_patients)} patients with CFs for all scanners")
    
    if len(common_patients) == 0:
        return []
    
    valid_samples = []
    
    for patient_id in common_patients:
        # Get filenames for this patient in scanner 0
        s0_files = set(os.listdir(CF_DIR / "0" / patient_id))
        s2_files = set(os.listdir(CF_DIR / "2" / patient_id))
        s3_files = set(os.listdir(CF_DIR / "3" / patient_id))
        s4_files = set(os.listdir(CF_DIR / "4" / patient_id))
        
        # Find common filenames across all scanners
        common_files = s0_files & s2_files & s3_files & s4_files
        
        if common_files:
            filename = list(common_files)[0]  # Pick first common file
            valid_samples.append({
                'patient_id': patient_id,
                'filename': filename,
            })
        
        if len(valid_samples) >= n_samples * 10:
            break
    
    if len(valid_samples) < n_samples:
        print(f"Warning: Only found {len(valid_samples)} valid samples")
        return valid_samples[:n_samples] if valid_samples else []
    
    # Randomly select n_samples
    indices = np.random.choice(len(valid_samples), size=n_samples, replace=False)
    return [valid_samples[i] for i in indices]


def create_embed_cf_matrix_plot(df, output_path, seed=42):
    """Create the 4x2 EMBED counterfactual matrix plot."""
    
    # Row labels (scanner names)
    row_labels = ['S. Dimensions', 'S. 2000D', 'Lorad S.', 'Clearview']
    scanner_ids = [0, 2, 3, 4]  # Corresponding scanner IDs
    
    # Column labels
    col_labels = ['Observation 1', 'Observation 2']
    
    # Find sample images
    samples = find_sample_images(df, n_samples=2, seed=seed)
    
    if len(samples) < 2:
        print(f"ERROR: Not enough valid samples found. Found {len(samples)}")
        return
    
    for i, s in enumerate(samples):
        print(f"Sample {i+1}: patient={s['patient_id']}, file={s['filename']}")
    
    # Set up figure using GridSpec like PadChest
    # Images are 192x256, grid is 4 rows x 2 cols
    # For proper aspect: width = 2 * 192 = 384, height = 4 * 256 = 1024
    # Ratio ~= 1:2.67, so fig size (8, 16) for wider display
    fig = plt.figure(figsize=(8, 16))
    gs = GridSpec(4, 2, figure=fig, wspace=0.02, hspace=0.02)
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 11
    
    # Create the grid
    for row_idx, (row_label, scanner_id) in enumerate(zip(row_labels, scanner_ids)):
        for col_idx, sample in enumerate(samples):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            
            patient_id = sample['patient_id']
            filename = sample['filename']
            
            # Get image path (all from CF directory, including scanner 0 reconstructions)
            image_path = CF_DIR / str(scanner_id) / patient_id / filename
            
            # Load and display image
            try:
                img = load_image(image_path)
                ax.imshow(img, cmap='gray', aspect='auto')
            except Exception as e:
                print(f"Error loading {image_path}: {e}")
                ax.text(0.5, 0.5, 'Image\nNot Found', transform=ax.transAxes,
                       ha='center', va='center', fontsize=10)
            
            ax.axis('off')
            
            # Add column labels on top row
            if row_idx == 0:
                ax.set_title(col_labels[col_idx], fontsize=12, fontweight='bold', pad=10)
            
            # Add row labels on left column
            if col_idx == 0:
                ax.text(-0.05, 0.5, row_label, transform=ax.transAxes,
                       fontsize=11, fontweight='bold', va='center', ha='right',
                       rotation=90)
    
    # Save without bbox_inches='tight' to preserve GridSpec spacing
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.with_suffix('.png'), dpi=300)
    plt.close()
    
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description='Create 4x2 EMBED CF matrix plot')
    parser.add_argument('--csv_file', type=str,
                        default=str(EMBED_CSV),
                        help='Path to EMBED CSV file')
    parser.add_argument('--output_dir', type=str, default='outputs/results/figures',
                        help='Output directory for plots')
    parser.add_argument('--output_name', type=str, default='embed_cf_matrix.pdf',
                        help='Output filename')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sample selection')
    args = parser.parse_args()
    
    # Load and prepare data
    print("Loading EMBED metadata...")
    df = pd.read_csv(args.csv_file)
    
    # Map scanner names to IDs
    df['scanner_model'] = df['ManufacturerModelName'].apply(lambda x: SCANNER_ID_MAP.get(x, -1))
    df = df[df['scanner_model'] >= 0].copy()
    df['PatientID'] = df['empi_anon_x']
    
    print(f"Total samples: {len(df)}")
    
    # Print scanner counts
    for name, sid in SCANNER_ID_MAP.items():
        count = len(df[df['scanner_model'] == sid])
        print(f"  Scanner {sid} ({name}): {count}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create plot
    output_path = output_dir / args.output_name
    create_embed_cf_matrix_plot(df, output_path, seed=args.seed)


if __name__ == '__main__':
    main()
