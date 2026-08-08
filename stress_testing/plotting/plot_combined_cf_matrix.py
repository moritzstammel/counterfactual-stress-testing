#!/usr/bin/env python3
"""
Create a combined plot showing PadChest (4x4) and EMBED (4x4) CF matrices side by side.

PadChest (left): 4x4 grid with row labels on left
EMBED (right): 4x4 grid - rows=observations, cols=scanners, labels on right
Gap between: 0.08 white space

Usage:
    python plot_combined_cf_matrix.py --output_dir plots
"""

import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
from PIL import Image
from skimage import io
import cv2
import sys

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from data_handling.data import prepare_padchest_csv
from config.paths import PADCHEST_CSV, PADCHEST_IMAGES, CF_IMAGES_DIR


# ============== PadChest Paths ==============
PADCHEST_IMAGE_DIR = Path(PADCHEST_IMAGES)
PADCHEST_CF_DIR = Path(CF_IMAGES_DIR)

# ============== EMBED Paths ==============
EMBED_CF_DIR = Path(CF_IMAGES_DIR) / "EMBED" / "scanner"

# Scanner mapping for EMBED
SCANNER_ID_MAP = {
    "Selenia Dimensions": 0,
    "Senographe Pristina": 1,
    "Senograph 2000D ADS_17.4.5": 2,
    "Senograph 2000D ADS_17.5": 2,
    "Lorad Selenia": 3,
    "Clearview CSm": 4,
}


# ============== PadChest Functions ==============
def load_padchest_image(image_path, target_size=224):
    """Load, normalize, and resize/crop a PadChest image to uniform size."""
    try:
        img_array = io.imread(image_path, as_gray=True)
    except Exception:
        from PIL import ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        pil_img = Image.open(image_path).convert('L')
        img_array = np.array(pil_img)
        ImageFile.LOAD_TRUNCATED_IMAGES = False
    
    # Normalize to [0, 1]
    max_val = img_array.max()
    if max_val > 0:
        img_array = img_array / max_val
    
    # Center crop to square (based on smaller dimension)
    h, w = img_array.shape
    min_dim = min(h, w)
    start_h = (h - min_dim) // 2
    start_w = (w - min_dim) // 2
    img_array = img_array[start_h:start_h + min_dim, start_w:start_w + min_dim]
    
    # Resize to target size
    if img_array.shape[0] != target_size:
        img_array = cv2.resize(img_array, (target_size, target_size), interpolation=cv2.INTER_AREA)
    
    return img_array


def get_padchest_image_paths(image_id, sex, scanner):
    """Get paths to PadChest original and CF images."""
    original_path = PADCHEST_IMAGE_DIR / image_id
    
    sex_folder = "male" if sex == "M" else "female"
    scanner_folder = "phillips" if scanner == "Phillips" else "imaging"
    dual_folder = f"{sex_folder}_{scanner_folder}"
    
    return {
        'original': original_path,
        'scanner_cf': PADCHEST_CF_DIR / "scanner" / scanner_folder / image_id,
        'sex_cf': PADCHEST_CF_DIR / "sex" / sex_folder / image_id,
        'dual_cf': PADCHEST_CF_DIR / "dual" / dual_folder / image_id,
    }


def find_padchest_sample(df, target_sex, target_scanner, seed=42):
    """Find a PadChest sample image with all CFs available (randomized by seed)."""
    subset = df[(df['Sex'] == target_sex) & (df['ScannerType'] == target_scanner)]
    
    # Collect all valid samples first
    valid_samples = []
    for _, row in subset.iterrows():
        image_id = row['ImageID']
        paths = get_padchest_image_paths(image_id, target_sex, target_scanner)
        
        if all(p.exists() for p in paths.values()):
            valid_samples.append(image_id)
        
        # Stop early once we have enough candidates
        if len(valid_samples) >= 100:
            break
    
    if not valid_samples:
        print(f"Warning: No complete sample found for {target_sex}/{target_scanner}")
        return None
    
    # Use seed to select a random sample
    rng = np.random.RandomState(seed)
    return rng.choice(valid_samples)


# ============== EMBED Functions ==============
def load_embed_image(image_path):
    """Load and process an EMBED mammogram image."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Isolate the largest connected component
    thresh = cv2.threshold(image, 5, 255, cv2.THRESH_BINARY)[1]
    nb_components, output, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=4)
    if nb_components > 1:
        max_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (output == max_label).astype(np.uint8)
        img_array = (image * mask)
    else:
        img_array = image
    
    max_val = img_array.max()
    if max_val > 0:
        img_array = img_array / max_val
    
    return img_array


def find_embed_samples(n_samples=2, seed=42):
    """Find EMBED sample images with CFs for all target scanners."""
    np.random.seed(seed)
    
    s0_patients = set(os.listdir(EMBED_CF_DIR / "0"))
    s2_patients = set(os.listdir(EMBED_CF_DIR / "2"))
    s3_patients = set(os.listdir(EMBED_CF_DIR / "3"))
    s4_patients = set(os.listdir(EMBED_CF_DIR / "4"))
    
    common_patients = sorted(s0_patients & s2_patients & s3_patients & s4_patients)
    print(f"Found {len(common_patients)} EMBED patients with CFs for all scanners")
    
    if len(common_patients) == 0:
        return []
    
    valid_samples = []
    
    for patient_id in common_patients:
        s0_files = set(os.listdir(EMBED_CF_DIR / "0" / patient_id))
        s2_files = set(os.listdir(EMBED_CF_DIR / "2" / patient_id))
        s3_files = set(os.listdir(EMBED_CF_DIR / "3" / patient_id))
        s4_files = set(os.listdir(EMBED_CF_DIR / "4" / patient_id))
        
        common_files = sorted(s0_files & s2_files & s3_files & s4_files)
        
        if common_files:
            filename = common_files[0]  # Pick first (sorted) common file
            valid_samples.append({
                'patient_id': patient_id,
                'filename': filename,
            })
        
        if len(valid_samples) >= n_samples * 10:
            break
    
    if len(valid_samples) < n_samples:
        return valid_samples[:n_samples] if valid_samples else []
    
    indices = np.random.choice(len(valid_samples), size=n_samples, replace=False)
    return [valid_samples[i] for i in indices]


# ============== Combined Plot ==============
def create_combined_cf_matrix_plot(padchest_df, output_path, seed=42):
    """Create combined PadChest (4x4) + EMBED (4x2) counterfactual matrix plot."""
    
    np.random.seed(seed)
    
    # ===== PadChest Setup =====
    padchest_domains = [
        ('M', 'Phillips', 'Male, Philips'),
        ('F', 'Phillips', 'Female, Philips'),
        ('M', 'Imaging', 'Male, IDC'),
        ('F', 'Imaging', 'Female, IDC'),
    ]
    padchest_col_labels = ['Original', 'Scanner Swap', 'Sex Swap', 'Composite Swap']
    
    # Find PadChest samples
    padchest_samples = {}
    for i, (sex, scanner, _) in enumerate(padchest_domains):
        image_id = find_padchest_sample(padchest_df, sex, scanner, seed=seed + i)
        if image_id:
            padchest_samples[(sex, scanner)] = image_id
            print(f"PadChest sample for {sex}/{scanner}: {image_id}")
    
    # ===== EMBED Setup =====
    # Rows = observations, Columns = scanners
    embed_col_labels = ['S. Dimensions', 'S. 2000D', 'Lorad S.', 'Clearview']
    embed_scanner_ids = [0, 2, 3, 4]
    embed_row_labels = ['Observation 1', 'Observation 2', 'Observation 3', 'Observation 4']
    
    embed_samples = find_embed_samples(n_samples=4, seed=seed)
    if len(embed_samples) < 4:
        print(f"ERROR: Not enough EMBED samples found. Found {len(embed_samples)}")
        return
    
    for i, s in enumerate(embed_samples):
        print(f"EMBED Sample {i+1}: patient={s['patient_id']}, file={s['filename']}")
    
    # ===== Figure Setup =====
    # PadChest: 4x4 grid of 224x224 images
    # EMBED: 4x2 grid of 192x256 images
    # We need to scale them to have matching row heights
    
    # PadChest image dims: 224x224 (square)
    # EMBED image dims: 192x256 (portrait, height > width)
    
    # For matched row heights, use EMBED height as reference
    # PadChest total width: 4 * 224 = 896
    # EMBED total width: 2 * 192 = 384
    # Total width ratio: 896:384 = 2.33:1
    
    # With 0.08 gap between, we need:
    # PadChest: width_ratio ~0.65
    # Gap: 0.08
    # EMBED: width_ratio ~0.27
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 11
    
    # Create figure with custom gridspec
    # Width ratios: PadChest (4 cols) : gap : EMBED (4 cols)
    # Height: 4 rows
    
    fig = plt.figure(figsize=(20, 10))
    
    # Create main gridspec with gap
    # Total 9 columns: 4 for PadChest, 1 for gap, 4 for EMBED
    gs = GridSpec(4, 9, figure=fig, 
                  width_ratios=[1, 1, 1, 1, 0.16, 0.75, 0.75, 0.75, 0.75],  # Gap is 0.16/4 = 0.04 of padchest width
                  wspace=0.01, hspace=0.01)
    
    # ===== Draw PadChest (columns 0-3) =====
    for row_idx, (sex, scanner, row_label) in enumerate(padchest_domains):
        key = (sex, scanner)
        if key not in padchest_samples:
            continue
        
        image_id = padchest_samples[key]
        paths = get_padchest_image_paths(image_id, sex, scanner)
        
        images = {
            'original': load_padchest_image(paths['original']),
            'scanner_cf': load_padchest_image(paths['scanner_cf']),
            'sex_cf': load_padchest_image(paths['sex_cf']),
            'dual_cf': load_padchest_image(paths['dual_cf']),
        }
        
        col_keys = ['original', 'scanner_cf', 'sex_cf', 'dual_cf']
        for col_idx, col_key in enumerate(col_keys):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            ax.imshow(images[col_key], cmap='gray', aspect='equal')
            ax.axis('off')
            
            # Column labels on top row
            if row_idx == 0:
                ax.set_title(padchest_col_labels[col_idx], fontsize=12, fontweight='bold', pad=10)
            
            # Row labels on left column
            if col_idx == 0:
                ax.text(-0.05, 0.5, row_label, transform=ax.transAxes,
                       fontsize=11, fontweight='bold', va='center', ha='right',
                       rotation=90)
    
    # ===== Draw EMBED (columns 5-8, column 4 is gap) =====
    # Rows = observations (samples), Columns = scanners
    for row_idx, sample in enumerate(embed_samples):
        patient_id = sample['patient_id']
        filename = sample['filename']
        
        for col_idx, scanner_id in enumerate(embed_scanner_ids):
            ax = fig.add_subplot(gs[row_idx, col_idx + 5])  # Columns 5-8
            
            image_path = EMBED_CF_DIR / str(scanner_id) / patient_id / filename
            
            try:
                img = load_embed_image(image_path)
                ax.imshow(img, cmap='gray', aspect='equal')
            except Exception as e:
                print(f"Error loading {image_path}: {e}")
                ax.text(0.5, 0.5, 'Image\nNot Found', transform=ax.transAxes,
                       ha='center', va='center', fontsize=10)
            
            ax.axis('off')
            
            # Column labels on top row
            if row_idx == 0:
                ax.set_title(embed_col_labels[col_idx], fontsize=12, fontweight='bold', pad=10)
            
            # Row labels on RIGHT column (col_idx == 3, last column)
            if col_idx == 3:
                ax.text(1.05, 0.5, embed_row_labels[row_idx], transform=ax.transAxes,
                       fontsize=11, fontweight='bold', va='center', ha='left',
                       rotation=270)
    
    # Save
    plt.subplots_adjust(left=0.08, right=0.95, top=0.95, bottom=0.02, wspace=0.01, hspace=0.01)
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.savefig(output_path.with_suffix('.png'), bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.with_suffix('.png')}")


def main():
    parser = argparse.ArgumentParser(description='Create combined PadChest + EMBED CF matrix plot')
    parser.add_argument('--padchest_csv', type=str,
                        default=str(PADCHEST_CSV),
                        help='Path to PadChest CSV file')
    parser.add_argument('--output_dir', type=str, default='outputs/results/figures',
                        help='Output directory for plots')
    parser.add_argument('--output_name', type=str, default='combined_cf_matrix.pdf',
                        help='Output filename')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for sample selection')
    args = parser.parse_args()
    
    # Load PadChest data
    print("Loading PadChest metadata...")
    padchest_df = prepare_padchest_csv(args.padchest_csv)
    print(f"PadChest total samples: {len(padchest_df)}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create combined plot
    output_path = output_dir / args.output_name
    create_combined_cf_matrix_plot(padchest_df, output_path, seed=args.seed)


if __name__ == '__main__':
    main()
