#!/usr/bin/env python3
"""
Extract list of image IDs needed for dual shift evaluation.
Saves the IDs organized by original (sex, scanner) to generate only required CFs.
"""

import sys

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from data_handling.data import prepare_padchest_csv
from config.paths import PADCHEST_CSV, CF_IMAGES_DIR

def main():
    CSV_FILE = Path(PADCHEST_CSV)
    OUTPUT_DIR = Path(CF_IMAGES_DIR) / "dual"
    
    print("Loading and preparing PadChest CSV...")
    master_df = prepare_padchest_csv(CSV_FILE)
    
    # Patient-aware split (same as in PadChestDataModule)
    unique_patient_ids = master_df.PatientID.unique()
    train_val_ids, test_ids = train_test_split(unique_patient_ids, test_size=0.20, random_state=33)
    
    test_df = master_df[master_df.PatientID.isin(test_ids)]
    
    print(f"Total test images: {len(test_df)}")
    
    # Get all image IDs needed for each (sex, scanner) combination
    all_needed_ids = set()
    
    for sex in ['M', 'F']:
        for scanner in ['Imaging', 'Phillips']:
            subset = test_df[(test_df['Sex'] == sex) & (test_df['ScannerType'] == scanner)]
            ids = set(subset['ImageID'].values)
            all_needed_ids.update(ids)
            print(f"  {sex}_{scanner}: {len(ids)} images")
    
    print(f"\nTotal unique images needed: {len(all_needed_ids)}")
    
    # Save the list
    output_file = OUTPUT_DIR / "required_image_ids.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        for img_id in sorted(all_needed_ids):
            f.write(f"{img_id}\n")
    
    print(f"Saved image IDs to: {output_file}")
    
    # Also save per-domain lists
    for sex in ['M', 'F']:
        for scanner in ['Imaging', 'Phillips']:
            subset = test_df[(test_df['Sex'] == sex) & (test_df['ScannerType'] == scanner)]
            sex_str = "male" if sex == "M" else "female"
            scanner_str = scanner.lower()
            domain_file = OUTPUT_DIR / f"required_ids_{sex_str}_{scanner_str}.txt"
            
            with open(domain_file, 'w') as f:
                for img_id in sorted(subset['ImageID'].values):
                    f.write(f"{img_id}\n")
            print(f"Saved {sex_str}_{scanner_str}: {len(subset)} IDs to {domain_file}")


if __name__ == "__main__":
    main()
