#!/usr/bin/env python3
"""
Calculate MAE (Mean Absolute Error) and std between stress testing method predictions 
and real OOD performance gap.

For each shift scenario:
- PadChest Single: Male, Female, Philips, IDC
- PadChest Dual: Male & Philips, Male & IDC, Female & Philips, Female & IDC
- EMBED: S2000D, Lorad S., Clearview

Methods: CF, GC, CC, BC, SC, GB

Usage:
    python calculate_mae.py \
        --sex_csv outputs/results/sex/evaluation_results.csv \
        --scanner_csv outputs/results/scanner/evaluation_results.csv \
        --dual_csv outputs/results/dual_shift/evaluation_results_all_domains.csv \
        --embed_csv outputs/results/embed/evaluation_results.csv \
        --output_csv outputs/results/mae_results.csv
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path


# All stress testing methods
METHODS = [
    ('delta_cf_ap', 'CF'),
    ('delta_gamma_ap', 'GC'),
    ('delta_contrast_ap', 'CC'),
    ('delta_brightness_ap', 'BC'),
    ('delta_sharpness_ap', 'SC'),
    ('delta_blur_ap', 'GB'),
]


def calculate_mae_stats(method_deltas: np.ndarray, real_deltas: np.ndarray):
    """Calculate MAE and std of absolute errors."""
    abs_errors = np.abs(method_deltas - real_deltas)
    mae = np.mean(abs_errors)
    std = np.std(abs_errors)
    return mae, std, len(abs_errors)


def calculate_all_methods_mae(df: pd.DataFrame, real_col: str, dataset: str, 
                               shift_type: str, shift: str, methods=None):
    """Calculate MAE for all methods against real OOD."""
    if methods is None:
        methods = METHODS
    
    results = []
    real_deltas = df[real_col].values
    
    for method_col, method_name in methods:
        method_deltas = df[method_col].values
        mae, std, n = calculate_mae_stats(method_deltas, real_deltas)
        results.append({
            'dataset': dataset,
            'shift_type': shift_type,
            'shift': shift,
            'method': method_name,
            'mae': mae,
            'std': std,
            'n': n
        })
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Calculate MAE between methods and real OOD performance gap')
    parser.add_argument('--sex_csv', type=str, 
                        default='outputs/results/sex/evaluation_results.csv',
                        help='Path to sex shift evaluation results CSV')
    parser.add_argument('--scanner_csv', type=str, 
                        default='outputs/results/scanner/evaluation_results.csv',
                        help='Path to scanner shift evaluation results CSV')
    parser.add_argument('--dual_csv', type=str, 
                        default='outputs/results/dual_shift/evaluation_results_all_domains.csv',
                        help='Path to dual shift evaluation results CSV')
    parser.add_argument('--embed_csv', type=str, 
                        default='outputs/results/embed/evaluation_results.csv',
                        help='Path to embed evaluation results CSV')
    parser.add_argument('--output_csv', type=str, default='outputs/results/mae_results.csv',
                        help='Output CSV path')
    args = parser.parse_args()
    
    all_results = []
    
    # ==========================================================================
    # PadChest Single Shifts - Sex
    # ==========================================================================
    print("="*60)
    print("PADCHEST SINGLE SHIFTS - SEX")
    print("="*60)
    
    df_sex = pd.read_csv(args.sex_csv)
    print(f"\nLoaded {len(df_sex)} rows from {args.sex_csv}")
    
    # Male: trained on F
    df_male = df_sex[df_sex['trained_on'] == 'F']
    if len(df_male) > 0:
        print(f"\nMale (trained on F, n={len(df_male)}):")
        results = calculate_all_methods_mae(df_male, 'delta_real_ap', 'PadChest', 'Single', 'Male')
        all_results.extend(results)
        for r in results:
            print(f"  {r['method']}: MAE={r['mae']:.4f} ± {r['std']:.4f}")
    
    # Female: trained on M
    df_female = df_sex[df_sex['trained_on'] == 'M']
    if len(df_female) > 0:
        print(f"\nFemale (trained on M, n={len(df_female)}):")
        results = calculate_all_methods_mae(df_female, 'delta_real_ap', 'PadChest', 'Single', 'Female')
        all_results.extend(results)
        for r in results:
            print(f"  {r['method']}: MAE={r['mae']:.4f} ± {r['std']:.4f}")
    
    # ==========================================================================
    # PadChest Single Shifts - Scanner
    # ==========================================================================
    print("\n" + "="*60)
    print("PADCHEST SINGLE SHIFTS - SCANNER")
    print("="*60)
    
    df_scanner = pd.read_csv(args.scanner_csv)
    print(f"\nLoaded {len(df_scanner)} rows from {args.scanner_csv}")
    
    # Philips: trained on Imaging
    df_philips = df_scanner[df_scanner['trained_on'] == 'Imaging']
    if len(df_philips) > 0:
        print(f"\nPhilips (trained on Imaging, n={len(df_philips)}):")
        results = calculate_all_methods_mae(df_philips, 'delta_real_ap', 'PadChest', 'Single', 'Philips')
        all_results.extend(results)
        for r in results:
            print(f"  {r['method']}: MAE={r['mae']:.4f} ± {r['std']:.4f}")
    
    # IDC: trained on Phillips
    df_idc = df_scanner[df_scanner['trained_on'] == 'Phillips']
    if len(df_idc) > 0:
        print(f"\nIDC (trained on Phillips, n={len(df_idc)}):")
        results = calculate_all_methods_mae(df_idc, 'delta_real_ap', 'PadChest', 'Single', 'IDC')
        all_results.extend(results)
        for r in results:
            print(f"  {r['method']}: MAE={r['mae']:.4f} ± {r['std']:.4f}")
    
    # ==========================================================================
    # PadChest Dual Shifts
    # ==========================================================================
    print("\n" + "="*60)
    print("PADCHEST DUAL SHIFTS")
    print("="*60)
    
    df_dual = pd.read_csv(args.dual_csv)
    print(f"\nLoaded {len(df_dual)} rows from {args.dual_csv}")
    
    dual_shifts = [
        ('F_Imaging', 'Male & Philips'),
        ('F_Phillips', 'Male & IDC'),
        ('M_Imaging', 'Female & Philips'),
        ('M_Phillips', 'Female & IDC'),
    ]
    
    for train_domain, shift_name in dual_shifts:
        df_domain = df_dual[df_dual['train_domain'] == train_domain]
        if len(df_domain) > 0:
            print(f"\n{shift_name} (trained on {train_domain}, n={len(df_domain)}):")
            results = calculate_all_methods_mae(df_domain, 'delta_real_ap', 'PadChest', 'Dual', shift_name)
            all_results.extend(results)
            for r in results:
                print(f"  {r['method']}: MAE={r['mae']:.4f} ± {r['std']:.4f}")
    
    # ==========================================================================
    # EMBED Scanner Shifts
    # ==========================================================================
    print("\n" + "="*60)
    print("EMBED SCANNER SHIFTS")
    print("="*60)
    
    df_embed = pd.read_csv(args.embed_csv)
    print(f"\nLoaded {len(df_embed)} rows from {args.embed_csv}")
    
    embed_scanners = [
        ('s2', 'S. 2000D'),
        ('s3', 'Lorad S.'),
        ('s4', 'Clearview'),
    ]
    
    for scanner_id, scanner_name in embed_scanners:
        print(f"\n{scanner_name} (n={len(df_embed)}):")
        
        # Build scanner-specific methods list (EMBED uses AUC)
        embed_methods = [
            (f'delta_cf_{scanner_id}_auc', 'CF'),
            ('delta_gamma_auc', 'GC'),
            ('delta_contrast_auc', 'CC'),
            ('delta_brightness_auc', 'BC'),
            ('delta_sharpness_auc', 'SC'),
            ('delta_blur_auc', 'GB'),
        ]
        
        results = calculate_all_methods_mae(
            df_embed, f'delta_real_{scanner_id}_auc', 
            'EMBED', 'Scanner', scanner_name, 
            methods=embed_methods
        )
        all_results.extend(results)
        for r in results:
            print(f"  {r['method']}: MAE={r['mae']:.4f} ± {r['std']:.4f}")
    
    # ==========================================================================
    # Save Results
    # ==========================================================================
    output_df = pd.DataFrame(all_results)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"\nSaved MAE results to: {output_path}")
    
    # Print summary table
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\n{'Dataset':<12} {'Type':<8} {'Shift':<18} {'Method':<8} {'MAE':<10} {'Std':<10} {'N':<6}")
    print("-" * 80)
    for r in all_results:
        print(f"{r['dataset']:<12} {r['shift_type']:<8} {r['shift']:<18} {r['method']:<8} {r['mae']:<10.4f} {r['std']:<10.4f} {r['n']:<6}")


if __name__ == '__main__':
    main()
