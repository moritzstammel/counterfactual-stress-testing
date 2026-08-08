#!/usr/bin/env python3
"""
Calculate correlations between stress testing methods and real OOD performance gap.

For each shift type (sex, scanner, dual shift), calculates:
- Pearson correlation coefficient
- Kendall rank correlation coefficient (tau)

Between each method's delta AP and the real OOD delta AP.

Usage:
    python calculate_correlations.py \
        --sex_csv outputs/results/sex/evaluation_results.csv \
        --scanner_csv outputs/results/scanner/evaluation_results.csv \
        --dual_csv outputs/results/dual_shift/evaluation_results_all_domains.csv \
        --output_csv outputs/results/correlations.csv
"""

import argparse
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path


def calculate_correlations(df: pd.DataFrame, shift_name: str) -> list:
    """Calculate Pearson and Kendall correlations for all methods."""
    
    # Methods to correlate with real OOD
    methods = [
        ('delta_cf_ap', 'CF'),
        ('delta_gamma_ap', 'GC'),
        ('delta_contrast_ap', 'CC'),
        ('delta_brightness_ap', 'BC'),
        ('delta_sharpness_ap', 'SC'),
        ('delta_blur_ap', 'GB'),
    ]
    
    results = []
    
    real_delta = df['delta_real_ap'].values
    
    for col, method_name in methods:
        method_delta = df[col].values
        
        # Pearson correlation
        pearson_r, pearson_p = stats.pearsonr(method_delta, real_delta)
        
        # Kendall rank correlation
        kendall_tau, kendall_p = stats.kendalltau(method_delta, real_delta)
        
        results.append({
            'shift': shift_name,
            'method': method_name,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'kendall_tau': kendall_tau,
            'kendall_p': kendall_p,
            'n_samples': len(real_delta)
        })
    
    return results


def print_results(results: list, title: str):
    """Print correlation results in a formatted table."""
    print(f"\n{'Method':<10} {'Pearson r':>12} {'Pearson p':>12} {'Kendall τ':>12} {'Kendall p':>12}")
    print("-" * 60)
    for r in results:
        print(f"{r['method']:<10} {r['pearson_r']:>12.4f} {r['pearson_p']:>12.4f} {r['kendall_tau']:>12.4f} {r['kendall_p']:>12.4f}")


def calculate_embed_correlations(df: pd.DataFrame, shift_name: str, scanner_id: str) -> list:
    """Calculate Pearson and Kendall correlations for embed data with scanner-specific CF/OOD."""
    
    # Methods to correlate with real OOD (perturbations are common, CF is scanner-specific)
    methods = [
        (f'delta_cf_{scanner_id}_ap', 'CF'),
        ('delta_gamma_ap', 'GC'),
        ('delta_contrast_ap', 'CC'),
        ('delta_brightness_ap', 'BC'),
        ('delta_sharpness_ap', 'SC'),
        ('delta_blur_ap', 'GB'),
    ]
    
    results = []
    
    real_delta = df[f'delta_real_{scanner_id}_ap'].values
    
    for col, method_name in methods:
        method_delta = df[col].values
        
        # Pearson correlation
        pearson_r, pearson_p = stats.pearsonr(method_delta, real_delta)
        
        # Kendall rank correlation
        kendall_tau, kendall_p = stats.kendalltau(method_delta, real_delta)
        
        results.append({
            'shift': shift_name,
            'method': method_name,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'kendall_tau': kendall_tau,
            'kendall_p': kendall_p,
            'n_samples': len(real_delta)
        })
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Calculate correlations for stress testing methods')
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
    parser.add_argument('--output_csv', type=str, default='outputs/results/correlations.csv',
                        help='Output CSV path')
    args = parser.parse_args()
    
    all_results = []
    
    # Sex shift correlations
    print("="*50)
    print("SEX SHIFT CORRELATIONS")
    print("="*50)
    df_sex = pd.read_csv(args.sex_csv)
    print(f"Loaded {len(df_sex)} rows from {args.sex_csv}")
    sex_results = calculate_correlations(df_sex, 'Sex')
    all_results.extend(sex_results)
    print_results(sex_results, "Sex")
    
    # Scanner shift correlations
    print("\n" + "="*50)
    print("SCANNER SHIFT CORRELATIONS")
    print("="*50)
    df_scanner = pd.read_csv(args.scanner_csv)
    print(f"Loaded {len(df_scanner)} rows from {args.scanner_csv}")
    scanner_results = calculate_correlations(df_scanner, 'Scanner')
    all_results.extend(scanner_results)
    print_results(scanner_results, "Scanner")
    
    # Dual shift correlations
    print("\n" + "="*50)
    print("DUAL SHIFT CORRELATIONS")
    print("="*50)
    df_dual = pd.read_csv(args.dual_csv)
    print(f"Loaded {len(df_dual)} rows from {args.dual_csv}")
    
    # Calculate correlations for each dual shift domain
    dual_shift_domains = [
        ('F_Imaging', 'Dual_F_Imaging'),
        ('F_Phillips', 'Dual_F_Phillips'),
        ('M_Imaging', 'Dual_M_Imaging'),
        ('M_Phillips', 'Dual_M_Phillips'),
    ]
    
    for domain, shift_name in dual_shift_domains:
        domain_df = df_dual[df_dual['train_domain'] == domain]
        if len(domain_df) > 0:
            print(f"\n--- {shift_name} (n={len(domain_df)}) ---")
            domain_results = calculate_correlations(domain_df, shift_name)
            all_results.extend(domain_results)
            print_results(domain_results, shift_name)
    
    # Also calculate combined dual shift correlations
    print(f"\n--- Dual_All (n={len(df_dual)}) ---")
    dual_all_results = calculate_correlations(df_dual, 'Dual_All')
    all_results.extend(dual_all_results)
    print_results(dual_all_results, "Dual_All")
    
    # Embed (mammography) scanner shift correlations
    print("\n" + "="*50)
    print("EMBED (MAMMOGRAPHY) SCANNER SHIFT CORRELATIONS")
    print("="*50)
    df_embed = pd.read_csv(args.embed_csv)
    print(f"Loaded {len(df_embed)} rows from {args.embed_csv}")
    
    # Scanner names for display
    embed_scanners = [
        ('s2', 'Embed_S2000D'),
        ('s3', 'Embed_LoradS'),
        ('s4', 'Embed_Clearview'),
    ]
    
    for scanner_id, shift_name in embed_scanners:
        print(f"\n--- {shift_name} (n={len(df_embed)}) ---")
        embed_results = calculate_embed_correlations(df_embed, shift_name, scanner_id)
        all_results.extend(embed_results)
        print_results(embed_results, shift_name)
    
    # Calculate combined embed correlations across all scanners
    print(f"\n--- Embed_All ---")
    # Stack CF and OOD values from all scanners
    cf_all = np.concatenate([df_embed[f'delta_cf_{s}_ap'].values for s in ['s2', 's3', 's4']])
    real_all = np.concatenate([df_embed[f'delta_real_{s}_ap'].values for s in ['s2', 's3', 's4']])
    # Perturbations are repeated 3 times (same for each scanner)
    gamma_all = np.tile(df_embed['delta_gamma_ap'].values, 3)
    contrast_all = np.tile(df_embed['delta_contrast_ap'].values, 3)
    brightness_all = np.tile(df_embed['delta_brightness_ap'].values, 3)
    sharpness_all = np.tile(df_embed['delta_sharpness_ap'].values, 3)
    blur_all = np.tile(df_embed['delta_blur_ap'].values, 3)
    
    embed_all_methods = [
        (cf_all, 'CF'),
        (gamma_all, 'GC'),
        (contrast_all, 'CC'),
        (brightness_all, 'BC'),
        (sharpness_all, 'SC'),
        (blur_all, 'GB'),
    ]
    
    embed_all_results = []
    for method_delta, method_name in embed_all_methods:
        pearson_r, pearson_p = stats.pearsonr(method_delta, real_all)
        kendall_tau, kendall_p = stats.kendalltau(method_delta, real_all)
        embed_all_results.append({
            'shift': 'Embed_All',
            'method': method_name,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'kendall_tau': kendall_tau,
            'kendall_p': kendall_p,
            'n_samples': len(real_all)
        })
    all_results.extend(embed_all_results)
    print_results(embed_all_results, "Embed_All")
    
    # Save to CSV
    output_df = pd.DataFrame(all_results)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"\nSaved correlations to: {output_path}")
    
    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(output_df.to_string(index=False))


if __name__ == '__main__':
    main()
