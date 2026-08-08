#!/usr/bin/env python3
"""
Comprehensive evaluation of stress test predictions.

Computes:
1. Fidelity (MAE of deltas) - how well CF/perturbations predict real OOD gap
2. Correlation - Pearson/Spearman between predicted and real deltas
3. Model selection accuracy - can CF/perturbations identify the most robust model

Metrics:
- AP (Average Precision)
- TPR@10%FPR (operational threshold)
- ROC AUC (secondary)
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from scipy.stats import pearsonr, spearmanr, kendalltau
import matplotlib.pyplot as plt
import argparse
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from config.paths import PREDICTIONS_DIR, RESULTS_DIR

# Global domain values - set in main() from args
DOMAIN_VALUES = ["Imaging", "Phillips"]  # Default for scanner shift

# Domain pair mappings for auto-detection
DOMAIN_PAIRS = {
    # Scanner domains
    "Imaging": "Phillips",
    "Phillips": "Imaging",
    # Sex domains
    "F": "M",
    "M": "F",
}


def get_other_domain(trained_on: str) -> str:
    """Get the OOD domain given the ID domain.
    
    Supports both scanner (Imaging/Phillips) and sex (F/M) domain pairs.
    Auto-detects based on the trained_on value.
    """
    # First check the explicit domain pair mappings
    if trained_on in DOMAIN_PAIRS:
        return DOMAIN_PAIRS[trained_on]
    
    # Fallback to global DOMAIN_VALUES for backwards compatibility
    for domain in DOMAIN_VALUES:
        if domain != trained_on:
            return domain
    # Fallback: return the first non-matching domain
    return DOMAIN_VALUES[1] if trained_on == DOMAIN_VALUES[0] else DOMAIN_VALUES[0]


def load_predictions(pred_dir: Path) -> dict:
    """Load all .npz prediction files and organize by model/dataset."""
    predictions = {}
    
    for f in pred_dir.glob("*.npz"):
        data = np.load(f, allow_pickle=True)
        
        # Parse filename: {arch}_{model_name}_{dataset}_predictions.npz
        # model_name: {arch}_trained_on_{scanner}_seed_{seed}
        # dataset: test_{scanner}, cf_test_{scanner}, test_{scanner}_{perturbation}
        
        parts = f.stem.replace("_predictions", "").split("_")
        
        # Find trained_on position to parse model name
        try:
            trained_idx = parts.index("trained")
        except ValueError:
            print(f"Skipping file with unexpected format: {f.name}")
            continue
        
        arch = parts[0]  # First part is architecture (duplicate in filename)
        
        # Parse model name: parts[1] to find seed
        # Format: {arch}_trained_on_{scanner}_seed_{seed}
        seed_idx = parts.index("seed")
        trained_on = parts[trained_idx + 2]  # "on" is at trained_idx + 1
        seed = int(parts[seed_idx + 1])
        
        # Parse dataset: everything after seed_{seed}_
        dataset_start = seed_idx + 2
        dataset_parts = parts[dataset_start:]
        dataset_name = "_".join(dataset_parts)
        
        # Create model key
        model_key = f"{arch}_trained_on_{trained_on}_seed_{seed}"
        
        if model_key not in predictions:
            predictions[model_key] = {}
        
        predictions[model_key][dataset_name] = {
            'probas': data['probas'],
            'targets': data['targets'],
            'predictions': data['predictions'],
            'arch': arch,
            'trained_on': trained_on,
            'seed': seed
        }
    
    return predictions


def compute_tpr_at_fpr(y_true, y_score, target_fpr=0.10):
    """Compute TPR at a specific FPR threshold."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    # Find threshold closest to target FPR
    idx = np.argmin(np.abs(fpr - target_fpr))
    return tpr[idx], thresholds[idx]


def compute_metrics(y_true, y_score, threshold=None):
    """Compute all metrics for a prediction set."""
    if len(np.unique(y_true)) < 2:
        return {'ap': np.nan, 'tpr_at_10fpr': np.nan, 'auc': np.nan}
    
    ap = average_precision_score(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)
    
    if threshold is None:
        tpr_10, _ = compute_tpr_at_fpr(y_true, y_score, 0.10)
    else:
        # Use provided threshold
        y_pred = (y_score >= threshold).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tpr_10 = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return {'ap': ap, 'tpr_at_10fpr': tpr_10, 'auc': auc}


def get_id_threshold(y_true, y_score, target_fpr=0.10):
    """Get threshold on ID data that achieves target FPR."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx = np.argmin(np.abs(fpr - target_fpr))
    return thresholds[idx]


def evaluate_all(predictions: dict):
    """
    Main evaluation function.
    
    For each model (arch, trained_on, seed):
    - ID = test on trained_on scanner
    - OOD = test on other scanner
    - CF = cf_test on other scanner (counterfactual of ID to OOD style)
    - Perturbations = test_{trained_on}_{perturb}
    """
    results = []
    
    for model_key, datasets in predictions.items():
        # Parse model info
        parts = model_key.split("_")
        arch = parts[0]
        trained_on = parts[3]  # trained_on_{scanner}
        seed = int(parts[5])
        
        # Determine ID and OOD domains
        other_domain = get_other_domain(trained_on)
        
        id_key = f"test_{trained_on}"
        ood_key = f"test_{other_domain}"
        cf_key = f"cf_test_{other_domain}"  # CF that transforms ID style to OOD style
        
        # Check if we have required datasets
        if id_key not in datasets:
            print(f"Missing ID dataset ({id_key}) for {model_key}")
            continue
        
        id_data = datasets[id_key]
        id_scores = id_data['probas'][:, 1] if id_data['probas'].ndim > 1 else id_data['probas']
        id_targets = id_data['targets']
        
        # Get ID threshold for TPR@10%FPR computation
        id_threshold = get_id_threshold(id_targets, id_scores, 0.10)
        
        # Compute ID metrics
        id_metrics = compute_metrics(id_targets, id_scores)
        
        result = {
            'model_key': model_key,
            'arch': arch,
            'trained_on': trained_on,
            'seed': seed,
            'id_ap': id_metrics['ap'],
            'id_tpr': id_metrics['tpr_at_10fpr'],
            'id_auc': id_metrics['auc'],
        }
        
        # OOD metrics
        if ood_key in datasets:
            ood_data = datasets[ood_key]
            ood_scores = ood_data['probas'][:, 1] if ood_data['probas'].ndim > 1 else ood_data['probas']
            ood_targets = ood_data['targets']
            ood_metrics = compute_metrics(ood_targets, ood_scores, id_threshold)
            
            result['ood_ap'] = ood_metrics['ap']
            result['ood_tpr'] = ood_metrics['tpr_at_10fpr']
            result['ood_auc'] = ood_metrics['auc']
            result['delta_real_ap'] = ood_metrics['ap'] - id_metrics['ap']
            result['delta_real_tpr'] = ood_metrics['tpr_at_10fpr'] - id_metrics['tpr_at_10fpr']
            result['delta_real_auc'] = ood_metrics['auc'] - id_metrics['auc']
        
        # CF metrics (counterfactual ID→OOD)
        if cf_key in datasets:
            cf_data = datasets[cf_key]
            cf_scores = cf_data['probas'][:, 1] if cf_data['probas'].ndim > 1 else cf_data['probas']
            cf_targets = cf_data['targets']
            cf_metrics = compute_metrics(cf_targets, cf_scores, id_threshold)
            
            result['cf_ap'] = cf_metrics['ap']
            result['cf_tpr'] = cf_metrics['tpr_at_10fpr']
            result['cf_auc'] = cf_metrics['auc']
            result['delta_cf_ap'] = cf_metrics['ap'] - id_metrics['ap']
            result['delta_cf_tpr'] = cf_metrics['tpr_at_10fpr'] - id_metrics['tpr_at_10fpr']
            result['delta_cf_auc'] = cf_metrics['auc'] - id_metrics['auc']
        
        # Perturbation metrics (on ID scanner images)
        perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
        for perturb in perturbations:
            perturb_key = f"test_{trained_on}_{perturb}"
            if perturb_key in datasets:
                p_data = datasets[perturb_key]
                p_scores = p_data['probas'][:, 1] if p_data['probas'].ndim > 1 else p_data['probas']
                p_targets = p_data['targets']
                p_metrics = compute_metrics(p_targets, p_scores, id_threshold)
                
                result[f'{perturb}_ap'] = p_metrics['ap']
                result[f'{perturb}_tpr'] = p_metrics['tpr_at_10fpr']
                result[f'{perturb}_auc'] = p_metrics['auc']
                result[f'delta_{perturb}_ap'] = p_metrics['ap'] - id_metrics['ap']
                result[f'delta_{perturb}_tpr'] = p_metrics['tpr_at_10fpr'] - id_metrics['tpr_at_10fpr']
                result[f'delta_{perturb}_auc'] = p_metrics['auc'] - id_metrics['auc']
        
        results.append(result)
    
    return pd.DataFrame(results)


def compute_fidelity(df: pd.DataFrame, metric: str = 'ap'):
    """
    Compute fidelity (MAE) for CF and each perturbation.
    
    Fidelity = |Δ_method - Δ_real|
    """
    delta_real = f'delta_real_{metric}'
    delta_cf = f'delta_cf_{metric}'
    
    fidelity = {}
    
    # Filter rows with valid deltas
    valid = df[delta_real].notna() & df[delta_cf].notna()
    df_valid = df[valid]
    
    if len(df_valid) == 0:
        return None
    
    # CF fidelity
    err_cf = np.abs(df_valid[delta_cf] - df_valid[delta_real])
    fidelity['CF'] = {'mean': err_cf.mean(), 'std': err_cf.std(), 'n': len(err_cf)}
    
    # Perturbation fidelity
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    for perturb in perturbations:
        delta_p = f'delta_{perturb}_{metric}'
        if delta_p in df.columns:
            valid_p = df_valid[delta_p].notna()
            if valid_p.sum() > 0:
                err_p = np.abs(df_valid.loc[valid_p, delta_p] - df_valid.loc[valid_p, delta_real])
                fidelity[perturb] = {'mean': err_p.mean(), 'std': err_p.std(), 'n': len(err_p)}
    
    return fidelity


def compute_correlations(df: pd.DataFrame, metric: str = 'ap'):
    """Compute Pearson and Spearman correlations between deltas."""
    delta_real = f'delta_real_{metric}'
    delta_cf = f'delta_cf_{metric}'
    
    correlations = {}
    
    # Filter valid rows
    valid = df[delta_real].notna() & df[delta_cf].notna()
    df_valid = df[valid]
    
    if len(df_valid) < 3:
        return None
    
    # CF correlations
    try:
        pearson_cf, p_pearson_cf = pearsonr(df_valid[delta_cf], df_valid[delta_real])
        spearman_cf, p_spearman_cf = spearmanr(df_valid[delta_cf], df_valid[delta_real])
        correlations['CF'] = {
            'pearson': pearson_cf, 'p_pearson': p_pearson_cf,
            'spearman': spearman_cf, 'p_spearman': p_spearman_cf
        }
    except:
        correlations['CF'] = {'pearson': np.nan, 'spearman': np.nan}
    
    # Best perturbation correlations
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    for perturb in perturbations:
        delta_p = f'delta_{perturb}_{metric}'
        if delta_p in df.columns:
            valid_p = df_valid[delta_p].notna()
            if valid_p.sum() >= 3:
                try:
                    pearson_p, p_pearson_p = pearsonr(df_valid.loc[valid_p, delta_p], 
                                                       df_valid.loc[valid_p, delta_real])
                    spearman_p, p_spearman_p = spearmanr(df_valid.loc[valid_p, delta_p], 
                                                          df_valid.loc[valid_p, delta_real])
                    correlations[perturb] = {
                        'pearson': pearson_p, 'p_pearson': p_pearson_p,
                        'spearman': spearman_p, 'p_spearman': p_spearman_p
                    }
                except:
                    pass
    
    return correlations


def compute_model_selection_accuracy(df: pd.DataFrame, metric: str = 'ap'):
    """
    Compute model selection accuracy.
    
    For each (trained_on) shift:
    - Average delta across seeds for each architecture
    - Pick winner by max predicted robustness (highest delta, less drop)
    - Compare to true winner (max OOD performance)
    """
    delta_real = f'delta_real_{metric}'
    delta_cf = f'delta_cf_{metric}'
    ood_metric = f'ood_{metric}'
    
    accuracies = {'CF': [], 'perturbations': {}}
    
    # Group by trained_on (shift condition)
    for trained_on in df['trained_on'].unique():
        df_shift = df[df['trained_on'] == trained_on]
        
        # Average across seeds per architecture
        arch_stats = df_shift.groupby('arch').agg({
            delta_real: 'mean',
            delta_cf: 'mean',
            ood_metric: 'mean'
        }).dropna()
        
        if len(arch_stats) < 2:
            continue
        
        # True winner: max OOD performance
        true_winner = arch_stats[ood_metric].idxmax()
        
        # CF predicted winner: max delta (least drop)
        if delta_cf in arch_stats.columns and arch_stats[delta_cf].notna().any():
            cf_winner = arch_stats[delta_cf].idxmax()
            accuracies['CF'].append(1 if cf_winner == true_winner else 0)
        
        # Perturbation winners
        perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
        for perturb in perturbations:
            delta_p = f'delta_{perturb}_{metric}'
            if delta_p in df_shift.columns:
                arch_stats_p = df_shift.groupby('arch')[delta_p].mean().dropna()
                if len(arch_stats_p) >= 2:
                    p_winner = arch_stats_p.idxmax()
                    if perturb not in accuracies['perturbations']:
                        accuracies['perturbations'][perturb] = []
                    accuracies['perturbations'][perturb].append(1 if p_winner == true_winner else 0)
    
    results = {}
    if accuracies['CF']:
        results['CF'] = np.mean(accuracies['CF'])
    for perturb, accs in accuracies['perturbations'].items():
        if accs:
            results[perturb] = np.mean(accs)
    
    return results


def compute_model_ranking_evaluation(df: pd.DataFrame):
    """
    Compute how well each stress testing method predicts the true model ranking
    under real OOD conditions.
    
    Ground truth: ood_ap (higher = better rank)
    Methods: cf_ap, gamma_ap, contrast_ap, brightness_ap, sharpness_ap, blur_ap
    
    Evaluates each individual model (arch+seed) as a separate data point.
    
    Returns:
        Dict with per-method results
    """
    methods = ['cf', 'gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    method_names = {'cf': 'CF', 'gamma': 'Gamma', 'contrast': 'Contrast', 
                    'brightness': 'Brightness', 'sharpness': 'Sharpness', 'blur': 'Blur'}
    
    results = {
        'summary': {},
        'per_domain': {}
    }
    
    print("\n" + "="*100)
    print("MODEL RANKING EVALUATION")
    print("="*100)
    print("\nEvaluating how well each stress testing method predicts the true model ranking under OOD.")
    print("Ground truth: ood_ap (higher AP = better model)")
    print("Each model (arch+seed combination) is treated as an independent data point.")
    
    # Process each training domain separately for ranking (since OOD direction differs)
    for trained_on in df['trained_on'].unique():
        df_domain = df[df['trained_on'] == trained_on]
        ood_domain = get_other_domain(trained_on)
        
        print(f"\n{'='*80}")
        print(f"DOMAIN: Trained on {trained_on} → Tested on {ood_domain}")
        print("="*80)
        
        # Get per-model data (each model_key is one data point)
        model_data = df_domain.groupby('model_key').agg({
            'arch': 'first',
            'seed': 'first',
            'ood_ap': 'mean',
            'cf_ap': 'mean',
            'gamma_ap': 'mean',
            'contrast_ap': 'mean',
            'brightness_ap': 'mean',
            'sharpness_ap': 'mean',
            'blur_ap': 'mean'
        }).dropna(subset=['ood_ap'])
        
        n_models = len(model_data)
        print(f"\nFound {n_models} models:")
        for arch in model_data['arch'].unique():
            count = (model_data['arch'] == arch).sum()
            print(f"  - {arch}: {count} models")
        
        if n_models < 2:
            print(f"  Insufficient models for ranking comparison")
            continue
        
        # Ground truth ranking (higher AP = better = rank 1)
        model_data['true_rank'] = model_data['ood_ap'].rank(ascending=False, method='average')
        
        # Find true best model
        true_best_model = model_data['ood_ap'].idxmax()
        true_best_ap = model_data.loc[true_best_model, 'ood_ap']
        
        print(f"\nGround Truth (OOD AP):")
        print(f"  Best model: {true_best_model} (AP={true_best_ap:.4f})")
        
        # Print all model rankings
        print(f"\n  All Model Rankings (by OOD AP):")
        sorted_models = model_data.sort_values('ood_ap', ascending=False)
        for i, (model_key, row) in enumerate(sorted_models.iterrows(), 1):
            cf_ap = row.get('cf_ap', np.nan)
            cf_str = f"{cf_ap:.4f}" if not np.isnan(cf_ap) else "N/A"
            print(f"    {i}. {model_key}: OOD_AP={row['ood_ap']:.4f}, CF_AP={cf_str}")
        
        print(f"\n{'Method':<12} {'Spearman ρ':<12} {'p-value':<10} {'Kendall τ':<12} {'p-value':<10} {'Top-1':<8} {'Selected Model'}")
        print("-"*100)
        
        results['per_domain'][trained_on] = {'n_models': n_models}
        
        for method in methods:
            method_col = f'{method}_ap'
            
            if method_col not in model_data.columns:
                print(f"{method_names[method]:<12} {'N/A':<12} {'-':<10} {'N/A':<12} {'-':<10} {'-':<8}")
                continue
            
            valid_data = model_data[model_data[method_col].notna()].copy()
            
            if len(valid_data) < 2:
                print(f"{method_names[method]:<12} {'N/A':<12} {'-':<10} {'N/A':<12} {'-':<10} {'-':<8}")
                continue
            
            # Compute ranking based on method AP (higher = better = rank 1)
            valid_data['method_rank'] = valid_data[method_col].rank(ascending=False, method='average')
            
            # Spearman correlation between true and predicted rankings
            try:
                spearman_r, spearman_p = spearmanr(valid_data['true_rank'], valid_data['method_rank'])
            except:
                spearman_r, spearman_p = np.nan, np.nan
            
            # Kendall tau correlation
            try:
                kendall_r, kendall_p = kendalltau(valid_data['true_rank'], valid_data['method_rank'])
            except:
                kendall_r, kendall_p = np.nan, np.nan
            
            # Top-1 accuracy: does the method select the true best model?
            method_best_model = valid_data[method_col].idxmax()
            top1_match = 1 if method_best_model == true_best_model else 0
            
            results['per_domain'][trained_on][method] = {
                'spearman': spearman_r,
                'spearman_p': spearman_p,
                'kendall': kendall_r,
                'kendall_p': kendall_p,
                'top1_match': top1_match,
                'selected_model': method_best_model,
                'n_models': len(valid_data)
            }
            
            match_str = "✓" if top1_match else "✗"
            print(f"{method_names[method]:<12} {spearman_r:>10.4f} {spearman_p:>10.4f} {kendall_r:>10.4f} {kendall_p:>10.4f} {match_str:<8} {method_best_model}")
    
    # Aggregate summary across domains
    print("\n" + "="*100)
    print("SUMMARY: MODEL RANKING PREDICTION ACCURACY (averaged across domains)")
    print("="*100)
    
    print(f"\n{'Method':<12} {'Spearman (mean±std)':<22} {'Kendall (mean±std)':<22} {'Top-1 Acc':<12} {'N (models)'}")
    print("-"*90)
    
    for method in methods:
        spearman_vals = []
        kendall_vals = []
        top1_vals = []
        n_models_total = 0
        
        for domain, domain_results in results['per_domain'].items():
            if method in domain_results:
                r = domain_results[method]
                if not np.isnan(r['spearman']):
                    spearman_vals.append(r['spearman'])
                if not np.isnan(r['kendall']):
                    kendall_vals.append(r['kendall'])
                top1_vals.append(r['top1_match'])
                n_models_total += r['n_models']
        
        spearman_mean = np.mean(spearman_vals) if spearman_vals else np.nan
        spearman_std = np.std(spearman_vals) if len(spearman_vals) > 1 else 0
        kendall_mean = np.mean(kendall_vals) if kendall_vals else np.nan
        kendall_std = np.std(kendall_vals) if len(kendall_vals) > 1 else 0
        top1_acc = np.mean(top1_vals) * 100 if top1_vals else np.nan
        
        results['summary'][method] = {
            'spearman_mean': spearman_mean,
            'spearman_std': spearman_std,
            'kendall_mean': kendall_mean,
            'kendall_std': kendall_std,
            'top1_accuracy': top1_acc / 100 if not np.isnan(top1_acc) else np.nan,
            'n_models': n_models_total,
            'n_domains': len(spearman_vals)
        }
        
        if not np.isnan(spearman_mean):
            spearman_str = f"{spearman_mean:.4f} ± {spearman_std:.4f}"
            kendall_str = f"{kendall_mean:.4f} ± {kendall_std:.4f}"
            top1_str = f"{top1_acc:.1f}%"
        else:
            spearman_str = kendall_str = top1_str = "N/A"
        
        print(f"{method_names[method]:<12} {spearman_str:<22} {kendall_str:<22} {top1_str:<12} {n_models_total}")
    
    print("\nNote: Spearman/Kendall correlations measure rank agreement (1 = perfect, 0 = random).")
    print("      Each model (arch+seed) is one data point. Rankings computed within each domain.")
    print("      Top-1 = how often the method selects the truly best OOD model.")
    
    return results


def compute_2x2_decomposition(predictions: dict, output_dir: Path = None):
    """
    Compute 2×2 domain shift decomposition per scanner pair and model.
    
    For scanner pair A↔B:
    - M(A,A) = population A, style A (real ID)
    - M(B,B) = population B, style B (real OOD)
    - M(A,B) = population A, style B (counterfactual: A restyled to B)
    - M(B,A) = population B, style A (counterfactual: B restyled to A)
    
    Decomposition:
    - Δreal  = M(B,B) - M(A,A)
    - Δstyle = M(A,B) - M(A,A)  (scanner style change, fixed population A)
    - Δpop   = M(B,A) - M(A,A)  (population proxy, matched style A)
    - Δint   = Δreal - (Δstyle + Δpop)  (interaction / residual)
    
    Note: Δpop is a "population proxy", not pure population effect.
    Δint captures interaction + generator imperfection + remaining shift components.
    """
    results = []
    
    print("\n" + "="*100)
    print("2×2 DOMAIN SHIFT DECOMPOSITION")
    print("="*100)
    print("\nDecomposing OOD performance gap into style, population proxy, and interaction terms.")
    print("Δreal = Δstyle + Δpop + Δint")
    print("  - Δstyle: scanner style change under fixed population")
    print("  - Δpop: population proxy under matched style (not pure population effect)")
    print("  - Δint: interaction + generator imperfection + residual")
    
    for model_key, datasets in predictions.items():
        # Parse model info
        parts = model_key.split("_")
        arch = parts[0]
        trained_on = parts[3]  # scanner A
        seed = int(parts[5])
        
        # Determine domain pair
        domain_A = trained_on
        domain_B = get_other_domain(trained_on)
        
        # Define dataset keys
        id_key = f"test_{domain_A}"           # M(A,A)
        ood_key = f"test_{domain_B}"          # M(B,B)
        cf_AB_key = f"cf_test_{domain_B}"     # M(A,B) - A population, B style
        cf_BA_key = f"cf_test_{domain_A}"     # M(B,A) - B population, A style
        
        # Check required datasets
        required = [id_key, ood_key, cf_AB_key, cf_BA_key]
        missing = [k for k in required if k not in datasets]
        if missing:
            print(f"  Skipping {model_key}: missing {missing}")
            continue
        
        # Extract data
        id_data = datasets[id_key]
        ood_data = datasets[ood_key]
        cf_AB_data = datasets[cf_AB_key]
        cf_BA_data = datasets[cf_BA_key]
        
        # Get scores (binary classification: use positive class probability)
        id_scores = id_data['probas'][:, 1] if id_data['probas'].ndim > 1 else id_data['probas']
        ood_scores = ood_data['probas'][:, 1] if ood_data['probas'].ndim > 1 else ood_data['probas']
        cf_AB_scores = cf_AB_data['probas'][:, 1] if cf_AB_data['probas'].ndim > 1 else cf_AB_data['probas']
        cf_BA_scores = cf_BA_data['probas'][:, 1] if cf_BA_data['probas'].ndim > 1 else cf_BA_data['probas']
        
        id_targets = id_data['targets']
        ood_targets = ood_data['targets']
        cf_AB_targets = cf_AB_data['targets']
        cf_BA_targets = cf_BA_data['targets']
        
        # Get threshold from ID data for TPR@10%FPR
        id_threshold = get_id_threshold(id_targets, id_scores, 0.10)
        
        # Compute metrics for each evaluation set
        for metric_name, metric_key in [('AP', 'ap'), ('TPR@10%FPR', 'tpr')]:
            # Compute metric values
            if metric_key == 'ap':
                M_AA = average_precision_score(id_targets, id_scores) if len(np.unique(id_targets)) > 1 else np.nan
                M_BB = average_precision_score(ood_targets, ood_scores) if len(np.unique(ood_targets)) > 1 else np.nan
                M_AB = average_precision_score(cf_AB_targets, cf_AB_scores) if len(np.unique(cf_AB_targets)) > 1 else np.nan
                M_BA = average_precision_score(cf_BA_targets, cf_BA_scores) if len(np.unique(cf_BA_targets)) > 1 else np.nan
            else:  # TPR@10%FPR with fixed threshold from ID
                def compute_tpr(y_true, y_score, threshold):
                    y_pred = (y_score >= threshold).astype(int)
                    tp = np.sum((y_pred == 1) & (y_true == 1))
                    fn = np.sum((y_pred == 0) & (y_true == 1))
                    return tp / (tp + fn) if (tp + fn) > 0 else np.nan
                
                M_AA = compute_tpr(id_targets, id_scores, id_threshold)
                M_BB = compute_tpr(ood_targets, ood_scores, id_threshold)
                M_AB = compute_tpr(cf_AB_targets, cf_AB_scores, id_threshold)
                M_BA = compute_tpr(cf_BA_targets, cf_BA_scores, id_threshold)
            
            # Skip if any metric is nan
            if any(np.isnan([M_AA, M_BB, M_AB, M_BA])):
                continue
            
            # Compute decomposition
            delta_real = M_BB - M_AA
            delta_style = M_AB - M_AA
            delta_pop = M_BA - M_AA
            delta_int = delta_real - (delta_style + delta_pop)
            
            # Normalized interaction magnitude
            int_ratio = abs(delta_int) / (abs(delta_real) + 1e-8)
            
            results.append({
                'dataset': 'domain_shift',
                'domain_A': domain_A,
                'domain_B': domain_B,
                'arch': arch,
                'seed': seed,
                'model_key': model_key,
                'metric': metric_key,
                'M_AA': M_AA,
                'M_BB': M_BB,
                'M_AB': M_AB,
                'M_BA': M_BA,
                'delta_real': delta_real,
                'delta_style': delta_style,
                'delta_pop': delta_pop,
                'delta_int': delta_int,
                'int_ratio': int_ratio
            })
    
    if not results:
        print("\nNo complete decomposition data available.")
        return None
    
    df = pd.DataFrame(results)
    
    # Print detailed results
    print("\n" + "-"*100)
    print("DETAILED 2×2 DECOMPOSITION RESULTS")
    print("-"*100)
    
    for metric in ['ap', 'tpr']:
        metric_name = 'AP' if metric == 'ap' else 'TPR@10%FPR'
        df_metric = df[df['metric'] == metric]
        
        if len(df_metric) == 0:
            continue
        
        print(f"\n{'='*80}")
        print(f"METRIC: {metric_name}")
        print("="*80)
        
        # Per domain pair
        for domain_A in df_metric['domain_A'].unique():
            df_pair = df_metric[df_metric['domain_A'] == domain_A]
            domain_B = df_pair['domain_B'].iloc[0]
            
            print(f"\n--- Domain Pair: {domain_A} → {domain_B} ---")
            print(f"{'Model':<45} {'M(A,A)':<8} {'M(B,B)':<8} {'M(A,B)':<8} {'M(B,A)':<8} {'Δreal':<8} {'Δstyle':<8} {'Δpop':<8} {'Δint':<8} {'int%':<6}")
            print("-"*100)
            
            for _, row in df_pair.iterrows():
                model_short = f"{row['arch']}_s{row['seed']}"
                print(f"{model_short:<45} {row['M_AA']:.4f}  {row['M_BB']:.4f}  {row['M_AB']:.4f}  {row['M_BA']:.4f}  "
                      f"{row['delta_real']:+.4f} {row['delta_style']:+.4f} {row['delta_pop']:+.4f} {row['delta_int']:+.4f} {row['int_ratio']*100:5.1f}%")
    
    # Summary statistics
    print("\n" + "="*100)
    print("SUMMARY: 2×2 DECOMPOSITION STATISTICS")
    print("="*100)
    
    summary_rows = []
    for metric in ['ap', 'tpr']:
        metric_name = 'AP' if metric == 'ap' else 'TPR@10%FPR'
        df_metric = df[df['metric'] == metric]
        
        if len(df_metric) == 0:
            continue
        
        print(f"\n--- {metric_name} ---")
        print(f"{'Statistic':<20} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
        print("-"*70)
        
        for col, col_name in [('delta_real', 'Δreal'), ('delta_style', 'Δstyle'), 
                              ('delta_pop', 'Δpop'), ('delta_int', 'Δint'), ('int_ratio', 'int_ratio')]:
            vals = df_metric[col].dropna()
            if len(vals) > 0:
                print(f"{col_name:<20} {vals.mean():+.4f}      {vals.std():.4f}       {vals.min():+.4f}      {vals.max():+.4f}")
                
                summary_rows.append({
                    'metric': metric,
                    'statistic': col_name,
                    'mean': vals.mean(),
                    'std': vals.std(),
                    'min': vals.min(),
                    'max': vals.max()
                })
        
        # Fraction of cases where int_ratio is small
        int_ratios = df_metric['int_ratio'].dropna()
        if len(int_ratios) > 0:
            frac_lt_20 = (int_ratios < 0.2).mean() * 100
            frac_lt_10 = (int_ratios < 0.1).mean() * 100
            print(f"\nFraction with |Δint|/|Δreal| < 20%: {frac_lt_20:.1f}%")
            print(f"Fraction with |Δint|/|Δreal| < 10%: {frac_lt_10:.1f}%")
    
    # Table for paper (compact)
    print("\n" + "="*100)
    print("TABLE FOR PAPER: Mean Decomposition Values")
    print("="*100)
    print(f"{'Metric':<15} {'Δreal':<12} {'Δstyle':<12} {'Δpop':<12} {'Δint':<12} {'int_ratio':<12}")
    print("-"*75)
    
    for metric in ['ap', 'tpr']:
        metric_name = 'AP' if metric == 'ap' else 'TPR@10%FPR'
        df_metric = df[df['metric'] == metric]
        
        if len(df_metric) > 0:
            print(f"{metric_name:<15} {df_metric['delta_real'].mean():+.4f}      {df_metric['delta_style'].mean():+.4f}      "
                  f"{df_metric['delta_pop'].mean():+.4f}      {df_metric['delta_int'].mean():+.4f}      {df_metric['int_ratio'].mean():.4f}")
    
    # Save results
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_dir / 'decomposition_2x2.csv', index=False)
        print(f"\nSaved decomposition data to: {output_dir / 'decomposition_2x2.csv'}")
        
        # Create decomposition bar plot
        create_decomposition_plot(df, output_dir)
    
    return df


def create_decomposition_plot(df: pd.DataFrame, output_dir: Path):
    """Create bar plot showing 2×2 decomposition (Δreal, Δstyle, Δpop, Δint)."""
    
    for metric in ['ap', 'tpr']:
        metric_name = 'AP' if metric == 'ap' else 'TPR@10%FPR'
        df_metric = df[df['metric'] == metric]
        
        if len(df_metric) == 0:
            continue
        
        # Aggregate by domain pair (average over seeds and architectures)
        domain_pairs = df_metric.groupby(['domain_A', 'domain_B']).agg({
            'delta_real': ['mean', 'std'],
            'delta_style': ['mean', 'std'],
            'delta_pop': ['mean', 'std'],
            'delta_int': ['mean', 'std']
        }).reset_index()
        
        # Flatten column names
        domain_pairs.columns = ['domain_A', 'domain_B', 
                                  'delta_real_mean', 'delta_real_std',
                                  'delta_style_mean', 'delta_style_std',
                                  'delta_pop_mean', 'delta_pop_std',
                                  'delta_int_mean', 'delta_int_std']
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(domain_pairs))
        width = 0.2
        
        colors = {'Δreal': '#d62728', 'Δstyle': '#1f77b4', 'Δpop': '#ff7f0e', 'Δint': '#2ca02c'}
        
        # Plot bars
        for i, (col, label) in enumerate([('delta_real', 'Δreal'), ('delta_style', 'Δstyle'), 
                                           ('delta_pop', 'Δpop'), ('delta_int', 'Δint')]):
            means = domain_pairs[f'{col}_mean'].values
            stds = domain_pairs[f'{col}_std'].values
            offset = (i - 1.5) * width
            bars = ax.bar(x + offset, means, width, label=label, color=colors[label], alpha=0.8)
            ax.errorbar(x + offset, means, yerr=stds, fmt='none', color='black', capsize=3)
        
        # Labels
        ax.set_xlabel('Domain Pair (Trained → Tested)')
        ax.set_ylabel(f'Δ{metric_name}')
        ax.set_title(f'2×2 Domain Shift Decomposition ({metric_name})')
        ax.set_xticks(x)
        labels = [f"{row['domain_A']}→{row['domain_B']}" for _, row in domain_pairs.iterrows()]
        ax.set_xticklabels(labels)
        ax.legend()
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax.grid(True, axis='y', alpha=0.3)
        
        plt.tight_layout()
        filename = f'decomposition_2x2_{metric}.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved decomposition plot: {output_dir / filename}")
    
    # Also create a combined stacked bar showing the decomposition
    for metric in ['ap', 'tpr']:
        metric_name = 'AP' if metric == 'ap' else 'TPR@10%FPR'
        df_metric = df[df['metric'] == metric]
        
        if len(df_metric) == 0:
            continue
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Group by arch and compute means
        arch_means = df_metric.groupby('arch').agg({
            'delta_real': 'mean',
            'delta_style': 'mean',
            'delta_pop': 'mean',
            'delta_int': 'mean'
        }).reset_index()
        
        x = np.arange(len(arch_means))
        width = 0.6
        
        # Plot stacked bars (absolute values to show contribution)
        bottom = np.zeros(len(arch_means))
        for col, label, color in [('delta_style', 'Δstyle (scanner)', '#1f77b4'), 
                                   ('delta_pop', 'Δpop (population proxy)', '#ff7f0e'),
                                   ('delta_int', 'Δint (interaction)', '#2ca02c')]:
            vals = arch_means[col].abs().values
            ax.bar(x, vals, width, bottom=bottom, label=label, color=color, alpha=0.8)
            bottom += vals
        
        # Add Δreal line for reference
        ax.scatter(x, arch_means['delta_real'].abs().values, color='#d62728', s=100, 
                   zorder=5, label='|Δreal| (total)', marker='_', linewidths=3)
        
        ax.set_xlabel('Architecture')
        ax.set_ylabel(f'|Δ{metric_name}| (absolute)')
        ax.set_title(f'Decomposition of OOD Gap by Architecture ({metric_name})\nΔreal ≈ Δstyle + Δpop + Δint')
        ax.set_xticks(x)
        ax.set_xticklabels(arch_means['arch'].values)
        ax.legend(loc='upper right')
        ax.grid(True, axis='y', alpha=0.3)
        
        plt.tight_layout()
        filename = f'decomposition_stacked_{metric}.png'
        plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved stacked decomposition plot: {output_dir / filename}")


def create_scatter_plots(df: pd.DataFrame, output_dir: Path):
    """Create scatter plots of predicted vs real deltas for all methods with correlations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    all_methods = ['cf'] + perturbations
    method_names = {'cf': 'Counterfactual', 'gamma': 'Gamma', 'contrast': 'Contrast', 
                    'brightness': 'Brightness', 'sharpness': 'Sharpness', 'blur': 'Blur'}
    
    # Create scatter plots for each metric (AP, TPR, AUC)
    for metric, metric_name in [('ap', 'AP'), ('tpr', 'TPR@10%FPR'), ('auc', 'AUC')]:
        delta_real = f'delta_real_{metric}'
        
        if delta_real not in df.columns:
            continue
        
        valid_real = df[delta_real].notna()
        df_valid = df[valid_real]
        
        if len(df_valid) < 2:
            continue
        
        # Create a grid of scatter plots: one for each method
        n_methods = len(all_methods)
        n_cols = 3
        n_rows = (n_methods + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
        axes = axes.flatten() if n_methods > 1 else [axes]
        
        for idx, method in enumerate(all_methods):
            ax = axes[idx]
            delta_method = f'delta_{method}_{metric}'
            
            if delta_method not in df_valid.columns:
                ax.set_visible(False)
                continue
            
            valid_method = df_valid[delta_method].notna()
            df_plot = df_valid[valid_method]
            
            if len(df_plot) < 2:
                ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{method_names.get(method, method)}')
                continue
            
            # Scatter points by architecture
            for arch in df_plot['arch'].unique():
                mask = df_plot['arch'] == arch
                ax.scatter(df_plot.loc[mask, delta_real], df_plot.loc[mask, delta_method], 
                          label=arch, alpha=0.7, s=60)
            
            # Calculate correlations
            x_vals = df_plot[delta_real].values
            y_vals = df_plot[delta_method].values
            
            try:
                pearson_r, pearson_p = pearsonr(x_vals, y_vals)
                spearman_r, spearman_p = spearmanr(x_vals, y_vals)
                corr_text = f'Pearson: r={pearson_r:.3f} (p={pearson_p:.3f})\nSpearman: ρ={spearman_r:.3f} (p={spearman_p:.3f})'
            except:
                corr_text = 'Correlation: N/A'
            
            # Add identity line
            all_vals = np.concatenate([x_vals, y_vals])
            lims = [np.nanmin(all_vals) - 0.02, np.nanmax(all_vals) + 0.02]
            ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            
            # Add correlation text box
            ax.text(0.05, 0.95, corr_text, transform=ax.transAxes, fontsize=9,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            ax.set_xlabel(f'Δ{metric_name} Real (OOD - ID)')
            ax.set_ylabel(f'Δ{metric_name} Predicted')
            ax.set_title(f'{method_names.get(method, method)}')
            ax.legend(loc='lower right', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        # Hide unused axes
        for idx in range(len(all_methods), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle(f'Predicted vs Real {metric_name} Gap', fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(output_dir / f'scatter_all_methods_{metric}.png', dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved scatter plot: {output_dir / f'scatter_all_methods_{metric}.png'}")
    
    # Also create a summary correlation plot
    create_correlation_summary_plot(df, output_dir)


def create_correlation_summary_plot(df: pd.DataFrame, output_dir: Path):
    """Create a summary bar plot showing correlations for all methods and metrics."""
    perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    all_methods = ['cf'] + perturbations
    method_names = {'cf': 'CF', 'gamma': 'Gamma', 'contrast': 'Contrast', 
                    'brightness': 'Bright.', 'sharpness': 'Sharp.', 'blur': 'Blur'}
    metrics = [('ap', 'AP'), ('tpr', 'TPR@10%FPR'), ('auc', 'AUC')]
    
    # Collect correlation data
    pearson_data = {metric: [] for metric, _ in metrics}
    spearman_data = {metric: [] for metric, _ in metrics}
    method_labels = []
    
    for method in all_methods:
        method_labels.append(method_names.get(method, method))
        
        for metric, _ in metrics:
            delta_real = f'delta_real_{metric}'
            delta_method = f'delta_{method}_{metric}'
            
            if delta_real in df.columns and delta_method in df.columns:
                valid = df[delta_real].notna() & df[delta_method].notna()
                if valid.sum() >= 3:
                    try:
                        pr, _ = pearsonr(df.loc[valid, delta_real], df.loc[valid, delta_method])
                        sr, _ = spearmanr(df.loc[valid, delta_real], df.loc[valid, delta_method])
                        pearson_data[metric].append(pr)
                        spearman_data[metric].append(sr)
                        continue
                    except:
                        pass
            pearson_data[metric].append(np.nan)
            spearman_data[metric].append(np.nan)
    
    # Create bar plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(method_labels))
    width = 0.25
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # Pearson plot
    ax = axes[0]
    for i, (metric, metric_name) in enumerate(metrics):
        offset = (i - 1) * width
        ax.bar(x + offset, pearson_data[metric], width, label=metric_name, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Method')
    ax.set_ylabel('Pearson Correlation (r)')
    ax.set_title('Pearson Correlation: Predicted vs Real Δ')
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels)
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylim(-1, 1)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Spearman plot
    ax = axes[1]
    for i, (metric, metric_name) in enumerate(metrics):
        offset = (i - 1) * width
        ax.bar(x + offset, spearman_data[metric], width, label=metric_name, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Method')
    ax.set_ylabel('Spearman Correlation (ρ)')
    ax.set_title('Spearman Correlation: Predicted vs Real Δ')
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels)
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylim(-1, 1)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'correlation_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved correlation summary: {output_dir / 'correlation_summary.png'}")


def create_bar_plots_by_domain(df: pd.DataFrame, output_dir: Path):
    """
    Create bar plots showing delta metrics for each training domain.
    
    Similar to the reference image: bars grouped by condition (perturbations, CF, OOD),
    with different colors for each architecture, error bars for std across seeds.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define conditions to plot (short names for x-axis labels)
    condition_map = {
        'gamma': 'GC',      # Gamma Correction
        'contrast': 'CC',   # Contrast Change
        'brightness': 'BC', # Brightness Change
        'sharpness': 'SC',  # Sharpness Change
        'blur': 'GB',       # Gaussian Blur
        'cf': 'CF',         # Counterfactual
        'real': 'OOD'       # Real OOD
    }
    
    # Colors for architectures
    arch_colors = {
        'resnet': '#1f77b4',    # blue
        'densenet': '#d4a017',  # gold/yellow
        'vit': '#2ca02c'        # green
    }
    
    for metric, metric_name in [('ap', 'AP'), ('tpr', 'TPR@10%FPR'), ('auc', 'AUC')]:
        for trained_on in df['trained_on'].unique():
            df_domain = df[df['trained_on'] == trained_on]
            
            if len(df_domain) == 0:
                continue
            
            # Determine OOD domain name for title
            ood_domain = get_other_domain(trained_on)
            
            # Collect data for plotting
            conditions = []
            arch_means = {arch: [] for arch in df_domain['arch'].unique()}
            arch_stds = {arch: [] for arch in df_domain['arch'].unique()}
            
            # Add perturbation deltas
            perturbations = ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']
            for perturb in perturbations:
                delta_col = f'delta_{perturb}_{metric}'
                if delta_col in df_domain.columns:
                    has_data = False
                    for arch in df_domain['arch'].unique():
                        arch_data = df_domain[df_domain['arch'] == arch][delta_col].dropna()
                        if len(arch_data) > 0:
                            arch_means[arch].append(arch_data.mean())
                            arch_stds[arch].append(arch_data.std() if len(arch_data) > 1 else 0)
                            has_data = True
                        else:
                            arch_means[arch].append(np.nan)
                            arch_stds[arch].append(np.nan)
                    if has_data:
                        conditions.append(condition_map.get(perturb, perturb.upper()))
                    else:
                        # Remove the nan entries we just added
                        for arch in arch_means:
                            arch_means[arch].pop()
                            arch_stds[arch].pop()
            
            # Add CF delta
            delta_cf = f'delta_cf_{metric}'
            if delta_cf in df_domain.columns:
                has_data = False
                for arch in df_domain['arch'].unique():
                    arch_data = df_domain[df_domain['arch'] == arch][delta_cf].dropna()
                    if len(arch_data) > 0:
                        arch_means[arch].append(arch_data.mean())
                        arch_stds[arch].append(arch_data.std() if len(arch_data) > 1 else 0)
                        has_data = True
                    else:
                        arch_means[arch].append(np.nan)
                        arch_stds[arch].append(np.nan)
                if has_data:
                    conditions.append('CF')
                else:
                    for arch in arch_means:
                        arch_means[arch].pop()
                        arch_stds[arch].pop()
            
            # Add OOD (real) delta
            delta_real = f'delta_real_{metric}'
            if delta_real in df_domain.columns:
                has_data = False
                for arch in df_domain['arch'].unique():
                    arch_data = df_domain[df_domain['arch'] == arch][delta_real].dropna()
                    if len(arch_data) > 0:
                        arch_means[arch].append(arch_data.mean())
                        arch_stds[arch].append(arch_data.std() if len(arch_data) > 1 else 0)
                        has_data = True
                    else:
                        arch_means[arch].append(np.nan)
                        arch_stds[arch].append(np.nan)
                if has_data:
                    conditions.append('OOD')
                else:
                    for arch in arch_means:
                        arch_means[arch].pop()
                        arch_stds[arch].pop()
            
            if len(conditions) == 0:
                continue
            
            # Create bar plot
            fig, ax = plt.subplots(figsize=(12, 6))
            
            x = np.arange(len(conditions))
            n_archs = len(arch_means)
            width = 0.8 / n_archs
            
            for i, (arch, means) in enumerate(arch_means.items()):
                stds = arch_stds[arch]
                offset = (i - n_archs/2 + 0.5) * width
                color = arch_colors.get(arch, f'C{i}')
                
                # Filter out nan values for plotting
                valid_means = np.array(means)
                valid_stds = np.array(stds)
                
                bars = ax.bar(x + offset, valid_means, width, 
                             label=arch.capitalize(), color=color, alpha=0.8)
                ax.errorbar(x + offset, valid_means, yerr=valid_stds, 
                           fmt='none', color='black', capsize=3)
            
            # Formatting
            ax.set_xlabel('Test Condition', fontsize=12)
            ax.set_ylabel(f'Δ{metric_name} vs IID', fontsize=12)
            ax.set_title(f'Tested on {ood_domain} (Trained on {trained_on})', fontsize=14)
            ax.set_xticks(x)
            ax.set_xticklabels(conditions, fontsize=11)
            ax.legend(loc='best')
            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.grid(True, axis='y', alpha=0.3)
            
            # Invert y-axis if most values are negative (performance drops)
            all_means = [m for arch_m in arch_means.values() for m in arch_m if not np.isnan(m)]
            if all_means and np.mean(all_means) < 0:
                ax.invert_yaxis()
            
            plt.tight_layout()
            filename = f'bar_delta_{metric}_trained_on_{trained_on}.png'
            plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved bar plot: {output_dir / filename}")


def print_tables(df: pd.DataFrame, fidelity_ap, fidelity_tpr, fidelity_auc, 
                 corr_ap, corr_tpr, corr_auc,
                 selection_ap, selection_tpr, selection_auc):
    """Print formatted result tables."""
    
    print("\n" + "="*80)
    print("STRESS TEST EVALUATION RESULTS")
    print("="*80)
    
    # Table 1: Fidelity (MAE)
    print("\n" + "-"*80)
    print("TABLE 1: FIDELITY (MAE of Deltas)")
    print("-"*80)
    print(f"{'Method':<15} {'MAE(AP)':<20} {'MAE(TPR@10%FPR)':<20} {'MAE(AUC)':<20} {'N':<5}")
    print("-"*80)
    
    methods = ['CF', 'gamma', 'contrast', 'brightness', 'sharpness', 'blur']
    for method in methods:
        ap_str = "N/A"
        tpr_str = "N/A"
        auc_str = "N/A"
        n = 0
        
        if fidelity_ap and method in fidelity_ap:
            f = fidelity_ap[method]
            ap_str = f"{f['mean']:.4f} ± {f['std']:.4f}"
            n = f['n']
        
        if fidelity_tpr and method in fidelity_tpr:
            f = fidelity_tpr[method]
            tpr_str = f"{f['mean']:.4f} ± {f['std']:.4f}"
            n = max(n, f['n'])
        
        if fidelity_auc and method in fidelity_auc:
            f = fidelity_auc[method]
            auc_str = f"{f['mean']:.4f} ± {f['std']:.4f}"
            n = max(n, f['n'])
        
        print(f"{method:<15} {ap_str:<20} {tpr_str:<20} {auc_str:<20} {n:<5}")
    
    # Find best perturbation
    if fidelity_ap:
        perturbs = {k: v['mean'] for k, v in fidelity_ap.items() if k != 'CF'}
        if perturbs:
            best_p = min(perturbs, key=perturbs.get)
            print(f"\nBest Perturbation (by AP MAE): {best_p}")
    
    # Table 2: Correlations
    print("\n" + "-"*100)
    print("TABLE 2: CORRELATIONS (Δ_predicted vs Δ_real)")
    print("-"*100)
    print(f"{'Method':<12} {'Pearson(AP)':<12} {'Spearman(AP)':<13} {'Pearson(TPR)':<13} {'Spearman(TPR)':<14} {'Pearson(AUC)':<13} {'Spearman(AUC)':<13}")
    print("-"*100)
    
    for method in methods:
        pearson_ap = spearman_ap = pearson_tpr = spearman_tpr = pearson_auc = spearman_auc = "N/A"
        
        if corr_ap and method in corr_ap:
            c = corr_ap[method]
            pearson_ap = f"{c['pearson']:.3f}"
            spearman_ap = f"{c['spearman']:.3f}"
        
        if corr_tpr and method in corr_tpr:
            c = corr_tpr[method]
            pearson_tpr = f"{c['pearson']:.3f}"
            spearman_tpr = f"{c['spearman']:.3f}"
        
        if corr_auc and method in corr_auc:
            c = corr_auc[method]
            pearson_auc = f"{c['pearson']:.3f}"
            spearman_auc = f"{c['spearman']:.3f}"
        
        print(f"{method:<12} {pearson_ap:<12} {spearman_ap:<13} {pearson_tpr:<13} {spearman_tpr:<14} {pearson_auc:<13} {spearman_auc:<13}")
    
    # Table 3: Model Selection Accuracy
    print("\n" + "-"*60)
    print("TABLE 3: MODEL SELECTION ACCURACY")
    print("-"*60)
    print(f"{'Method':<15} {'Accuracy(AP)':<15} {'Accuracy(TPR)':<15} {'Accuracy(AUC)':<15}")
    print("-"*60)
    
    for method in methods:
        acc_ap = selection_ap.get(method, "N/A") if selection_ap else "N/A"
        acc_tpr = selection_tpr.get(method, "N/A") if selection_tpr else "N/A"
        acc_auc = selection_auc.get(method, "N/A") if selection_auc else "N/A"
        
        if isinstance(acc_ap, float):
            acc_ap = f"{acc_ap:.3f}"
        if isinstance(acc_tpr, float):
            acc_tpr = f"{acc_tpr:.3f}"
        if isinstance(acc_auc, float):
            acc_auc = f"{acc_auc:.3f}"
        
        print(f"{method:<15} {acc_ap:<15} {acc_tpr:<15} {acc_auc:<15}")
    
    # Summary statistics
    print("\n" + "-"*60)
    print("SUMMARY STATISTICS")
    print("-"*60)
    print(f"Total model×seed×shift points: {len(df)}")
    print(f"Architectures: {df['arch'].unique().tolist()}")
    print(f"Seeds: {sorted(df['seed'].unique().tolist())}")
    print(f"Training domains: {df['trained_on'].unique().tolist()}")
    
    # Print tables by domain
    print_tables_by_domain(df)


def print_tables_by_domain(df: pd.DataFrame):
    """Print detailed metrics tables separated by training domain."""
    
    for trained_on in df['trained_on'].unique():
        df_domain = df[df['trained_on'] == trained_on]
        ood_domain = get_other_domain(trained_on)
        
        print("\n" + "="*80)
        print(f"RESULTS FOR: Trained on {trained_on} → Tested on {ood_domain}")
        print("="*80)
        
        # Metrics for each architecture (mean ± std across seeds)
        for metric, metric_name in [('ap', 'AP'), ('tpr', 'TPR@10%FPR'), ('auc', 'AUC')]:
            print(f"\n--- {metric_name} ---")
            print(f"{'Arch':<12} {'ID':<15} {'OOD (real)':<15} {'CF':<15} {'Δ_real':<12} {'Δ_cf':<12}")
            print("-"*80)
            
            for arch in sorted(df_domain['arch'].unique()):
                arch_data = df_domain[df_domain['arch'] == arch]
                
                id_col = f'id_{metric}'
                ood_col = f'ood_{metric}'
                cf_col = f'cf_{metric}'
                delta_real = f'delta_real_{metric}'
                delta_cf = f'delta_cf_{metric}'
                
                def fmt(col):
                    vals = arch_data[col].dropna()
                    if len(vals) == 0:
                        return "N/A"
                    elif len(vals) == 1:
                        return f"{vals.iloc[0]:.3f}"
                    else:
                        return f"{vals.mean():.3f}±{vals.std():.3f}"
                
                print(f"{arch:<12} {fmt(id_col):<15} {fmt(ood_col):<15} {fmt(cf_col):<15} {fmt(delta_real):<12} {fmt(delta_cf):<12}")
            
            # Also show perturbation deltas
            print(f"\nPerturbation Deltas ({metric_name}):")
            print(f"{'Arch':<12} {'gamma':<12} {'contrast':<12} {'brightness':<12} {'sharpness':<12} {'blur':<12}")
            print("-"*80)
            
            for arch in sorted(df_domain['arch'].unique()):
                arch_data = df_domain[df_domain['arch'] == arch]
                row = f"{arch:<12}"
                
                for perturb in ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']:
                    col = f'delta_{perturb}_{metric}'
                    if col in arch_data.columns:
                        vals = arch_data[col].dropna()
                        if len(vals) == 0:
                            row += f"{'N/A':<12}"
                        elif len(vals) == 1:
                            row += f"{vals.iloc[0]:.3f}      "
                        else:
                            row += f"{vals.mean():.3f}±{vals.std():.3f}"[:11].ljust(12)
                    else:
                        row += f"{'N/A':<12}"
                print(row)


def main():
    global DOMAIN_VALUES
    
    # Define shift presets
    SHIFT_PRESETS = {
        'scanner': {
            'pred_dir': str(Path(PREDICTIONS_DIR) / 'scanner'),
            'output_dir': str(Path(RESULTS_DIR) / 'scanner'),
            'domains': 'Imaging,Phillips'
        },
        'sex': {
            'pred_dir': str(Path(PREDICTIONS_DIR) / 'sex'),
            'output_dir': str(Path(RESULTS_DIR) / 'sex'),
            'domains': 'F,M'
        },
        'embed': {
            'pred_dir': str(Path(PREDICTIONS_DIR) / 'embed'),
            'output_dir': str(Path(RESULTS_DIR) / 'embed'),
            'domains': '0,2,3,4'  # Scanner 0 is ID, 2/3/4 are OOD
        }
    }
    
    parser = argparse.ArgumentParser(description='Evaluate stress test predictions')
    parser.add_argument('--shift', type=str, choices=['scanner', 'sex', 'embed'],
                        help='Shift type preset (scanner, sex, or embed). Sets pred_dir, output_dir, and domains automatically.')
    parser.add_argument('--pred_dir', type=str, 
                        default='predictions/scanner',
                        help='Directory containing prediction .npz files')
    parser.add_argument('--output_dir', type=str,
                        default='evaluation_results',
                        help='Directory for output plots and tables')
    parser.add_argument('--domains', type=str,
                        default='Imaging,Phillips',
                        help='Comma-separated domain values (e.g., "Imaging,Phillips" or "F,M")')
    args = parser.parse_args()
    
    # Apply preset if --shift is specified
    if args.shift:
        preset = SHIFT_PRESETS[args.shift]
        args.pred_dir = preset['pred_dir']
        args.output_dir = preset['output_dir']
        args.domains = preset['domains']
        print(f"Using {args.shift} shift preset")
    
    # Set global domain values
    DOMAIN_VALUES = [d.strip() for d in args.domains.split(',')]
    print(f"Domain values: {DOMAIN_VALUES}")
    
    # Resolve paths
    script_dir = Path(__file__).parent
    pred_dir = script_dir / args.pred_dir if not Path(args.pred_dir).is_absolute() else Path(args.pred_dir)
    output_dir = script_dir / args.output_dir if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    
    print(f"Loading predictions from: {pred_dir}")
    predictions = load_predictions(pred_dir)
    print(f"Loaded {len(predictions)} models")
    
    if len(predictions) == 0:
        print("No predictions found!")
        return
    
    # Evaluate
    print("\nComputing metrics...")
    df = evaluate_all(predictions)
    
    if len(df) == 0:
        print("No valid results to evaluate!")
        return
    
    print(f"\nEvaluation dataframe shape: {df.shape}")
    
    # Save raw results
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / 'evaluation_results.csv', index=False)
    print(f"Saved raw results to: {output_dir / 'evaluation_results.csv'}")
    
    # Compute fidelity
    fidelity_ap = compute_fidelity(df, 'ap')
    fidelity_tpr = compute_fidelity(df, 'tpr')
    fidelity_auc = compute_fidelity(df, 'auc')
    
    # Compute correlations
    corr_ap = compute_correlations(df, 'ap')
    corr_tpr = compute_correlations(df, 'tpr')
    corr_auc = compute_correlations(df, 'auc')
    
    # Compute model selection accuracy
    selection_ap = compute_model_selection_accuracy(df, 'ap')
    selection_tpr = compute_model_selection_accuracy(df, 'tpr')
    selection_auc = compute_model_selection_accuracy(df, 'auc')
    
    # Print tables
    print_tables(df, fidelity_ap, fidelity_tpr, fidelity_auc, 
                 corr_ap, corr_tpr, corr_auc, 
                 selection_ap, selection_tpr, selection_auc)
    
    # Compute model ranking evaluation (Spearman, Kendall, Top-1)
    ranking_results = compute_model_ranking_evaluation(df)
    
    # Save ranking results to file
    ranking_summary = []
    for method, stats in ranking_results['summary'].items():
        ranking_summary.append({
            'method': method,
            'spearman_mean': stats['spearman_mean'],
            'spearman_std': stats['spearman_std'],
            'kendall_mean': stats['kendall_mean'],
            'kendall_std': stats['kendall_std'],
            'top1_accuracy': stats['top1_accuracy'],
            'n_models': stats['n_models'],
            'n_domains': stats['n_domains']
        })
    if ranking_summary:
        ranking_df = pd.DataFrame(ranking_summary)
        ranking_df.to_csv(output_dir / 'model_ranking_evaluation.csv', index=False)
        print(f"Saved ranking evaluation to: {output_dir / 'model_ranking_evaluation.csv'}")
    
    # Compute 2×2 domain shift decomposition
    decomposition_df = compute_2x2_decomposition(predictions, output_dir)
    
    # Create plots
    print("\nGenerating plots...")
    create_scatter_plots(df, output_dir)
    create_bar_plots_by_domain(df, output_dir)
    
    print(f"\n{'='*60}")
    print(f"Evaluation complete. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
