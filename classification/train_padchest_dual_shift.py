#!/usr/bin/env python3
"""
Train classifier on dual shift scenario: intersection of Sex AND Scanner.

Example: Train on (Male, Imaging), OOD is (Female, Phillips)

Usage:
    python train_on_padchest_dual_shift.py --train_sex M --train_scanner Imaging --model resnet --seed 33
"""

import sys

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score
import numpy as np
from pathlib import Path

from helpers.helpers import set_seed
from data_handling.data import PadChestDataModule
from config.paths import PADCHEST_CSV, PADCHEST_IMAGES


def evaluate_model(model, dataloader, criterion, device):
    """Evaluate model on a dataloader."""
    if dataloader is None:
        return {'loss': 0, 'accuracy': 0, 'auc': 0, 'ap': 0, 'labels': [], 'probs': []}
    
    model.eval()
    running_loss, all_labels, all_probs = 0.0, [], []
    
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            
            inputs = batch['x'].to(device, non_blocking=True)
            labels = batch['y'].to(device, non_blocking=True)
            
            with autocast('cuda'):
                outputs = model(inputs)
                probs = torch.nn.functional.softmax(outputs, dim=1)[:, 1]
                loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().detach().numpy())

    if not all_labels:
        return {'loss': 0, 'accuracy': 0, 'auc': 0, 'ap': 0, 'labels': [], 'probs': []}

    all_preds = (np.array(all_probs) > 0.5).astype(int)
    epoch_loss = running_loss / len(all_labels)
    epoch_acc = accuracy_score(all_labels, all_preds)
    
    try:
        epoch_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
        epoch_ap = average_precision_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    except:
        epoch_auc, epoch_ap = 0.0, 0.0
    
    return {
        'loss': epoch_loss, 
        'accuracy': epoch_acc, 
        'auc': epoch_auc, 
        'ap': epoch_ap,
        'labels': np.array(all_labels),
        'probs': np.array(all_probs)
    }


def main():
    parser = argparse.ArgumentParser(description='Train on dual shift scenario')
    parser.add_argument('--train_sex', type=str, required=True, choices=['M', 'F'],
                        help='Sex to train on (M or F)')
    parser.add_argument('--train_scanner', type=str, required=True, choices=['Imaging', 'Phillips'],
                        help='Scanner to train on (Imaging or Phillips)')
    parser.add_argument('--model', type=str, default='resnet', choices=['resnet', 'densenet', 'vit'],
                        help='Model architecture')
    parser.add_argument('--seed', type=int, default=33, help='Random seed')
    parser.add_argument('--epochs', type=int, default=15, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=96, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=10, help='Number of data loading workers')
    parser.add_argument('--train_samples', type=int, default=None, help='Max training samples (None=use all)')
    parser.add_argument('--val_samples_id', type=int, default=None, help='Max ID validation samples (None=use all)')
    parser.add_argument('--val_samples_ood', type=int, default=None, help='Max OOD validation samples (None=use all)')
    parser.add_argument('--checkpoint_dir', type=str, default='model_checkpoints_dual_shift',
                        help='Directory to save checkpoints')
    parser.add_argument('--predictions_dir', type=str, default='predictions/dual_shift',
                        help='Directory to save predictions')
    args = parser.parse_args()
    
    # Configuration
    SEED = args.seed
    MODEL_TYPE = args.model
    TRAIN_SEX = args.train_sex
    TRAIN_SCANNER = args.train_scanner
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.epochs
    CHECKPOINT_DIR = args.checkpoint_dir
    PREDICTIONS_DIR = args.predictions_dir
    
    # OOD domain
    OTHER_SEX = "F" if TRAIN_SEX == "M" else "M"
    OTHER_SCANNER = "Phillips" if TRAIN_SCANNER == "Imaging" else "Imaging"
    
    CSV_FILE = Path(PADCHEST_CSV)
    IMAGE_DIR = Path(PADCHEST_IMAGES)
    
    set_seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    # Create output directory for this configuration - organized by training domain
    train_domain = f"{TRAIN_SEX}_{TRAIN_SCANNER}"
    output_dir = os.path.join(
        PREDICTIONS_DIR,
        train_domain,
        MODEL_TYPE,
        f"seed_{SEED}"
    )
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"\n{'='*60}")
    print(f"DUAL SHIFT TRAINING")
    print(f"Training on (ID): Sex={TRAIN_SEX}, Scanner={TRAIN_SCANNER}")
    print(f"OOD domain: Sex={OTHER_SEX}, Scanner={OTHER_SCANNER}")
    print(f"Model: {MODEL_TYPE}, Seed: {SEED}")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")
    
    # Data transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=5, translate=(0.15, 0.15), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0),
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    
    # Setup DataModule with dual shift
    data_module = PadChestDataModule(
        csv_file=CSV_FILE,
        image_dir=IMAGE_DIR,
        batch_size=BATCH_SIZE,
        num_workers=args.num_workers,
    )
    data_module.transforms = data_transforms
    data_module.setup_dual_shift(train_sex=TRAIN_SEX, train_scanner=TRAIN_SCANNER)
    
    # Subsample training data if requested
    if args.train_samples is not None and args.train_samples < len(data_module.train_df):
        from data_handling.data import PadChestDataset
        from torch.utils.data import WeightedRandomSampler
        print(f"\n--- Subsampling training data: {len(data_module.train_df)} -> {args.train_samples} ---")
        data_module.train_df = data_module.train_df.sample(n=args.train_samples, random_state=SEED).reset_index(drop=True)
        data_module.train_dataset = PadChestDataset(data_module.train_df, data_module.image_dir, data_module.transforms['train'])
        # Recreate weighted sampler
        class_counts = data_module.train_df.pneumonia.value_counts().sort_index()
        num_samples = len(data_module.train_df)
        class_weights_map = (num_samples / (len(class_counts) * class_counts)).to_dict()
        sample_weights = data_module.train_df['pneumonia'].map(class_weights_map).to_numpy()
        data_module.sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        print(f"  Training samples: {len(data_module.train_df)}")
    
    # Subsample validation data if requested
    from data_handling.data import PadChestDataset
    if args.val_samples_id is not None and args.val_samples_id < len(data_module.val_df):
        print(f"--- Subsampling ID validation: {len(data_module.val_df)} -> {args.val_samples_id} ---")
        data_module.val_df = data_module.val_df.sample(n=args.val_samples_id, random_state=SEED).reset_index(drop=True)
        data_module.val_dataset = PadChestDataset(data_module.val_df, data_module.image_dir, data_module.transforms['val'])
    
    if args.val_samples_ood is not None and args.val_samples_ood < len(data_module.ood_val_df):
        print(f"--- Subsampling OOD validation: {len(data_module.ood_val_df)} -> {args.val_samples_ood} ---")
        data_module.ood_val_df = data_module.ood_val_df.sample(n=args.val_samples_ood, random_state=SEED).reset_index(drop=True)
        data_module.ood_val_dataset = PadChestDataset(data_module.ood_val_df, data_module.image_dir, data_module.transforms['val'])
    
    # Get dataloaders
    train_loader = data_module.train_dataloader()
    val_loader_id = data_module.val_dataloader()
    val_loader_ood = data_module._get_safe_dataloader(data_module.ood_val_dataset, shuffle=False)
    
    # Model setup
    print(f"\nModel Type: {MODEL_TYPE}")
    if MODEL_TYPE == "resnet":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif MODEL_TYPE == "vit":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        model.heads.head = nn.Linear(model.heads.head.in_features, 2)
    elif MODEL_TYPE == "densenet":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler('cuda')  # AMP scaler for mixed precision
    
    # Phase 1: Train head only
    print("\n--- Phase 1: Training the classifier head ---")
    for param in model.parameters():
        param.requires_grad = False
    
    if MODEL_TYPE == "resnet":
        for param in model.fc.parameters():
            param.requires_grad = True
        optimizer_head = optim.AdamW(model.fc.parameters(), lr=1e-4)
    elif MODEL_TYPE == "vit":
        for param in model.heads.parameters():
            param.requires_grad = True
        optimizer_head = optim.AdamW(model.heads.parameters(), lr=1e-4)
    elif MODEL_TYPE == "densenet":
        for param in model.classifier.parameters():
            param.requires_grad = True
        optimizer_head = optim.AdamW(model.classifier.parameters(), lr=1e-4)
    
    for epoch in range(5):
        print(f'\nEpoch {epoch+1}/5 (Head Training)')
        model.train()
        running_loss, all_labels, all_probs = 0.0, [], []
        
        for batch in train_loader:
            if batch is None:
                continue
            inputs = batch['x'].to(device, non_blocking=True)
            labels = batch['y'].to(device, non_blocking=True)
            
            optimizer_head.zero_grad()
            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer_head)
            scaler.update()
            
            with torch.no_grad():
                probs = torch.nn.functional.softmax(outputs, dim=1)[:, 1]
            running_loss += loss.item() * inputs.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().detach().numpy())
        
        if all_labels:
            train_preds = (np.array(all_probs) > 0.5).astype(int)
            train_loss = running_loss / len(all_labels)
            train_acc = accuracy_score(all_labels, train_preds)
            train_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
            print(f"{'Train':<10} | Loss: {train_loss:.4f} Acc: {train_acc:.4f} AUC: {train_auc:.4f}")
        
        val_id_metrics = evaluate_model(model, val_loader_id, criterion, device)
        val_ood_metrics = evaluate_model(model, val_loader_ood, criterion, device)
        print(f"{'Val ID':<10} | Loss: {val_id_metrics['loss']:.4f} Acc: {val_id_metrics['accuracy']:.4f} AUC: {val_id_metrics['auc']:.4f}")
        print(f"{'Val OOD':<10} | Loss: {val_ood_metrics['loss']:.4f} Acc: {val_ood_metrics['accuracy']:.4f} AUC: {val_ood_metrics['auc']:.4f}")
    
    # Phase 2: Fine-tune all layers
    print("\n--- Phase 2: Fine-tuning the entire network ---")
    for param in model.parameters():
        param.requires_grad = True
    
    optimizer_full = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer_full, mode='max', factor=0.1, patience=5)
    
    best_val_auc = 0
    
    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS} (Full Fine-tuning)')
        model.train()
        running_loss, all_labels, all_probs = 0.0, [], []
        
        for batch in train_loader:
            if batch is None:
                continue
            inputs = batch['x'].to(device, non_blocking=True)
            labels = batch['y'].to(device, non_blocking=True)
            
            optimizer_full.zero_grad()
            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer_full)
            scaler.update()
            
            with torch.no_grad():
                probs = torch.nn.functional.softmax(outputs, dim=1)[:, 1]
            running_loss += loss.item() * inputs.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().detach().numpy())
        
        if all_labels:
            train_preds = (np.array(all_probs) > 0.5).astype(int)
            train_loss = running_loss / len(all_labels)
            train_acc = accuracy_score(all_labels, train_preds)
            train_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
            print(f"{'Train':<10} | Loss: {train_loss:.4f} Acc: {train_acc:.4f} AUC: {train_auc:.4f}")
        
        val_id_metrics = evaluate_model(model, val_loader_id, criterion, device)
        val_ood_metrics = evaluate_model(model, val_loader_ood, criterion, device)
        print(f"{'Val ID':<10} | Loss: {val_id_metrics['loss']:.4f} Acc: {val_id_metrics['accuracy']:.4f} AUC: {val_id_metrics['auc']:.4f}")
        print(f"{'Val OOD':<10} | Loss: {val_ood_metrics['loss']:.4f} Acc: {val_ood_metrics['accuracy']:.4f} AUC: {val_ood_metrics['auc']:.4f}")
        
        scheduler.step(val_id_metrics['auc'])
        
        # Save checkpoint - standardized naming: seed_{seed}_trained_on_{sex}_{scanner}_{model}
        checkpoint_base = f"seed_{SEED}_trained_on_{TRAIN_SEX}_{TRAIN_SCANNER}_{MODEL_TYPE}"
        save_path = os.path.join(
            CHECKPOINT_DIR, 
            f"{checkpoint_base}_epoch_{epoch+1}.pth"
        )
        torch.save(model.state_dict(), save_path)
        
        if val_id_metrics['auc'] > best_val_auc:
            best_val_auc = val_id_metrics['auc']
            best_path = os.path.join(
                CHECKPOINT_DIR,
                f"{checkpoint_base}_best.pth"
            )
            torch.save(model.state_dict(), best_path)
            print(f"New best model saved! Val ID AUC: {best_val_auc:.4f}")
    
    print("\n--- Training Complete ---")
    
    # Final evaluation and save predictions
    print("\n" + "="*60)
    print("FINAL EVALUATION - ID vs OOD")
    print("="*60)
    
    all_loaders = data_module.get_dual_shift_dataloaders()
    
    # Define test sets of interest
    test_sets = {
        'test_ID': all_loaders.get('test_ID'),
        'test_OOD': all_loaders.get('test_OOD'),
        'cf_test_ID': all_loaders.get('cf_test_ID'),
        'cf_test_OOD': all_loaders.get('cf_test_OOD'),
    }
    
    # Add perturbation sets
    for key in all_loaders:
        if key.startswith('test_ID_') and any(p in key for p in ['gamma', 'contrast', 'brightness', 'sharpness', 'blur']):
            test_sets[key] = all_loaders[key]
    
    print(f"\n{'Set':<25} {'AUC':<10} {'AP':<10} {'Acc':<10}")
    print("-" * 55)
    
    for name, loader in test_sets.items():
        if loader is not None:
            metrics = evaluate_model(model, loader, criterion, device)
            print(f"{name:<25} {metrics['auc']:<10.4f} {metrics['ap']:<10.4f} {metrics['accuracy']:<10.4f}")
            
            # Save predictions
            if len(metrics['labels']) > 0:
                np.savez(
                    os.path.join(output_dir, f"{name}.npz"),
                    y_true=metrics['labels'],
                    y_probas=metrics['probs']
                )
    
    print(f"\nPredictions saved to {output_dir}")
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
