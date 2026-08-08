"""Train a PadChest pneumonia classifier on a single subgroup (one scanner or
one sex), for the single-attribute shift experiments.

Produces checkpoints named to match the stress-test runner
(stress_testing/run_scanner_shift.py), i.e.
    {arch}_trained_on_{trained_on}_seed_{seed}.pth
where trained_on is the in-distribution subgroup value (e.g. Imaging / Phillips
for scanner, or M / F for sex).

Sweep the paper grid (3 architectures x 3 seeds x 2 domains), e.g. for scanner:
    for a in resnet densenet vit; do for s in 33 34 35; do for d in Imaging Phillips; do
        pixi run python classification/train_padchest.py --model $a --seed $s \
            --split_on ScannerType --trained_on $d
    done; done; done
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score
from torchvision import transforms, models

from helpers.helpers import set_seed
from data_handling.data import PadChestDataModule
from config.paths import PADCHEST_CSV, PADCHEST_IMAGES, CHECKPOINTS_DIR

# Complement subgroup for each in-distribution value.
COMPLEMENT = {"Imaging": "Phillips", "Phillips": "Imaging", "M": "F", "F": "M"}


def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss, all_labels, all_probs = 0.0, [], []
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            inputs, labels = batch["x"].to(device), batch["y"].to(device)
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)[:, 1]
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().detach().numpy())

    if not all_labels:
        return {"loss": 0.0, "accuracy": 0.0, "auc": 0.0}
    all_preds = (np.array(all_probs) > 0.5).astype(int)
    epoch_loss = running_loss / len(all_labels)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    return {"loss": epoch_loss, "accuracy": epoch_acc, "auc": epoch_auc}


def build_model(model_type: str):
    if model_type == "resnet":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
        head = model.fc
    elif model_type == "vit":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        model.heads.head = nn.Linear(model.heads.head.in_features, 2)
        head = model.heads
    elif model_type == "densenet":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
        head = model.classifier
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return model, head


def main():
    parser = argparse.ArgumentParser(description="Train PadChest pneumonia classifier")
    parser.add_argument("--model", type=str, default="resnet",
                        choices=["resnet", "densenet", "vit"])
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--split_on", type=str, default="ScannerType",
                        choices=["ScannerType", "Sex"])
    parser.add_argument("--trained_on", type=str, default="Imaging",
                        help="In-distribution subgroup: Imaging/Phillips (scanner) or M/F (sex).")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    other = COMPLEMENT[args.trained_on]
    set_seed(args.seed)
    subdir = "padchest_scanner" if args.split_on == "ScannerType" else "padchest_sex"
    checkpoint_dir = Path(CHECKPOINTS_DIR) / subdir
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | model={args.model} seed={args.seed} "
          f"trained_on={args.trained_on} ({args.split_on})")

    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=5, translate=(0.15, 0.15), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0),
        ]),
        "val": transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    }

    data_module = PadChestDataModule(
        csv_file=Path(PADCHEST_CSV),
        image_dir=Path(PADCHEST_IMAGES),
        batch_size=args.batch_size,
        transforms=data_transforms,
    )
    # Group A (in-distribution) = trained_on; Group B (OOD) = complement.
    data_module.setup(split_on=args.split_on, split_values=(args.trained_on, other))

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()

    model, head = build_model(args.model)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    # Phase 1: train the classifier head only.
    print("\n--- Phase 1: training the classifier head ---")
    for param in model.parameters():
        param.requires_grad = False
    for param in head.parameters():
        param.requires_grad = True
    optimizer_head = optim.AdamW(head.parameters(), lr=1e-4)

    for epoch in range(5):
        print(f"\nEpoch {epoch + 1}/5 (head)")
        model.train()
        for batch in train_loader:
            if batch is None:
                continue
            inputs, labels = batch["x"].to(device), batch["y"].to(device)
            optimizer_head.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer_head.step()
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        print(f"Val | loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f} auc {val_metrics['auc']:.4f}")

    # Phase 2: fine-tune the full network.
    print("\n--- Phase 2: fine-tuning the full network ---")
    for param in model.parameters():
        param.requires_grad = True
    optimizer_full = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer_full, mode="max", factor=0.1, patience=5)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs} (full)")
        model.train()
        for batch in train_loader:
            if batch is None:
                continue
            inputs, labels = batch["x"].to(device), batch["y"].to(device)
            optimizer_full.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer_full.step()
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        print(f"Val | loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f} auc {val_metrics['auc']:.4f}")
        scheduler.step(val_metrics["auc"])

    # Save with the exact name the stress-test runner expects.
    save_path = checkpoint_dir / f"{args.model}_trained_on_{args.trained_on}_seed_{args.seed}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\nTraining complete. Saved to {save_path}")


if __name__ == "__main__":
    main()
