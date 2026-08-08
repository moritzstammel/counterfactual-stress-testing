"""Train an EMBED breast-density classifier (4-class BI-RADS) on the base
scanner (Selenia Dimensions, scanner_model=0).

Produces checkpoints named to match the EMBED stress-test runner
(stress_testing/run_embed.py), i.e.
    {arch}_trained_on_0_split_on_scanner_model_seed_{seed}_epoch_15_10000_more_augments.pth

Sweep the paper grid (3 architectures x 3 seeds) with e.g.:
    for a in resnet densenet vit; do for s in 33 34 35; do
        pixi run python classification/train_embed.py --model $a --seed $s
    done; done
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
from tqdm import tqdm

from helpers.helpers import set_seed
from data_handling.data import EmbedDataModule
from config.paths import EMBED_CSV, EMBED_IMAGES, CHECKPOINTS_DIR

NUM_CLASSES = 4  # BI-RADS density A/B/C/D


def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss, all_labels, all_probs = 0.0, [], []
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                continue
            inputs, labels = batch["x"].to(device), batch["y"].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            running_loss += loss.item() * inputs.size(0)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().detach().numpy())

    if not all_labels:
        return {"loss": 0.0, "accuracy": 0.0, "auc": 0.0}

    all_probs = np.array(all_probs)
    all_preds = np.argmax(all_probs, axis=1)
    epoch_loss = running_loss / len(all_labels)
    epoch_acc = accuracy_score(all_labels, all_preds)
    if len(np.unique(all_labels)) > 1:
        epoch_auc = roc_auc_score(
            all_labels, all_probs, multi_class="ovr", average="macro",
            labels=list(range(NUM_CLASSES)),
        )
    else:
        epoch_auc = 0.0
    return {"loss": epoch_loss, "accuracy": epoch_acc, "auc": epoch_auc}


def build_model(model_type: str) -> nn.Module:
    if model_type == "resnet":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        head = model.fc
    elif model_type == "vit":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
        head = model.heads
    elif model_type == "densenet":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
        head = model.classifier
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return model, head


def main():
    parser = argparse.ArgumentParser(description="Train EMBED density classifier")
    parser.add_argument("--model", type=str, default="resnet",
                        choices=["resnet", "densenet", "vit"])
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_samples", type=int, default=10000,
                        help="Size of the matched base-scanner test set.")
    args = parser.parse_args()

    set_seed(args.seed)
    checkpoint_dir = Path(CHECKPOINTS_DIR) / "embed"
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | model={args.model} seed={args.seed}")

    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.05),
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

    data_module = EmbedDataModule(
        csv_file=Path(EMBED_CSV),
        image_dir=Path(EMBED_IMAGES),
        batch_size=args.batch_size,
        transforms=data_transforms,
    )
    # Trains on the base scanner (scanner_model=0); builds the matched base-scanner
    # test set plus the counterfactual / real-OOD / perturbation sets used later
    # by the stress-testing pipeline.
    data_module.setup(N_SAMPLES=args.n_samples)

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
        for batch in tqdm(train_loader, desc=f"Head epoch {epoch + 1}"):
            if batch is None:
                continue
            inputs, labels = batch["x"].to(device), batch["y"].to(device)
            optimizer_head.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer_head.step()
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        print(f"Val | loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f} auc {val_metrics['auc']:.4f}")

    # Phase 2: fine-tune the whole network.
    print("\n--- Phase 2: fine-tuning the full network ---")
    for param in model.parameters():
        param.requires_grad = True
    optimizer_full = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer_full, mode="max", factor=0.1, patience=5)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs} (full)")
        model.train()
        for batch in tqdm(train_loader, desc=f"Full epoch {epoch + 1}"):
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

    # Save with the exact name the EMBED stress-test runner expects.
    save_path = checkpoint_dir / (
        f"{args.model}_trained_on_0_split_on_scanner_model_seed_{args.seed}"
        f"_epoch_{args.epochs}_10000_more_augments.pth"
    )
    torch.save(model.state_dict(), save_path)
    print(f"\nTraining complete. Saved to {save_path}")


if __name__ == "__main__":
    main()
