#!/usr/bin/env python3
"""
PyTorch training script for practical-dl-pytorch.

Toy dataset (moons) → MLP → train/val split → metrics.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, TensorDataset


def load_moons_data(n_samples=1000, noise=0.2, random_state=42):
    """Generate binary classification toy data."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    return X, y


def create_data_loaders(X, y, batch_size=32, val_split=0.2, random_state=42):
    """Split data and create PyTorch DataLoaders."""
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_split, random_state=random_state, stratify=y
    )
    train_dataset = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train)
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val), torch.from_numpy(y_val)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


class MLP(nn.Module):
    """Simple multi-layer perceptron for binary classification."""

    def __init__(self, input_dim=2, hidden_dims=(32, 16), output_dim=2):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_x.size(0)
        _, predicted = torch.max(outputs, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy, all_preds, all_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[32, 16])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    X, y = load_moons_data()
    train_loader, val_loader = create_data_loaders(X, y, batch_size=args.batch_size)

    # Model
    model = MLP(input_dim=2, hidden_dims=args.hidden_dims, output_dim=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_state = None
    val_preds = []
    val_targets = []
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, epoch_preds, epoch_targets = evaluate(model, val_loader, criterion, device)
        val_preds = epoch_preds
        val_targets = epoch_targets
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch+1:3d}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()

    # Save metrics
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    metrics = {
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_acc"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_accuracy": history["val_acc"][-1],
        "best_val_accuracy": best_val_acc,
        "history": history,
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot loss/accuracy curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.set_title("Loss curves")

    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"], label="Validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.set_title("Accuracy curves")

    plt.tight_layout()
    plt.savefig(output_dir / "loss_accuracy_curves.png", dpi=150)
    
    # Plot confusion matrix
    cm = confusion_matrix(val_targets, val_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Validation Set)")
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150, bbox_inches='tight')
    
    print(f"Metrics saved to {output_dir / 'metrics.json'}")
    print(f"Loss/accuracy curves saved to {output_dir / 'loss_accuracy_curves.png'}")
    print(f"Confusion matrix saved to {output_dir / 'confusion_matrix.png'}")

    # Save best model
    if best_model_state is not None:
        torch.save(best_model_state, output_dir / "best_model.pth")
        print(f"Best model (val_acc={best_val_acc:.4f}) saved to {output_dir / 'best_model.pth'}")


if __name__ == "__main__":
    main()