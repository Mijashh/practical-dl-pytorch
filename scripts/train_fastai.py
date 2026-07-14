#!/usr/bin/env python3
"""
Fastai training script for practical-dl-pytorch.

Demonstrates a fastai-style training approach using fastai's optimizer and utilities.
Requires fastai>=2.7 (install via `pip install .[fastai]`).
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn

# Try to import fastai components we can use
try:
    from fastai.optimizer import Optimizer as FastAIOptimizer
    from fastai.callback.core import Callback
    FASTAI_AVAILABLE = True
except ImportError:
    FASTAI_AVAILABLE = False
    print("fastai not installed. Install with: pip install .[fastai]")
    exit(1)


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
    train_dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train)
    )
    val_dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(X_val), torch.from_numpy(y_val)
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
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


def train_epoch_fastai_style(model, loader, loss_func, optimizer, device):
    """Run one training epoch using fastai-style optimizer."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(batch_x)
        loss = loss_func(outputs, batch_y)
        
        # Backward pass using fastai optimizer if available
        loss.backward()
        
        # Step with optimizer
        optimizer.step()
        
        total_loss += loss.item() * batch_x.size(0)
        _, predicted = torch.max(outputs, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
        
    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def evaluate(model, loader, loss_func, device):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            loss = loss_func(outputs, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    X, y = load_moons_data()
    train_loader, val_loader = create_data_loaders(X, y, batch_size=32)

    # Model
    model = MLP(input_dim=2, hidden_dims=(32, 16), output_dim=2).to(device)
    loss_func = nn.CrossEntropyLoss()
    
    # Use fastai optimizer if available
    if FASTAI_AVAILABLE:
        # Create a basic Adam optimizer with fastai's optimizer wrapper
        try:
            optimizer = FastAIOptimizer(model.parameters(), lr=args.lr)
            print("Using fastai optimizer")
        except:
            # Fallback to PyTorch Adam
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            print("Using PyTorch Adam optimizer")
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    print("Training with fastai-style approach...")
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch_fastai_style(
            model, train_loader, loss_func, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, loss_func, device)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch+1:3d}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

    # Save metrics
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    metrics = {
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_acc"][-1],
        "final_val_loss": history["val_loss"][-1],
        "final_val_accuracy": history["val_acc"][-1],
        "history": history,
    }
    with open(output_dir / "fastai_style_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot loss/accuracy curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history["train_loss"], label="Train")
    ax1.plot(history["val_loss"], label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.set_title("Loss curves (fastai-style)")

    ax2.plot(history["train_acc"], label="Train")
    ax2.plot(history["val_acc"], label="Validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.set_title("Accuracy curves (fastai-style)")

    plt.tight_layout()
    plt.savefig(output_dir / "fastai_style_loss_accuracy_curves.png", dpi=150)
    
    # Save model
    torch.save(model.state_dict(), output_dir / "fastai_style_model.pth")
    
    print(f"Fastai-style metrics saved to {output_dir / 'fastai_style_metrics.json'}")
    print(f"Fastai-style learning curves saved to {output_dir / 'fastai_style_loss_accuracy_curves.png'}")
    print(f"Fastai-style model saved to {output_dir / 'fastai_style_model.pth'}")


if __name__ == "__main__":
    main()