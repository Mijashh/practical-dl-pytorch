"""Training script for the from‑scratch neural network."""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from .model import MLP
from .optimizers import SGD, Adam
from .loss import softmax_cross_entropy


def make_moons(n_samples=100, noise=0.1, random_state=None):
    """Make two interleaving half circles."""
    if random_state is not None:
        np.random.seed(random_state)
    
    n_samples_out = n_samples // 2
    n_samples_in = n_samples - n_samples_out
    
    outer_circ_x = np.cos(np.linspace(0, np.pi, n_samples_out))
    outer_circ_y = np.sin(np.linspace(0, np.pi, n_samples_out))
    inner_circ_x = 1 - np.cos(np.linspace(0, np.pi, n_samples_in))
    inner_circ_y = 1 - np.sin(np.linspace(0, np.pi, n_samples_in)) - 0.5
    
    X = np.vstack([np.append(outer_circ_x, inner_circ_x),
                   np.append(outer_circ_y, inner_circ_y)]).T
    y = np.hstack([np.zeros(n_samples_out, dtype=np.int32),
                   np.ones(n_samples_in, dtype=np.int32)])
    
    if noise is not None:
        X += np.random.normal(scale=noise, size=X.shape)
    
    return X, y


# Alias expected by tests/import stubs
generate_toy_data = make_moons


def train_epoch(model, optimizer, X, y, batch_size=32):
    """Train for one epoch."""
    n_samples = X.shape[0]
    n_batches = (n_samples + batch_size - 1) // batch_size
    total_loss = 0.0
    
    # Shuffle indices
    indices = np.random.permutation(n_samples)
    
    for i in range(n_batches):
        # Get batch indices
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        
        # Get batch data
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]
        
        # Forward pass
        logits = model.forward(X_batch)
        loss, dlogits = softmax_cross_entropy(logits, y_batch)
        
        # Backward pass
        grads = model.backward(dlogits)
        
        # Update parameters
        # Collect parameters and gradients for optimizer
        params = {}
        grads_for_optimizer = {}
        for i, layer in enumerate(model.layers):
            params[f'W{i}'] = layer.W
            params[f'b{i}'] = layer.b
            # The gradients from model.backward are already computed per layer
            # We need to pass them correctly to the optimizer
            grads_for_optimizer[f'W{i}'] = grads[f'W{i}']
            grads_for_optimizer[f'b{i}'] = grads[f'b{i}']
            
        optimizer.update(params, grads_for_optimizer)
        
        # Update layer parameters manually since we passed copies to optimizer
        for i, layer in enumerate(model.layers):
            layer.W = params[f'W{i}']
            layer.b = params[f'b{i}']
        
        total_loss += loss
    
    return total_loss / n_batches


def evaluate(model, X, y):
    """Evaluate model accuracy."""
    logits = model.predict(X)
    predictions = np.argmax(logits, axis=1)
    true_labels = np.argmax(y, axis=1)
    accuracy = np.mean(predictions == true_labels)
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Train a from‑scratch neural network.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--plot", action="store_true", help="Plot loss curve")
    args = parser.parse_args()

    # Generate toy data using make_moons
    print("Generating toy dataset...")
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)
    y = y.astype(np.int32)
    
    # Convert labels to one-hot encoding for 2 classes
    y_onehot = np.eye(2)[y]
    
    # Split into train and test
    n_train = int(0.8 * len(X))
    # Shuffle the data before splitting
    indices = np.random.permutation(len(X))
    X_shuffled = X[indices]
    y_shuffled = y_onehot[indices]
    y_labels_shuffled = y[indices]
    
    X_train, y_train = X_shuffled[:n_train], y_shuffled[:n_train]
    X_test, y_test = X_shuffled[n_train:], y_shuffled[n_train:]
    y_train_labels, y_test_labels = y_labels_shuffled[:n_train], y_labels_shuffled[n_train:]
    
    # Create model with better weight initialization
    print("Creating model...")
    model = MLP(layer_dims=[2, 16, 8, 2], activation="relu", weight_scale=0.1)
    
    # Create optimizer
    print(f"Using optimizer: {args.optimizer}")
    if args.optimizer == "sgd":
        optimizer = SGD(learning_rate=args.lr, momentum=0.9)
    else:
        optimizer = Adam(learning_rate=args.lr, beta1=0.9, beta2=0.999, epsilon=1e-8)
    
    # Training loop
    print("Starting training...")
    losses = []
    train_accuracies = []
    test_accuracies = []
    
    for epoch in range(args.epochs):
        loss = train_epoch(model, optimizer, X_train, y_train, args.batch_size)
        losses.append(loss)
        
        # Evaluate every few epochs
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            train_acc = evaluate(model, X_train, y_train)
            test_acc = evaluate(model, X_test, y_test)
            train_accuracies.append(train_acc)
            test_accuracies.append(test_acc)
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
    
    print("Training completed!")
    
    # Plot loss curve
    if args.plot:
        plt.figure(figsize=(12, 5))
        
        # Plot loss
        plt.subplot(1, 2, 1)
        plt.plot(losses)
        plt.title("Training Loss Curve")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True)
        
        # Plot accuracies
        plt.subplot(1, 2, 2)
        epochs_eval = list(range(0, args.epochs, 5)) + [args.epochs - 1] if (args.epochs - 1) % 5 != 0 else list(range(0, args.epochs, 5))
        plt.plot(epochs_eval, train_accuracies, label='Train')
        plt.plot(epochs_eval, test_accuracies, label='Test')
        plt.title("Accuracy Curves")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig("artifacts/loss_and_accuracy_curves.png")
        print("Saved loss and accuracy curves to artifacts/loss_and_accuracy_curves.png")


if __name__ == "__main__":
    main()