"""Reference comparison tests against PyTorch."""

import sys
import numpy as np
import torch

# Add src to path
sys.path.insert(0, 'src')

def test_dense_layer_reference():
    """Test Dense layer against PyTorch Linear."""
    from nn_from_scratch.layers import Dense
    
    # Create identical inputs
    batch_size, input_dim, output_dim = 2, 3, 4
    np.random.seed(42)
    x_np = np.random.randn(batch_size, input_dim).astype(np.float32)
    x_torch = torch.from_numpy(x_np).requires_grad_(True)
    
    # Create our layer
    layer_np = Dense(input_dim, output_dim, weight_scale=1.0)
    # Set identical weights and biases
    np.random.seed(42)
    layer_np.W = np.random.randn(input_dim, output_dim).astype(np.float32)
    layer_np.b = np.random.randn(output_dim).astype(np.float32)
    
    # Create PyTorch layer with same weights
    layer_torch = torch.nn.Linear(input_dim, output_dim, bias=True)
    with torch.no_grad():
        layer_torch.weight.data = torch.from_numpy(layer_np.W.T.copy())
        layer_torch.bias.data = torch.from_numpy(layer_np.b.copy())
    
    # Forward pass
    y_np = layer_np.forward(x_np)
    y_torch = layer_torch(x_torch)
    
    # Check forward pass
    max_error = np.max(np.abs(y_np - y_torch.detach().numpy()))
    assert max_error < 1e-6, f"Forward pass error too large: {max_error}"
    
    # Backward pass
    dout_np = np.random.randn(batch_size, output_dim).astype(np.float32)
    dout_torch = torch.from_numpy(dout_np)
    
    # First compute our backward pass
    dx_np = layer_np.backward(dout_np)
    
    # Then compute PyTorch gradients
    y_torch.backward(dout_torch)
    dx_torch = x_torch.grad
    
    # Check backward pass
    max_error = np.max(np.abs(dx_np - dx_torch.numpy()))
    assert max_error < 1e-6, f"Backward pass error too large: {max_error}"
    
    # Check weight gradients
    dW_torch = layer_torch.weight.grad.T.numpy()
    max_error = np.max(np.abs(layer_np.dW - dW_torch))
    assert max_error < 1e-6, f"Weight gradient error too large: {max_error}"
    
    # Check bias gradients
    db_torch = layer_torch.bias.grad.numpy()
    max_error = np.max(np.abs(layer_np.db - db_torch))
    assert max_error < 1e-6, f"Bias gradient error too large: {max_error}"
    
    print("Dense layer reference test passed!")


def test_activations_reference():
    """Test activation functions against PyTorch."""
    from nn_from_scratch.activations import relu, relu_backward, sigmoid, sigmoid_backward, tanh, tanh_backward
    
    # Create identical inputs
    np.random.seed(42)
    x_np = np.random.randn(2, 3).astype(np.float32)
    x_torch = torch.from_numpy(x_np).requires_grad_(True)
    dout_np = np.random.randn(2, 3).astype(np.float32)
    dout_torch = torch.from_numpy(dout_np)
    
    # Test ReLU
    y_np = relu(x_np)
    y_torch = torch.relu(x_torch)
    max_error = np.max(np.abs(y_np - y_torch.detach().numpy()))
    assert max_error < 1e-6, f"ReLU forward error too large: {max_error}"
    
    # ReLU backward
    dy_np = relu_backward(x_np, dout_np)
    y_torch.backward(dout_torch, retain_graph=True)
    dy_torch = x_torch.grad.numpy()
    max_error = np.max(np.abs(dy_np - dy_torch))
    assert max_error < 1e-6, f"ReLU backward error too large: {max_error}"
    
    # Reset gradients
    x_torch.grad.zero_()
    
    # Test sigmoid
    y_np = sigmoid(x_np)
    y_torch = torch.sigmoid(x_torch)
    max_error = np.max(np.abs(y_np - y_torch.detach().numpy()))
    assert max_error < 1e-6, f"Sigmoid forward error too large: {max_error}"
    
    # Sigmoid backward
    dy_np = sigmoid_backward(x_np, dout_np)
    y_torch.backward(dout_torch, retain_graph=True)
    dy_torch = x_torch.grad.numpy()
    max_error = np.max(np.abs(dy_np - dy_torch))
    assert max_error < 1e-6, f"Sigmoid backward error too large: {max_error}"
    
    # Reset gradients
    x_torch.grad.zero_()
    
    # Test tanh
    y_np = tanh(x_np)
    y_torch = torch.tanh(x_torch)
    max_error = np.max(np.abs(y_np - y_torch.detach().numpy()))
    assert max_error < 1e-6, f"Tanh forward error too large: {max_error}"
    
    # Tanh backward
    dy_np = tanh_backward(x_np, dout_np)
    y_torch.backward(dout_torch)
    dy_torch = x_torch.grad.numpy()
    max_error = np.max(np.abs(dy_np - dy_torch))
    assert max_error < 1e-6, f"Tanh backward error too large: {max_error}"
    
    print("Activation functions reference test passed!")


def test_loss_reference():
    """Test loss functions against PyTorch."""
    from nn_from_scratch.loss import softmax, cross_entropy_loss, softmax_cross_entropy
    
    # Create identical inputs
    np.random.seed(42)
    logits_np = np.random.randn(2, 3).astype(np.float32)
    targets_np = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32)  # One-hot encoded
    
    logits_torch = torch.from_numpy(logits_np).requires_grad_(True)
    targets_torch = torch.from_numpy(targets_np)
    
    # Test softmax
    probs_np = softmax(logits_np)
    probs_torch = torch.softmax(logits_torch, dim=1)
    max_error = np.max(np.abs(probs_np - probs_torch.detach().numpy()))
    assert max_error < 1e-6, f"Softmax error too large: {max_error}"
    
    # Test cross_entropy_loss (our implementation takes probabilities)
    probs_np = softmax(logits_np)  # Apply our softmax first
    loss_np, dprobs_np = cross_entropy_loss(probs_np, targets_np)
    
    # For PyTorch comparison, we'll use their cross_entropy which internally applies log_softmax
    loss_torch = torch.nn.functional.cross_entropy(logits_torch, targets_torch)
    
    # Test softmax_cross_entropy (combined function)
    loss2_np, dlogits_np = softmax_cross_entropy(logits_np, targets_np)
    
    # Compare our combined function with PyTorch (their cross_entropy combines softmax + cross_entropy)
    max_error = np.abs(loss2_np - loss_torch.item())
    assert max_error < 1e-6, f"Softmax+Cross-entropy loss error too large: {max_error}"
    
    # For gradient comparison, let's compute PyTorch's gradient
    loss_torch.backward()
    dlogits_torch = logits_torch.grad
    
    max_error = np.max(np.abs(dlogits_np - dlogits_torch.numpy()))
    assert max_error < 1e-6, f"Softmax+Cross-entropy gradient error too large: {max_error}"
    
    print("Loss functions reference test passed!")


if __name__ == "__main__":
    test_dense_layer_reference()
    test_activations_reference()
    test_loss_reference()
    print("All reference tests passed!")