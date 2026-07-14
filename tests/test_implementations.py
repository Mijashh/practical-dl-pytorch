"""Tests for the implemented neural network components."""

import sys
import numpy as np

# Add src to path
sys.path.insert(0, 'src')

def test_dense_layer():
    """Test Dense layer forward and backward passes."""
    from nn_from_scratch.layers import Dense
    
    # Create a simple dense layer
    layer = Dense(3, 2, weight_scale=1.0)
    
    # Create some test data
    x = np.array([[1.0, 2.0, 3.0]])
    
    # Test forward pass
    output = layer.forward(x)
    assert output.shape == (1, 2), f"Expected shape (1, 2), got {output.shape}"
    
    # Test backward pass
    dout = np.array([[0.5, -0.3]])
    dx = layer.backward(dout)
    assert dx.shape == (1, 3), f"Expected shape (1, 3), got {dx.shape}"
    assert layer.dW.shape == (3, 2), f"Expected dW shape (3, 2), got {layer.dW.shape}"
    assert layer.db.shape == (2,), f"Expected db shape (2,), got {layer.db.shape}"
    
    # Test update
    original_W = layer.W.copy()
    original_b = layer.b.copy()
    layer.update(0.1)
    assert not np.allclose(layer.W, original_W), "Weights should have been updated"
    assert not np.allclose(layer.b, original_b), "Biases should have been updated"
    
    print("Dense layer tests passed!")


def test_activations():
    """Test activation functions."""
    from nn_from_scratch.activations import relu, relu_backward, sigmoid, sigmoid_backward, tanh, tanh_backward
    
    # Test data
    x = np.array([[-1.0, 0.0, 1.0, 2.0]])
    dout = np.array([[0.1, 0.2, 0.3, 0.4]])
    
    # Test ReLU
    y = relu(x)
    expected = np.array([[0.0, 0.0, 1.0, 2.0]])
    assert np.allclose(y, expected), f"ReLU failed: expected {expected}, got {y}"
    
    dy = relu_backward(x, dout)
    expected_dy = np.array([[0.0, 0.0, 0.3, 0.4]])
    assert np.allclose(dy, expected_dy), f"ReLU backward failed: expected {expected_dy}, got {dy}"
    
    # Test sigmoid
    y = sigmoid(x)
    assert np.all(y >= 0) and np.all(y <= 1), "Sigmoid output should be between 0 and 1"
    
    dy = sigmoid_backward(x, dout)
    assert dy.shape == x.shape, f"Sigmoid backward shape mismatch: expected {x.shape}, got {dy.shape}"
    
    # Test tanh
    y = tanh(x)
    assert np.all(y >= -1) and np.all(y <= 1), "Tanh output should be between -1 and 1"
    
    dy = tanh_backward(x, dout)
    assert dy.shape == x.shape, f"Tanh backward shape mismatch: expected {x.shape}, got {dy.shape}"
    
    print("Activation function tests passed!")


def test_loss():
    """Test loss functions."""
    from nn_from_scratch.loss import softmax, cross_entropy_loss, softmax_cross_entropy
    
    # Test data
    logits = np.array([[2.0, 1.0, 0.1]])
    targets = np.array([[1.0, 0.0, 0.0]])  # First class is the target
    
    # Test softmax
    probs = softmax(logits)
    assert np.all(probs >= 0) and np.all(probs <= 1), "Softmax output should be between 0 and 1"
    assert np.allclose(np.sum(probs, axis=1), 1.0), "Softmax outputs should sum to 1"
    
    # Test cross_entropy_loss
    loss, dprobs = cross_entropy_loss(probs, targets)
    assert isinstance(loss, float), "Loss should be a scalar"
    assert dprobs.shape == probs.shape, f"Gradient shape mismatch: expected {probs.shape}, got {dprobs.shape}"
    
    # Test softmax_cross_entropy
    loss2, dlogits = softmax_cross_entropy(logits, targets)
    assert isinstance(loss2, float), "Loss should be a scalar"
    assert dlogits.shape == logits.shape, f"Gradient shape mismatch: expected {logits.shape}, got {dlogits.shape}"
    
    print("Loss function tests passed!")


if __name__ == "__main__":
    test_dense_layer()
    test_activations()
    test_loss()
    print("All tests passed!")