"""Simple neural network model composed of from‑scratch layers."""

import numpy as np
from typing import List, Dict, Any, Optional
from .layers import Dense
from .activations import relu, relu_backward, sigmoid, sigmoid_backward, tanh, tanh_backward


class MLP:
    """Multi‑layer perceptron.

    Parameters
    ----------
    layer_dims : list of int
        Dimensions of each layer, including input and output.
        Example: [784, 128, 64, 10] for a 3‑layer network.
    activation : str, optional
        Activation function to use between layers ('relu', 'sigmoid', 'tanh').
        Default is 'relu'.
    weight_scale : float, optional
        Scaling factor for weight initialization (default 0.01).
    """

    def __init__(
        self,
        layer_dims: List[int],
        activation: str = "relu",
        weight_scale: float = 0.01,
    ):
        self.layer_dims = layer_dims
        self.activation = activation
        self.weight_scale = weight_scale
        self.layers: List[Dense] = []
        self.cache: Dict[str, Any] = {}

        # Map activation function names to functions
        self.activation_fn = {
            'relu': relu,
            'sigmoid': sigmoid,
            'tanh': tanh
        }[activation]
        
        self.activation_backward_fn = {
            'relu': relu_backward,
            'sigmoid': sigmoid_backward,
            'tanh': tanh_backward
        }[activation]

        # Initialize layers
        for i in range(len(layer_dims) - 1):
            self.layers.append(Dense(layer_dims[i], layer_dims[i+1], weight_scale))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass through the network."""
        cache = {'X': x}
        
        # Forward pass through each layer
        for i, layer in enumerate(self.layers):
            x = layer.forward(x)
            cache[f'Z{i}'] = x  # Store pre-activation values
            
            # Apply activation function except for the output layer
            if i < len(self.layers) - 1:
                x = self.activation_fn(x)
                cache[f'A{i}'] = x  # Store post-activation values
        
        cache['output'] = x
        self.cache = cache
        return x

    def backward(self, dout: np.ndarray) -> Dict[str, np.ndarray]:
        """Backward pass through the network."""
        cache = self.cache
        grads = {}
        
        # Initialize dprev for the last layer
        dprev = dout
        
        # Backward pass through each layer
        for i in reversed(range(len(self.layers))):
            # For the output layer, dout is already provided
            # For hidden layers, we compute dout from the next layer
            if i == len(self.layers) - 1:
                # Output layer - no activation function applied
                dprev = self.layers[i].backward(dprev)
            else:
                # Hidden layer - apply activation backward
                dact = self.activation_backward_fn(dprev, cache[f'Z{i}'])
                dprev = self.layers[i].backward(dact)
            
            # Store gradients with layer index
            grads[f'W{i}'] = self.layers[i].dW
            grads[f'b{i}'] = self.layers[i].db
                
        return grads

    def update(self, optimizer: Any):
        """Update network parameters using the given optimizer."""
        # Collect all parameters and gradients
        params = {}
        grads = {}
        
        for i, layer in enumerate(self.layers):
            params[f'W{i}'] = layer.W
            params[f'b{i}'] = layer.b
            
        # Get gradients from last backward pass
        # This assumes backward was called and gradients are stored somewhere
        # For simplicity, we'll pass gradients directly to optimizer in training loop
        pass

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict class scores (logits)."""
        # Forward pass without caching
        for i, layer in enumerate(self.layers):
            x = layer.forward(x)
            # Apply activation function except for the output layer
            if i < len(self.layers) - 1:
                x = self.activation_fn(x)
        return x