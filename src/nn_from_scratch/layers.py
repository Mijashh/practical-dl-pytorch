"""Neural network layers implemented from scratch."""

import numpy as np
from typing import Dict, Tuple, Optional


class Dense:
    """Fully connected (dense) layer.
    
    Parameters
    ----------
    input_dim : int
        Number of input features.
    output_dim : int
        Number of output features.
    weight_scale : float, optional
        Scaling factor for weight initialization (default 0.01).
    """
    
    def __init__(self, input_dim: int, output_dim: int, weight_scale: float = 0.01):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weight_scale = weight_scale
        
        # Initialize weights and biases
        self.W = np.random.randn(input_dim, output_dim) * weight_scale
        self.b = np.zeros(output_dim)
        
        # Store for backward pass
        self.X: Optional[np.ndarray] = None
        
        # Store gradients
        self.dW: np.ndarray = np.zeros((input_dim, output_dim))
        self.db: np.ndarray = np.zeros(output_dim)
        
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward pass through the layer.
        
        Parameters
        ----------
        X : np.ndarray
            Input array of shape (batch_size, input_dim).
            
        Returns
        -------
        np.ndarray
            Output array of shape (batch_size, output_dim).
        """
        self.X = X
        return np.dot(X, self.W) + self.b
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Backward pass through the layer.
        
        Parameters
        ----------
        dout : np.ndarray
            Gradient of loss with respect to output, shape (batch_size, output_dim).
            
        Returns
        -------
        np.ndarray
            Gradient of loss with respect to input (for chain rule).
        """
        # Gradient w.r.t. weights
        self.dW = np.dot(self.X.T, dout)
        
        # Gradient w.r.t. biases
        self.db = np.sum(dout, axis=0)
        
        # Gradient w.r.t. input (for chain rule)
        dX = np.dot(dout, self.W.T)
        
        return dX
    
    def update(self, learning_rate: float):
        """Update weights and biases using gradient descent.
        
        Parameters
        ----------
        learning_rate : float
            Learning rate for parameter updates.
        """
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db