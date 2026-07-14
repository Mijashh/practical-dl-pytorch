"""Activation functions implemented from scratch."""

import numpy as np
from typing import Tuple


def relu(x: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit activation function.
    
    Parameters
    ----------
    x : np.ndarray
        Input array.
        
    Returns
    -------
    np.ndarray
        Output array with ReLU applied element-wise.
    """
    return np.maximum(0, x)


def relu_backward(x: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """Backward pass for ReLU activation.
    
    Parameters
    ----------
    x : np.ndarray
        Input to ReLU function.
    dout : np.ndarray
        Gradient of loss with respect to output.
        
    Returns
    -------
    np.ndarray
        Gradient of loss with respect to input.
    """
    dx = dout.copy()
    dx[x <= 0] = 0
    return dx


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid activation function.
    
    Parameters
    ----------
    x : np.ndarray
        Input array.
        
    Returns
    -------
    np.ndarray
        Output array with sigmoid applied element-wise.
    """
    # Clip x to prevent overflow
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def sigmoid_backward(x: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """Backward pass for sigmoid activation.
    
    Parameters
    ----------
    x : np.ndarray
        Input to sigmoid function.
    dout : np.ndarray
        Gradient of loss with respect to output.
        
    Returns
    -------
    np.ndarray
        Gradient of loss with respect to input.
    """
    s = sigmoid(x)
    return dout * s * (1 - s)


def tanh(x: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent activation function.
    
    Parameters
    ----------
    x : np.ndarray
        Input array.
        
    Returns
    -------
    np.ndarray
        Output array with tanh applied element-wise.
    """
    return np.tanh(x)


def tanh_backward(x: np.ndarray, dout: np.ndarray) -> np.ndarray:
    """Backward pass for tanh activation.
    
    Parameters
    ----------
    x : np.ndarray
        Input to tanh function.
    dout : np.ndarray
        Gradient of loss with respect to output.
        
    Returns
    -------
    np.ndarray
        Gradient of loss with respect to input.
    """
    return dout * (1 - np.tanh(x)**2)