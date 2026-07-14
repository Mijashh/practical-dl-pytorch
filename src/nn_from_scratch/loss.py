"""Loss functions implemented from scratch."""

import numpy as np
from typing import Tuple


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax function.
    
    Parameters
    ----------
    logits : np.ndarray
        Unnormalized scores (logits) of shape (batch_size, num_classes).
        
    Returns
    -------
    np.ndarray
        Probabilities of shape (batch_size, num_classes).
    """
    # Numerically stable softmax
    # Subtract max for numerical stability
    logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shifted)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    return probs


def cross_entropy_loss(probs: np.ndarray, labels: np.ndarray) -> Tuple[float, np.ndarray]:
    """Cross-entropy loss.
    
    Parameters
    ----------
    probs : np.ndarray
        Probabilities of shape (batch_size, num_classes).
    labels : np.ndarray
        One-hot encoded labels of shape (batch_size, num_classes).
        
    Returns
    -------
    Tuple[float, np.ndarray]
        Scalar loss value and gradient w.r.t. probabilities.
    """
    batch_size = probs.shape[0]
    epsilon = 1e-15  # Small value to prevent log(0)
    probs_clipped = np.clip(probs, epsilon, 1 - epsilon)
    loss = -np.sum(labels * np.log(probs_clipped)) / batch_size
    
    # Gradient w.r.t. probabilities
    dprobs = (probs - labels) / batch_size
    
    return loss, dprobs


def softmax_cross_entropy(logits: np.ndarray, labels: np.ndarray) -> Tuple[float, np.ndarray]:
    """Numerically stable softmax + cross-entropy loss.
    
    Parameters
    ----------
    logits : np.ndarray
        Unnormalized scores (logits) of shape (batch_size, num_classes).
    labels : np.ndarray
        One-hot encoded labels of shape (batch_size, num_classes).
        
    Returns
    -------
    Tuple[float, np.ndarray]
        Scalar loss value and gradient w.r.t. logits.
    """
    # Numerically stable softmax
    # Subtract max for numerical stability
    logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shifted)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    # Cross-entropy loss
    batch_size = logits.shape[0]
    epsilon = 1e-15  # Small value to prevent log(0)
    probs_clipped = np.clip(probs, epsilon, 1 - epsilon)
    loss = -np.sum(labels * np.log(probs_clipped)) / batch_size
    
    # Gradient w.r.t. logits
    dlogits = (probs - labels) / batch_size
    
    return loss, dlogits


def softmax_cross_entropy_backward(dout: float, logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Backward pass for softmax cross-entropy loss.
    
    Parameters
    ----------
    dout : float
        Gradient of loss with respect to output (scalar).
    logits : np.ndarray
        Unnormalized scores (logits) of shape (batch_size, num_classes).
    labels : np.ndarray
        One-hot encoded labels of shape (batch_size, num_classes).
        
    Returns
    -------
    np.ndarray
        Gradient of loss with respect to logits.
    """
    # This function is included for completeness but the gradient is computed
    # directly in softmax_cross_entropy for efficiency
    logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits_shifted)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    batch_size = logits.shape[0]
    return dout * (probs - labels) / batch_size