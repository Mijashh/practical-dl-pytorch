"""Optimizers from scratch."""

import numpy as np
from typing import Dict, Any, List


class SGD:
    """Stochastic Gradient Descent optimizer.

    Parameters
    ----------
    learning_rate : float
        Learning rate.
    momentum : float, optional
        Momentum factor (default 0.0).
    """

    def __init__(self, learning_rate: float, momentum: float = 0.0):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocities: Dict[str, np.ndarray] = {}

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]):
        """Update parameters using SGD (with optional momentum).

        Parameters
        ----------
        params : dict
            Dictionary of parameter arrays (modified in‑place).
        grads : dict
            Dictionary of gradient arrays.
        """
        for key in params:
            if key not in self.velocities:
                self.velocities[key] = np.zeros_like(params[key])
            
            # Update velocity with momentum
            self.velocities[key] = self.momentum * self.velocities[key] - self.learning_rate * grads[key]
            
            # Update parameters
            params[key] += self.velocities[key]


class Adam:
    """Adam optimizer.

    Parameters
    ----------
    learning_rate : float
        Learning rate.
    beta1 : float, optional
        Exponential decay rate for first moment (default 0.9).
    beta2 : float, optional
        Exponential decay rate for second moment (default 0.999).
    epsilon : float, optional
        Small constant for numerical stability (default 1e‑8).
    """

    def __init__(
        self,
        learning_rate: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        self.t: int = 0

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]):
        """Update parameters using Adam.

        Parameters
        ----------
        params : dict
            Dictionary of parameter arrays (modified in‑place).
        grads : dict
            Dictionary of gradient arrays.
        """
        self.t += 1
        
        for key in params:
            # Initialize momentum and velocity if not present
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])
            
            # Update biased first moment estimate
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            
            # Update biased second raw moment estimate
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * np.square(grads[key])
            
            # Compute bias-corrected first moment estimate
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            
            # Compute bias-corrected second raw moment estimate
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            
            # Update parameters
            params[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)