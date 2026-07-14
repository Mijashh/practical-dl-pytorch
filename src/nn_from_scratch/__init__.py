"""Neural Net From Scratch package (scaffolding)."""

__version__ = "0.1.0"

# Export main classes/functions (stubs for now)
__all__ = [
    "Dense",
    "relu",
    "sigmoid",
    "tanh",
    "softmax",
    "cross_entropy_loss",
    "softmax_cross_entropy",
    "SGD",
    "Adam",
    "MLP",
]

# Lazy imports to avoid circular dependencies
# Actual implementations will be added later