"""Basic import tests to verify the package structure."""

def test_import_package():
    import sys
    sys.path.insert(0, 'src')
    import nn_from_scratch  # This should exist as a package
    assert nn_from_scratch.__version__ == "0.1.0"


def test_import_modules():
    # Try importing each module (they may be empty stubs)
    import sys
    sys.path.insert(0, 'src')
    try:
        from nn_from_scratch.layers import Dense
        from nn_from_scratch.activations import relu, sigmoid, tanh
        from nn_from_scratch.loss import softmax, cross_entropy_loss
        from nn_from_scratch.optimizers import SGD, Adam
        from nn_from_scratch.model import MLP
        from nn_from_scratch.train import generate_toy_data
    except ImportError as e:
        # If any import fails, we want to know
        raise AssertionError(f"Import failed: {e}")
    # If we reach here, imports succeeded
    assert True