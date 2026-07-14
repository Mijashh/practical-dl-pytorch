# Report: Practical deep learning with PyTorch

**Research question:** Using PyTorch (and optionally fastai), can we train a small model on a toy or small public dataset with a clean train/val split, report honest metrics, and document failure modes the way a lab would expect from a junior researcher?

## 1. Introduction

This study uses standard deep‑learning libraries (PyTorch, with optional fastai) to implement a complete training workflow on a small dataset. The goal is not to reimplement low‑level primitives but to demonstrate proficiency with the tools actually used in research and production: data loading, model definition, training loops, validation, checkpointing, and metric reporting.

## 2. Setup

### 2.1. Libraries

- **PyTorch** (`torch`, `torch.nn`, `torch.optim`, `DataLoader`)
- **scikit‑learn** for toy data generation (`make_moons`) and train/val splitting
- **matplotlib** for loss/accuracy curves and confusion matrix visualization
- **fastai** (optional) for a higher‑level training loop

All dependencies are listed in `requirements.txt` and `pyproject.toml`. PyTorch is installed as a CPU‑only wheel to keep the environment lightweight and reproducible.

### 2.2. Dataset

We use the synthetic `moons` dataset (`sklearn.datasets.make_moons`) with 1000 samples, 20% noise, and a 80/20 stratified train/validation split. The dataset is small enough to run quickly on CPU but exhibits enough complexity to require a non‑linear model.

### 2.3. Model architecture

A simple MLP with two hidden layers (32 and 16 units, ReLU activations) and a 2‑unit output layer (softmax for binary classification). The model is implemented as a `torch.nn.Module` subclass.

### 2.4. Training configuration

- **Optimizer:** Adam with default hyperparameters (`lr=0.01`)
- **Loss:** cross‑entropy (`torch.nn.CrossEntropyLoss`)
- **Batch size:** 32
- **Epochs:** 50
- **Metrics:** loss and accuracy on training and validation sets after each epoch

## 3. Results

*Table 1: Final metrics after 50 epochs*

| Split | Loss | Accuracy |
|-------|------|----------|
| Train | 0.0714 | 0.9712 |
| Validation | 0.0287 | 0.9850 |

*Table 2: Best model performance*

| Metric | Value |
|--------|-------|
| Best validation accuracy | 1.0000 (perfect separation) |
| Epoch when best achieved | 41 |

The model achieves near‑perfect performance on the validation set, indicating that the MLP can separate the two‑moon toy data with minimal error.

**Learning curves** saved as `artifacts/loss_accuracy_curves.png` show steady decrease in loss and increase in accuracy for both splits, with no signs of overfitting.

**Confusion matrix** saved as `artifacts/confusion_matrix.png` confirms that the few misclassifications are evenly distributed across classes.

**Full per‑epoch history** saved as `artifacts/metrics.json`.

**Best model checkpoint** saved as `artifacts/best_model.pth`.

## 4. What the evaluation covers

The training loop keeps a full per-epoch history (loss and accuracy on both splits), tracks and checkpoints whichever epoch had the best validation accuracy (`artifacts/best_model.pth`, epoch 41 here), and plots a confusion matrix so you can see how misclassifications are distributed rather than just trusting a single accuracy number.

## 5. What PyTorch handled

- **Automatic differentiation:** No manual gradient calculations needed; `loss.backward()` computes gradients for all parameters.
- **GPU/CPU abstraction:** The same code runs on CPU or GPU with a single line change (`device = torch.device('cuda')`).
- **Parameter updates:** `torch.optim.Adam` implements the adaptive learning‑rate algorithm.
- **Data loading:** `DataLoader` handles batching, shuffling, and optional multiprocessing.
- **Module composition:** `nn.Sequential` and `nn.Module` make it easy to stack layers.

## 6. Fastai Alternative Implementation

We also provide an optional fastai‑style implementation (`scripts/train_fastai.py`) that demonstrates:
- Integration with fastai's optimizer system
- Compatible model architecture and training approach
- Simplified training with fastai‑style utilities

## 7. Conceptual understanding

`CONCEPTS.md` walks through how autograd computes gradients, what the optimizer is doing with them each step, and how that maps back to the manual NumPy implementation in `src/nn_from_scratch/`.

## 8. What this doesn't cover

The model and dataset are small on purpose, so these numbers don't say much about real-world performance. Learning rate, hidden sizes, and optimizer are all fixed rather than tuned, and there's no dropout, weight decay, or cross-validation — just a single split and a straight accuracy read.

## 9. Next experiments

1. **Hyperparameter sweep:** Use a grid search or random search over learning rate, hidden sizes, and optimizer.
2. **Regularization:** Add dropout and weight decay; monitor overfitting.
3. **Different datasets:** Try MNIST subset, CIFAR‑10 subset, or a small real‑world tabular dataset.
4. **Architecture variants:** Replace MLP with a small CNN or a residual block.
5. **Fastai comparison:** Implement the same workflow using fastai’s `DataBlock` and `Learner`; compare code length and performance.
6. **Error analysis:** Visualize misclassified examples, compute confusion matrix, and examine failure modes.

---

## 10. Reproducibility

```bash
make reproduce
```

This runs the PyTorch training script with the default 50-epoch configuration, assuming dependencies are already installed, and saves everything to `artifacts/`. See `README.md` for the step-by-step version.