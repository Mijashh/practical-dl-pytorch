# PyTorch concepts: autograd and optimizers

Two things do most of the work in this training loop: autograd (which computes gradients for you) and the optimizer (which uses those gradients to update the weights). Here's what's actually happening under the hood.

## Autograd

Every tensor created with `requires_grad=True` gets tracked. As you run the forward pass, PyTorch builds a computational graph of every operation performed on it. When you call `loss.backward()`, it walks that graph backwards and applies the chain rule to compute a gradient for every parameter, which lands in that parameter's `.grad` attribute.

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

y = w * x + b
loss = (y - 5) ** 2

loss.backward()

print(f"dy/dw = {w.grad}")  # x = 2.0
print(f"dy/db = {b.grad}")  # 1.0
```

A few things worth knowing:

- The graph is built on the fly as you run code (define-by-run), not compiled ahead of time.
- Only tensors with `requires_grad=True` get tracked.
- Call `.detach()` to pull a tensor out of the graph, and wrap inference code in `torch.no_grad()` so gradients aren't tracked when you don't need them.

## Optimizers

The optimizer takes the gradients autograd computed and decides how to update each parameter. A typical step looks like:

```python
for epoch in range(epochs):
    for batch in dataloader:
        optimizer.zero_grad()      # clear gradients from last step
        outputs = model(batch)
        loss = criterion(outputs, targets)
        loss.backward()            # compute gradients
        optimizer.step()           # update parameters
```

This project uses Adam (`torch.optim.Adam`), which adapts the learning rate per parameter based on gradient history. Plain SGD and RMSprop are also built in if you want to compare:

```python
torch.optim.SGD(model.parameters(), lr=0.01)
torch.optim.Adam(model.parameters(), lr=0.001)
torch.optim.RMSprop(model.parameters(), lr=0.01)
```

## Why this matters even with a framework doing the work

`src/nn_from_scratch/` has a manual NumPy implementation of the same backprop math. It's slower and has none of PyTorch's GPU support or dynamic graph handling, but it makes it obvious what `loss.backward()` and `optimizer.step()` are actually doing — useful when a training run misbehaves and you need to reason about where a gradient went wrong rather than just trusting the framework.
