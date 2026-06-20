# gradlite

A tiny **from-scratch deep-learning framework** with reverse-mode automatic
differentiation — built on nothing but Python and NumPy.

It is small enough to read in one sitting (~825 lines of library code) yet real
enough to **train an MLP on MNIST to 97.6% test accuracy** in under a second per
epoch on a laptop CPU. No PyTorch, no TensorFlow, no JAX — just a hand-written
autograd engine that powers a PyTorch-style `nn` / `optim` API on top.

```text
$ python examples/mnist_mlp.py
Loading MNIST ...
train=(60000, 784)  test=(10000, 784)
epoch  1  loss=0.2275  test_acc=0.9662  (0.4s)
epoch  2  loss=0.0922  test_acc=0.9759  (0.4s)

Best test accuracy: 0.9759
PASSED: reached >95% test accuracy.
```

*(Real output. The script downloads MNIST from public mirrors and asserts >95%.)*

---

## Why this is interesting

Most "build your own autograd" projects stop at scalar values (à la micrograd) —
elegant, but far too slow to train anything real. gradlite scales the same
define-by-run, reverse-mode idea up to full n-dimensional arrays, so **one BLAS
`matmul` powers an entire linear layer** and a real MNIST epoch finishes in a
fraction of a second.

Three design decisions are what make it a *correct, trainable* framework rather
than a toy:

1. **Tensors wrap `ndarray`s, not scalars.** Forward passes are vectorized
   NumPy; backward passes propagate array-shaped gradients. This is the
   difference between "trains MNIST in seconds" and "trains MNIST overnight."

2. **Broadcasting is undone in the backward pass.** NumPy broadcasts the forward
   pass silently; the gradient must be summed back over every axis that was
   expanded. Every elementwise op routes through one `_unbroadcast` helper — this
   is the single most common bug in homemade autograd engines, and it is handled
   in exactly one place.

3. **Cross-entropy is fused with log-softmax.** The loss emits the clean
   closed-form gradient `(softmax − onehot) / N` directly, which is numerically
   bulletproof — no `log(0)` NaNs even on logits of magnitude 1000 — and is
   exactly why MNIST converges cleanly from the first epoch.

Beyond that, the engine is hardened against the things that bite real models:
the `backward()` graph walk is **iterative** (an explicit stack, not recursion)
so a 20,000-deep graph — an unrolled loop or RNN — does not blow Python's
recursion limit; the `@` operator's backward handles NumPy's **full matmul
semantics** (batched, broadcast, and 1-D vector operands), so a shared weight in
a batched matmul gets a correctly-reduced gradient instead of a silently
corrupted one; and `Module.parameters()` discovers parameters nested in lists
and dicts, so a model that stashes its layers in a dict still actually learns.

**Every gradient in the engine is verified against central finite differences**
in the test suite (44 tests, all passing).

---

## Architecture

gradlite is a layered stack, each layer depending only on the ones below it:

```
        examples/mnist_mlp.py        <- a real >95% training run
                  |
   nn (Module/Linear/Sequential)  +  optim (SGD/Adam)  +  utils (DataLoader)
                  |                        |
   functional (softmax / log_softmax / fused cross_entropy)
                  |
            Tensor  +  backward()         <- the reverse-mode autograd engine
                  |
                NumPy
```

**The autograd engine (`tensor.py`).** A `Tensor` wraps a NumPy array and, for
every operation, records (a) the child tensors it was built from and (b) a
`_backward` closure that knows how to push the upstream gradient into those
children. Together these form a dynamic computation graph — built on the fly as
the forward pass runs (*define-by-run*). Calling `.backward()` on a scalar
output:

1. walks the graph with an iterative post-order DFS to get a reverse-topological
   ordering of every node,
2. seeds the output gradient with ones,
3. visits nodes in reverse-topo order, calling each node's `_backward` to
   accumulate gradients into its inputs.

Because a tensor consumed by two different operations receives gradient
contributions from both paths, gradients are **accumulated** (`+=`), which is
exactly what the chain rule requires for a node with multiple consumers.

**The neural-net layer (`nn.py`).** `Module` auto-discovers its `Parameter`s and
sub-`Module`s by scanning `__dict__` (recursing through nested lists/tuples/dicts),
so `model.parameters()` returns a flat list ready to hand to an optimizer —
mirroring PyTorch's ergonomics with none of the magic.

**The optimizers (`optim.py`).** `SGD` (with momentum + weight decay) and `Adam`
(with bias-corrected first/second moments) keep their per-parameter state keyed
by parameter identity, so they are fully decoupled from the autograd graph.

| Module | Responsibility |
| --- | --- |
| `gradlite/tensor.py` | `Tensor`, all differentiable ops, reverse-mode `backward()` |
| `gradlite/functional.py` | stable `softmax`, `log_softmax`, fused `cross_entropy` |
| `gradlite/nn.py` | `Module`, `Parameter`, `Linear`, `Sequential`, `ReLU`, `Tanh` |
| `gradlite/optim.py` | `SGD`, `Adam` |
| `gradlite/init.py` | Kaiming / Xavier weight initialization |
| `gradlite/utils.py` | `DataLoader`, `accuracy`, `one_hot` |

---

## Install

gradlite has exactly one runtime dependency: NumPy.

```bash
git clone https://github.com/Vansh4195/gradlite.git
cd gradlite

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # just numpy

# optional: install as a package so `import gradlite` works from anywhere
pip install -e .
# (dev extras) pip install -e ".[dev]"   # pytest + ruff
```

Requires Python 3.9+.

---

## Quick start

```python
import numpy as np
import gradlite as gl
import gradlite.nn as nn
import gradlite.optim as optim
from gradlite import Tensor

model = nn.Sequential(
    nn.Linear(784, 256), nn.ReLU(),
    nn.Linear(256, 128), nn.ReLU(),
    nn.Linear(128, 10),
)
opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

xb = Tensor(np.random.randn(128, 784))    # a batch of inputs
yb = np.random.randint(0, 10, size=128)   # integer labels (plain NumPy)

opt.zero_grad()
logits = model(xb)
loss = gl.F.cross_entropy(logits, yb)
loss.backward()
opt.step()
```

### Autograd by hand

```python
from gradlite import Tensor

x = Tensor([[1., 2., 3.]], requires_grad=True)
W = Tensor([[1.], [1.], [1.]], requires_grad=True)
y = (x @ W).relu().sum()   # pre-activation = 6 > 0, so relu is active
y.backward()

print(x.grad)   # d(y)/d(x) -> [[1. 1. 1.]]
print(W.grad)   # d(y)/d(W) -> [[1.] [2.] [3.]]
```

Run it — those are the exact gradients gradlite computes.

---

## The MNIST demo

```bash
python examples/mnist_mlp.py
```

Downloads MNIST to `~/.gradlite/mnist/` (public mirrors, no account or paid API),
trains a 784-256-128-10 ReLU MLP with Adam + standardized inputs, and asserts
>95% test accuracy. On a laptop CPU it reaches ~97.6% in two epochs, well under
a second each:

```text
Loading MNIST ...
train=(60000, 784)  test=(10000, 784)
epoch  1  loss=0.2275  test_acc=0.9662  (0.4s)
epoch  2  loss=0.0922  test_acc=0.9759  (0.4s)

Best test accuracy: 0.9759
PASSED: reached >95% test accuracy.
```

---

## Tests

```bash
pytest -q
```

```text
............................................                             [100%]
44 passed in 0.79s
```

The suite gradient-checks **every op** against central finite differences,
pins down the historically-buggy broadcasting and full matmul (batched /
broadcast / 1-D) gradient shapes, verifies parameter registration and dedup,
drives both optimizers to convergence on a convex problem, proves a deep
20,000-node graph backprops without a `RecursionError`, checks numerical
stability on huge logits, and runs a fast MNIST smoke test (skipped cleanly when
offline).

---

## API at a glance

**`Tensor`** — operators `+ - * @ ** /`, methods `.relu() .tanh() .sum()
.mean() .reshape() .transpose() .T`, attributes `.data .grad .shape .ndim
.requires_grad`, plus `.backward()` (scalar outputs only), `.detach()`, and
`.zero_grad()`.

**`gl.F`** — `relu`, `tanh`, `matmul`, `softmax`, `log_softmax`, `cross_entropy`.

**`gl.nn`** — `Module`, `Parameter`, `Linear`, `ReLU`, `Tanh`, `Sequential`.
`Module.parameters()` auto-discovers parameters for the optimizer.

**`gl.optim`** — `SGD` (momentum + weight decay) and `Adam` (bias-corrected).

**`gl.utils`** — `DataLoader`, `accuracy`, `one_hot`.

**`gl.init`** — `kaiming_uniform`, `xavier_uniform`, `zeros`.

---

## Project layout

```
gradlite/
  __init__.py      # public API surface
  tensor.py        # Tensor + reverse-mode backward()
  functional.py    # softmax / log_softmax / fused cross_entropy
  nn.py            # Module, Parameter, Linear, Sequential, ReLU, Tanh
  optim.py         # SGD, Adam
  init.py          # kaiming / xavier init
  utils.py         # DataLoader, accuracy, one_hot
examples/
  data.py          # MNIST download + IDX parsing (no accounts, no paid APIs)
  mnist_mlp.py     # the >95% training demo
tests/             # 44 gradient checks + edge cases + MNIST smoke test
```

---

## Out of scope (v1)

Dropout, BatchNorm, Conv2d, GPU/CUDA, `no_grad()` contexts, LR schedulers, and
model save/load. v1 deliberately ships a small, fully-correct core — every line
is meant to be readable and every gradient is verified.

---

## License

MIT © Vansh Singh — see [LICENSE](LICENSE).
