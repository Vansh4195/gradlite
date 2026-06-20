"""Functional ops that are awkward to express as plain Tensor methods.

The headline functions here are the numerically-stable ``softmax`` /
``log_softmax`` and the *fused* ``cross_entropy``.  Fusing softmax + negative
log-likelihood lets us emit the clean closed-form gradient ``(softmax - onehot)
/ N`` directly, which is what keeps training free of ``log(0)`` NaNs.

Author: Vansh Singh
"""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


def relu(x: Tensor) -> Tensor:
    return x.relu()


def tanh(x: Tensor) -> Tensor:
    return x.tanh()


def matmul(a: Tensor, b: Tensor) -> Tensor:
    return a @ b


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Row-wise softmax with max-subtraction for numerical stability."""
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=axis, keepdims=True)

    out = Tensor(probs, requires_grad=x.requires_grad, _children=(x,), _op="softmax")

    def _backward() -> None:
        # Jacobian-vector product for softmax:
        #   dx = s * (g - sum(g * s, axis))
        g = out.grad
        dot = (g * probs).sum(axis=axis, keepdims=True)
        x._accumulate(probs * (g - dot))

    out._backward = _backward
    return out


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Stable ``log(softmax(x))`` via the log-sum-exp trick."""
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    logp = shifted - log_sum_exp
    probs = np.exp(logp)

    out = Tensor(logp, requires_grad=x.requires_grad, _children=(x,), _op="log_softmax")

    def _backward() -> None:
        # d/dx log_softmax = g - softmax(x) * sum(g)
        g = out.grad
        x._accumulate(g - probs * g.sum(axis=axis, keepdims=True))

    out._backward = _backward
    return out


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean softmax cross-entropy loss (fused, numerically stable).

    Parameters
    ----------
    logits:
        ``Tensor`` of shape ``(N, C)`` of raw scores.
    targets:
        Integer class indices, shape ``(N,)``.  These are plain NumPy data, not
        a ``Tensor`` -- labels are not differentiable.
    """
    if logits.data.ndim != 2:
        raise ValueError(
            f"cross_entropy expects 2-D logits of shape (N, C); got shape {logits.data.shape}. "
            "Add a batch dimension (e.g. logits.reshape(1, -1) for a single sample)."
        )
    targets = np.asarray(targets).astype(np.int64).reshape(-1)
    n, c = logits.data.shape
    if targets.shape[0] != n:
        raise ValueError(
            f"cross_entropy: got {targets.shape[0]} targets for {n} logit rows; they must match."
        )
    if targets.size and (targets.min() < 0 or targets.max() >= c):
        raise ValueError(
            f"cross_entropy: target class index out of range for {c} classes "
            f"(min={int(targets.min())}, max={int(targets.max())})."
        )

    # Forward: stable log-softmax then gather the true-class log-probs.
    shifted = logits.data - logits.data.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    log_sum_exp = np.log(exp.sum(axis=1, keepdims=True))
    logp = shifted - log_sum_exp
    loss_val = -logp[np.arange(n), targets].mean()

    out = Tensor(loss_val, requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy")

    def _backward() -> None:
        probs = exp / exp.sum(axis=1, keepdims=True)
        grad = probs.copy()
        grad[np.arange(n), targets] -= 1.0
        grad /= n  # loss is the mean over the batch
        logits._accumulate(grad * out.grad)

    out._backward = _backward
    return out
