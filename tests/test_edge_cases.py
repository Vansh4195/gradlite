"""Edge-case hardening tests: deep graphs, container param discovery, dtypes,
and clear errors on malformed loss inputs.

Author: Vansh Singh
"""

from __future__ import annotations

import numpy as np
import pytest

import gradlite as gl
import gradlite.nn as nn
import gradlite.optim as optim
from gradlite import Tensor


def test_deep_graph_no_recursionerror():
    """A long op chain (e.g. an unrolled loop) must not blow the recursion limit."""
    x = Tensor(np.array([1.0]), requires_grad=True)
    y = x
    for _ in range(20000):
        y = y + 1.0
    y.sum().backward()
    assert np.allclose(x.grad, 1.0)


def test_params_discovered_in_dict():
    class Net(nn.Module):
        def __init__(self):
            self.layers = {"l1": nn.Linear(4, 4, seed=0), "l2": nn.Linear(4, 2, seed=1)}

        def forward(self, x):
            return self.layers["l2"](self.layers["l1"](x).relu())

    net = Net()
    # 2 layers x (weight + bias) = 4
    assert len(net.parameters()) == 4
    # and the optimizer actually receives them
    assert len(optim.Adam(net.parameters()).params) == 4


def test_params_discovered_in_nested_list():
    class Net(nn.Module):
        def __init__(self):
            self.blocks = [[nn.Linear(3, 3, seed=0)], [nn.Linear(3, 3, seed=1)]]

        def forward(self, x):
            return x

    assert len(Net().parameters()) == 4


def test_dict_model_actually_trains():
    """End-to-end: a dict-stored layer must learn (it silently did not before)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((64, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)

    class Net(nn.Module):
        def __init__(self):
            self.layers = {"l1": nn.Linear(4, 8, seed=1), "l2": nn.Linear(8, 2, seed=2)}

        def forward(self, x):
            return self.layers["l2"](self.layers["l1"](x).relu())

    net = Net()
    opt = optim.Adam(net.parameters(), lr=0.05)
    first = gl.F.cross_entropy(net(Tensor(X)), y).item()
    for _ in range(100):
        opt.zero_grad()
        gl.F.cross_entropy(net(Tensor(X)), y).backward()
        opt.step()
    last = gl.F.cross_entropy(net(Tensor(X)), y).item()
    assert last < first * 0.5, (first, last)


def test_train_eval_recurse_into_dict():
    class Net(nn.Module):
        def __init__(self):
            self.layers = {"l1": nn.Linear(3, 3, seed=0)}

        def forward(self, x):
            return self.layers["l1"](x)

    net = Net().train()
    assert net.layers["l1"].training is True
    net.eval()
    assert net.layers["l1"].training is False


def test_mean_numpy_int_axis():
    """mean(axis=np.int64(1)) must work, not crash trying to iterate a scalar."""
    x = np.random.default_rng(0).standard_normal((4, 5)).astype(np.float32)
    xt = Tensor(x, requires_grad=True)
    xt.mean(axis=np.int64(1)).sum().backward()
    assert np.allclose(xt.grad, 0.2)


def test_cross_entropy_rejects_1d_logits():
    with pytest.raises(ValueError, match="2-D logits"):
        gl.F.cross_entropy(Tensor(np.array([1.0, 2.0, 0.5])), np.array([1]))


def test_cross_entropy_rejects_length_mismatch():
    with pytest.raises(ValueError, match="match"):
        gl.F.cross_entropy(Tensor(np.random.randn(4, 3)), np.array([0, 1, 2]))


def test_cross_entropy_rejects_out_of_range_target():
    with pytest.raises(ValueError, match="out of range"):
        gl.F.cross_entropy(Tensor(np.random.randn(2, 3)), np.array([0, 5]))


def test_softmax_no_overflow_on_huge_logits():
    sm = gl.F.softmax(Tensor(np.array([[1000.0, 999.0, -1000.0]])))
    assert np.all(np.isfinite(sm.data))
    assert np.isclose(sm.data.sum(), 1.0)


def test_cross_entropy_no_nan_on_huge_logits():
    logits = Tensor(np.array([[1000.0, 999.0, -1000.0]]), requires_grad=True)
    loss = gl.F.cross_entropy(logits, np.array([0]))
    loss.backward()
    assert np.isfinite(loss.item())
    assert np.all(np.isfinite(logits.grad))
