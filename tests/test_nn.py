"""nn module: parameter registration, shapes, forward pass.

Author: Vansh Singh
"""

from __future__ import annotations

import numpy as np

import gradlite.nn as nn
from gradlite import Tensor


def test_linear_shapes():
    layer = nn.Linear(4, 7, seed=0)
    x = Tensor(np.zeros((3, 4)))
    out = layer(x)
    assert out.shape == (3, 7)
    assert layer.weight.shape == (4, 7)
    assert layer.bias.shape == (7,)


def test_linear_no_bias():
    layer = nn.Linear(4, 7, bias=False, seed=0)
    assert layer.bias is None
    params = layer.parameters()
    assert len(params) == 1


def test_sequential_param_registration():
    model = nn.Sequential(
        nn.Linear(4, 8, seed=1),
        nn.ReLU(),
        nn.Linear(8, 2, seed=2),
    )
    params = model.parameters()
    # 2 weights + 2 biases
    assert len(params) == 4
    assert all(p.requires_grad for p in params)


def test_sequential_forward():
    model = nn.Sequential(nn.Linear(4, 8, seed=1), nn.ReLU(), nn.Linear(8, 3, seed=2))
    x = Tensor(np.random.default_rng(0).standard_normal((5, 4)))
    out = model(x)
    assert out.shape == (5, 3)


def test_zero_grad():
    layer = nn.Linear(4, 3, seed=0)
    x = Tensor(np.ones((2, 4)))
    out = layer(x).sum()
    out.backward()
    assert layer.weight.grad is not None
    layer.zero_grad()
    assert layer.weight.grad is None


def test_param_dedup():
    """A shared layer must not appear twice in parameters()."""
    shared = nn.Linear(4, 4, seed=0)
    model = nn.Sequential(shared, nn.ReLU(), shared)
    assert len(model.parameters()) == 2  # one weight, one bias, deduped
