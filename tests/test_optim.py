"""Optimizer correctness on a convex quadratic, independent of the network.

We minimize f(p) = ||A p - y||^2.  Both SGD and Adam must drive this near zero.

Author: Vansh Singh
"""

from __future__ import annotations

import numpy as np

import gradlite.optim as optim
from gradlite import Tensor


def _make_problem(seed: int):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((6, 4)).astype(np.float32)
    p_true = rng.standard_normal((4, 1)).astype(np.float32)
    y = A @ p_true
    return A, y, p_true


def _loss(A, p, y):
    resid = Tensor(A) @ p - Tensor(y)
    return (resid * resid).sum()


def test_sgd_momentum_converges():
    A, y, p_true = _make_problem(0)
    p = Tensor(np.zeros((4, 1)), requires_grad=True)
    opt = optim.SGD([p], lr=0.02, momentum=0.9)
    for _ in range(500):
        opt.zero_grad()
        _loss(A, p, y).backward()
        opt.step()
    final = _loss(A, p, y).item()
    assert final < 1e-3, final
    assert np.allclose(p.data, p_true, atol=1e-2)


def test_adam_converges():
    A, y, p_true = _make_problem(1)
    p = Tensor(np.zeros((4, 1)), requires_grad=True)
    opt = optim.Adam([p], lr=0.1)
    for _ in range(500):
        opt.zero_grad()
        _loss(A, p, y).backward()
        opt.step()
    final = _loss(A, p, y).item()
    assert final < 1e-3, final


def test_sgd_plain_converges():
    A, y, p_true = _make_problem(2)
    p = Tensor(np.zeros((4, 1)), requires_grad=True)
    opt = optim.SGD([p], lr=0.02)
    for _ in range(800):
        opt.zero_grad()
        _loss(A, p, y).backward()
        opt.step()
    assert _loss(A, p, y).item() < 1e-2
