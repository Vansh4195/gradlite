"""Weight-initialization helpers.

Good initialization is not optional here: a 2-hidden-layer ReLU MLP initialized
from plain ``randn`` will stall, whereas Kaiming-uniform reliably trains.

Author: Vansh Singh
"""

from __future__ import annotations

import math

import numpy as np


def kaiming_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Kaiming/He uniform init, tuned for ReLU networks."""
    bound = math.sqrt(6.0 / fan_in)
    return rng.uniform(-bound, bound, size=(fan_in, fan_out)).astype(np.float32)


def xavier_uniform(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Xavier/Glorot uniform init, tuned for tanh/linear networks."""
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-bound, bound, size=(fan_in, fan_out)).astype(np.float32)


def zeros(*shape: int) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)
