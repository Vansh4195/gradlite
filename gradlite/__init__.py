"""gradlite -- a tiny from-scratch deep-learning framework with reverse-mode autograd.

Pure Python + NumPy.  See ``examples/mnist_mlp.py`` for a full training run that
reaches >95% test accuracy on MNIST.

Author: Vansh Singh
License: MIT
"""

from __future__ import annotations

from . import functional as F
from . import init, nn, optim, utils
from .tensor import Tensor

__all__ = ["Tensor", "F", "nn", "optim", "utils", "init"]
__version__ = "0.1.0"
