"""Neural-network building blocks: Module, Parameter, Linear, Sequential.

``Module`` auto-discovers its parameters and submodules by scanning ``__dict__``,
so ``model.parameters()`` returns a flat list ready for an optimizer -- mirroring
the PyTorch ergonomics.

Author: Vansh Singh
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from . import init
from .tensor import Tensor


class Parameter(Tensor):
    """A ``Tensor`` that is a learnable parameter (always requires grad)."""

    def __init__(self, data) -> None:
        super().__init__(data, requires_grad=True)


class Module:
    """Base class for all network components."""

    def parameters(self) -> list[Parameter]:
        seen: set[int] = set()
        params: list[Parameter] = []
        for p in self._collect_parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        return params

    def _collect_parameters(self) -> Iterator[Parameter]:
        for value in vars(self).values():
            yield from self._collect_from(value)

    @classmethod
    def _collect_from(cls, value) -> Iterator[Parameter]:
        """Recurse into a value, yielding every ``Parameter`` it (transitively) holds.

        Handles ``Parameter``s and ``Module``s directly, and walks arbitrarily
        nested ``list``/``tuple``/``dict`` containers so that layers stashed in a
        dict or a list-of-lists are still discovered.  Without this, such a model
        would hand an *empty* parameter list to the optimizer and silently never
        learn.
        """
        if isinstance(value, Parameter):
            yield value
        elif isinstance(value, Module):
            yield from value._collect_parameters()
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from cls._collect_from(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from cls._collect_from(item)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self) -> "Module":
        self._set_mode(True)
        return self

    def eval(self) -> "Module":
        self._set_mode(False)
        return self

    def _set_mode(self, training: bool) -> None:
        self.training = training
        for value in vars(self).values():
            self._apply_mode(value, training)

    @classmethod
    def _apply_mode(cls, value, training: bool) -> None:
        if isinstance(value, Module):
            value._set_mode(training)
        elif isinstance(value, (list, tuple)):
            for item in value:
                cls._apply_mode(item, training)
        elif isinstance(value, dict):
            for item in value.values():
                cls._apply_mode(item, training)

    def forward(self, x: Tensor) -> Tensor:  # pragma: no cover - overridden
        raise NotImplementedError

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class Linear(Module):
    """Fully-connected layer: ``y = x @ W + b``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        seed: int | None = None,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        rng = np.random.default_rng(seed)
        self.weight = Parameter(init.kaiming_uniform(in_features, out_features, rng))
        self.bias = Parameter(init.zeros(out_features)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sequential(Module):
    """Chain modules; the output of one is the input to the next."""

    def __init__(self, *modules: Module) -> None:
        self.modules = list(modules)

    def forward(self, x: Tensor) -> Tensor:
        for module in self.modules:
            x = module(x)
        return x

    def __iter__(self) -> Iterator[Module]:
        return iter(self.modules)

    def __getitem__(self, index: int) -> Module:
        return self.modules[index]
