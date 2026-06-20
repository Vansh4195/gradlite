"""Core autograd engine.

A ``Tensor`` wraps a NumPy ``ndarray`` and records the operations that produced
it.  Calling :meth:`Tensor.backward` on a scalar output walks the recorded graph
in reverse-topological order and accumulates gradients into every node that
requires them.  This is the same define-by-run, graph-walk approach used by
micrograd/PyTorch, scaled up from scalars to full ``ndarray`` values so that a
single BLAS ``matmul`` powers an entire linear layer.

Author: Vansh Singh
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

ArrayLike = "int | float | list | np.ndarray | Tensor"


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reduce ``grad`` so its shape matches ``shape``.

    NumPy broadcasts the *forward* pass silently; the backward pass must undo
    that broadcast by summing the gradient over every axis that was expanded.
    This is the single most error-prone part of a toy autograd engine, so every
    elementwise op routes through this one helper.
    """
    # Sum out leading axes that broadcasting prepended.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Sum out axes that were size-1 in the original operand.
    for axis, dim in enumerate(shape):
        if dim == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    """An n-dimensional array node in a reverse-mode autograd graph."""

    __slots__ = ("data", "grad", "requires_grad", "_backward", "_prev", "_op")

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _children: Iterable["Tensor"] = (),
        _op: str = "",
    ) -> None:
        if isinstance(data, Tensor):
            data = data.data
        self.data = np.asarray(data, dtype=np.float32)
        self.grad: np.ndarray | None = None
        self.requires_grad = requires_grad
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _ensure(other: ArrayLike) -> "Tensor":
        return other if isinstance(other, Tensor) else Tensor(other)

    def _accumulate(self, grad: np.ndarray) -> None:
        """Add ``grad`` into ``self.grad`` (creating it on first contribution)."""
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = grad.astype(np.float32, copy=True)
        else:
            self.grad = self.grad + grad

    # -- properties --------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def zero_grad(self) -> None:
        self.grad = None

    def item(self) -> float:
        return float(self.data.reshape(-1)[0])

    def detach(self) -> "Tensor":
        """Return a new tensor sharing data but cut out of the graph."""
        return Tensor(self.data, requires_grad=False)

    # -- elementwise ops ---------------------------------------------------

    def __add__(self, other: ArrayLike) -> "Tensor":
        other = self._ensure(other)
        out = Tensor(
            self.data + other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="+",
        )

        def _backward() -> None:
            self._accumulate(_unbroadcast(out.grad, self.shape))
            other._accumulate(_unbroadcast(out.grad, other.shape))

        out._backward = _backward
        return out

    def __mul__(self, other: ArrayLike) -> "Tensor":
        other = self._ensure(other)
        out = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="*",
        )

        def _backward() -> None:
            self._accumulate(_unbroadcast(other.data * out.grad, self.shape))
            other._accumulate(_unbroadcast(self.data * out.grad, other.shape))

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> "Tensor":
        assert isinstance(exponent, (int, float)), "only scalar powers supported"
        out = Tensor(
            self.data**exponent,
            requires_grad=self.requires_grad,
            _children=(self,),
            _op=f"**{exponent}",
        )

        def _backward() -> None:
            self._accumulate(exponent * self.data ** (exponent - 1) * out.grad)

        out._backward = _backward
        return out

    def __matmul__(self, other: ArrayLike) -> "Tensor":
        other = self._ensure(other)
        out = Tensor(
            self.data @ other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            _children=(self, other),
            _op="@",
        )

        def _backward() -> None:
            # NumPy ``@`` follows several rules at once: it broadcasts the leading
            # "batch" dimensions, and it treats a 1-D operand specially (a left
            # vector gets a leading 1, a right vector a trailing 1, both squeezed
            # back out of the result).  The backward pass must undo *all* of that,
            # otherwise the gradient comes back with the wrong rank/shape -- e.g. a
            # shared ``(K, M)`` weight in a batched matmul would get a ``(B, K, M)``
            # gradient that silently corrupts the next optimizer step.
            g = out.grad
            a, b = self.data, other.data

            a_1d, b_1d = a.ndim == 1, b.ndim == 1
            # Promote to matrices exactly the way NumPy does internally.
            a_m = a[None, :] if a_1d else a
            b_m = b[:, None] if b_1d else b
            # Reshape the upstream grad back to the shape of the *promoted* output
            # ``a_m @ b_m`` = batch_dims + (row, col), re-inserting the size-1 row
            # and/or column axes that NumPy squeezed out for 1-D operands.  The
            # batch dims are exactly ``g``'s shape minus the (kept) row/col axes;
            # building this explicitly avoids ``expand_dims`` blowing up on the
            # 0-d scalar produced by the 1-D @ 1-D case.
            kept = (0 if a_1d else 1) + (0 if b_1d else 1)
            batch = g.shape[:g.ndim - kept]
            row = (1,) if a_1d else (g.shape[-1] if b_1d else g.shape[-2],)
            col = (1,) if b_1d else (g.shape[-1],)
            g_m = g.reshape(batch + row + col)

            grad_a = g_m @ b_m.swapaxes(-1, -2)
            grad_b = a_m.swapaxes(-1, -2) @ g_m

            # Squeeze the promoted dims back out, then sum over any batch axes that
            # were broadcast so each grad matches its operand's true shape.
            if a_1d:
                grad_a = grad_a.squeeze(-2)
            if b_1d:
                grad_b = grad_b.squeeze(-1)
            self._accumulate(_unbroadcast(grad_a, self.shape))
            other._accumulate(_unbroadcast(grad_b, other.shape))

        out._backward = _backward
        return out

    # -- reductions / shape ------------------------------------------------

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        out = Tensor(
            self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="sum",
        )

        def _backward() -> None:
            grad = out.grad
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)
            self._accumulate(np.broadcast_to(grad, self.shape).copy())

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            count = self.data.size
        elif isinstance(axis, (int, np.integer)):
            count = self.data.shape[int(axis)]
        else:
            count = int(np.prod([self.data.shape[a] for a in axis]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor(
            self.data.reshape(shape),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="reshape",
        )

        def _backward() -> None:
            self._accumulate(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    def transpose(self, axes: tuple[int, ...] | None = None) -> "Tensor":
        out = Tensor(
            self.data.transpose(axes),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="T",
        )

        def _backward() -> None:
            if axes is None:
                self._accumulate(out.grad.transpose())
            else:
                inverse = np.argsort(axes)
                self._accumulate(out.grad.transpose(tuple(inverse)))

        out._backward = _backward
        return out

    # -- activations (also exposed via functional) -------------------------

    def relu(self) -> "Tensor":
        out = Tensor(
            np.maximum(self.data, 0.0),
            requires_grad=self.requires_grad,
            _children=(self,),
            _op="relu",
        )

        def _backward() -> None:
            self._accumulate((self.data > 0.0).astype(np.float32) * out.grad)

        out._backward = _backward
        return out

    def tanh(self) -> "Tensor":
        t = np.tanh(self.data)
        out = Tensor(t, requires_grad=self.requires_grad, _children=(self,), _op="tanh")

        def _backward() -> None:
            self._accumulate((1.0 - t * t) * out.grad)

        out._backward = _backward
        return out

    # -- composite / convenience ------------------------------------------

    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __sub__(self, other: ArrayLike) -> "Tensor":
        return self + (-self._ensure(other))

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return self._ensure(other) + (-self)

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        other = self._ensure(other)
        return self * other**-1

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return self._ensure(other) * self**-1

    __radd__ = __add__
    __rmul__ = __mul__

    # -- backward ----------------------------------------------------------

    def backward(self) -> None:
        """Run reverse-mode autodiff from this (scalar) tensor."""
        if self.data.size != 1:
            raise RuntimeError(
                "backward() can only be called on a scalar tensor; "
                f"got shape {self.shape}. Reduce with .sum()/.mean() first."
            )

        # Iterative (explicit-stack) post-order DFS to build the reverse-topo
        # order.  A recursive build blows Python's ~1000-frame recursion limit on
        # deep graphs (e.g. an unrolled RNN), so we never recurse here.
        topo: list[Tensor] = []
        visited: set[Tensor] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, processed = stack.pop()
            if processed:
                topo.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            # Re-push the node as "processed" so it is appended only after all of
            # its children, then push the children to be visited first.
            stack.append((node, True))
            for child in node._prev:
                if child not in visited:
                    stack.append((child, False))

        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            # Nodes that never received an upstream gradient (e.g. a constant
            # branch that does not require grad) have nothing to propagate.
            if node.grad is not None:
                node._backward()

    # -- dunders -----------------------------------------------------------

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:  # identity for graph set membership
        return self is other
