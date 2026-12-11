import math
import random
from contextlib import contextmanager
from typing import Iterable, List, Sequence, Set, Tuple

_NO_GRAD = False


@contextmanager
def no_grad():
    global _NO_GRAD
    prev = _NO_GRAD
    _NO_GRAD = True
    try:
        yield
    finally:
        _NO_GRAD = prev


class Value:
    def __init__(
        self,
        data: float,
        _children: Tuple["Value", ...] = (),
        _op: str = "",
        requires_grad: bool = True,
    ):
        self.data = float(data)
        self.grad = 0.0
        self.requires_grad = bool(requires_grad)
        self._backward = lambda: None
        self._prev: Set["Value"] = set(_children) if (self.requires_grad and not _NO_GRAD) else set()
        self._op = _op

    def _wrap(self, other: object) -> "Value":
        return other if isinstance(other, Value) else Value(float(other), requires_grad=self.requires_grad)

    def __add__(self, other: object) -> "Value":
        o = self._wrap(other)
        req = self.requires_grad or o.requires_grad
        out = Value(self.data + o.data, (self, o), "+", requires_grad=req)

        def _backward() -> None:
            if not _NO_GRAD:
                if self.requires_grad:
                    self.grad += out.grad
                if o.requires_grad:
                    o.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: object) -> "Value":
        return self._wrap(other) + self

    def __neg__(self) -> "Value":
        out = Value(-self.data, (self,), "neg", requires_grad=self.requires_grad)

        def _backward() -> None:
            if not _NO_GRAD and self.requires_grad:
                self.grad += -out.grad

        out._backward = _backward
        return out

    def __sub__(self, other: object) -> "Value":
        o = self._wrap(other)
        req = self.requires_grad or o.requires_grad
        out = Value(self.data - o.data, (self, o), "-", requires_grad=req)

        def _backward() -> None:
            if not _NO_GRAD:
                if self.requires_grad:
                    self.grad += out.grad
                if o.requires_grad:
                    o.grad -= out.grad

        out._backward = _backward
        return out

    def __rsub__(self, other: object) -> "Value":
        return self._wrap(other) - self

    def __mul__(self, other: object) -> "Value":
        o = self._wrap(other)
        req = self.requires_grad or o.requires_grad
        out = Value(self.data * o.data, (self, o), "*", requires_grad=req)

        def _backward() -> None:
            if not _NO_GRAD:
                if self.requires_grad:
                    self.grad += o.data * out.grad
                if o.requires_grad:
                    o.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: object) -> "Value":
        return self._wrap(other) * self

    def __truediv__(self, other: object) -> "Value":
        o = self._wrap(other)
        if o.data == 0.0:
            raise ZeroDivisionError("Value division by zero")
        req = self.requires_grad or o.requires_grad
        out = Value(self.data / o.data, (self, o), "/", requires_grad=req)

        def _backward() -> None:
            if not _NO_GRAD:
                if self.requires_grad:
                    self.grad += (1.0 / o.data) * out.grad
                if o.requires_grad:
                    o.grad += (-self.data / (o.data * o.data)) * out.grad

        out._backward = _backward
        return out

    def __rtruediv__(self, other: object) -> "Value":
        return self._wrap(other) / self

    def tanh(self) -> "Value":
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh", requires_grad=self.requires_grad)

        def _backward() -> None:
            if not _NO_GRAD and self.requires_grad:
                self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> "Value":
        e = math.exp(self.data)
        out = Value(e, (self,), "exp", requires_grad=self.requires_grad)

        def _backward() -> None:
            if not _NO_GRAD and self.requires_grad:
                self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self) -> "Value":
        if self.data <= 0.0:
            raise ValueError("log requires positive input")
        out = Value(math.log(self.data), (self,), "log", requires_grad=self.requires_grad)

        def _backward() -> None:
            if not _NO_GRAD and self.requires_grad:
                self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> "Value":
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "relu", requires_grad=self.requires_grad)

        def _backward() -> None:
            if not _NO_GRAD and self.requires_grad:
                self.grad += (1.0 if self.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        topo: List["Value"] = []
        visited: Set["Value"] = set()

        def build_topo(v: "Value") -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


def tanh(v: Value) -> Value:
    return v.tanh()


def exp(v: Value) -> Value:
    return v.exp()


def log(v: Value) -> Value:
    return v.log()


def relu(v: Value) -> Value:
    return v.relu()


class Neuron:
    def __init__(self, nin: int, rng: random.Random, nonlin: bool = True):
        self.w = [Value(rng.uniform(-1.0, 1.0)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: Sequence[Value]) -> Value:
        if len(x) != len(self.w):
            raise ValueError("Neuron input size does not match weight count")
        act = self.b
        for wi, xi in zip(self.w, x):
            act = act + wi * xi
        return act.tanh() if self.nonlin else act

    def parameters(self) -> List[Value]:
        return list(self.w) + [self.b]


class Layer:
    def __init__(self, nin: int, nout: int, rng: random.Random, nonlin: bool = True):
        self.neurons = [Neuron(nin, rng, nonlin=nonlin) for _ in range(nout)]

    def __call__(self, x: Sequence[Value]) -> List[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> List[Value]:
        params: List[Value] = []
        for n in self.neurons:
            params.extend(n.parameters())
        return params


class MLP:
    def __init__(self, nin: int, nouts: Sequence[int], seed: int = 42):
        if not nouts:
            raise ValueError("MLP nouts must not be empty")
        rng = random.Random(seed)
        dims = [nin] + list(nouts)
        self.layers = [
            Layer(dims[i], dims[i + 1], rng, nonlin=(i != len(nouts) - 1))
            for i in range(len(nouts))
        ]

    def __call__(self, x: Sequence[Value]) -> List[Value]:
        out: List[Value] = list(x)
        for layer in self.layers:
            out = layer(out)
        return out

    def parameters(self) -> List[Value]:
        params: List[Value] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params


class MSELoss:
    def __call__(self, preds: Sequence[Value], targets: Sequence[Value]) -> Value:
        if not preds or len(preds) != len(targets):
            raise ValueError("MSELoss requires non-empty preds and targets of equal size")
        total = Value(0.0)
        for p, t in zip(preds, targets):
            diff = p - t
            total = total + diff * diff
        return total / Value(float(len(preds)))


class SGD:
    def __init__(self, params: Iterable[Value], lr: float = 0.01):
        self.params = list(params)
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = 0.0

    def step(self) -> None:
        with no_grad():
            for p in self.params:
                if p.requires_grad:
                    p.data -= self.lr * p.grad