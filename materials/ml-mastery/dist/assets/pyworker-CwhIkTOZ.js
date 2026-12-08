(function(){let e=`https://cdn.jsdelivr.net/pyodide/v0.26.4/full/`,t=(async()=>{let{loadPyodide:t}=await import(
/* @vite-ignore */
e+`pyodide.mjs`),n=await t({indexURL:e});await n.loadPackage(`numpy`),n.FS.writeFile(`lab.py`,`"""lab: tiny plotting helpers. In the browser they draw under the cell; elsewhere they are no-ops."""
import json
import math
import numpy as np

try:
    from js import postMessage as _post  # only exists inside the Pyodide worker
except ImportError:
    _post = None


def _clean(a):
    """numpy -> nested lists, with NaN/inf turned into None (JSON has no NaN)."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        v = float(a)
        return v if math.isfinite(v) else None
    return [_clean(x) for x in a]


def _emit(kind, **kw):
    if _post:
        _post(json.dumps({"type": "plot", "kind": kind, **kw}))


def plot(*series, labels=None, title="", xlabel="", ylabel="", logy=False, logx=False):
    """Line plot. Each series is either ys or an (xs, ys) pair.
    plot(losses)   plot(train, dev, labels=['train', 'dev'])   plot((lrs, losses), logx=True)"""
    out = []
    for s in series:
        if isinstance(s, tuple) and len(s) == 2:
            xs, ys = s
        else:
            ys = s
            xs = np.arange(len(ys))
        out.append({"x": _clean(xs), "y": _clean(ys)})
    _emit("line", series=out, labels=labels, title=title, xlabel=xlabel, ylabel=ylabel, logy=logy, logx=logx)


def scatter(x, y, c=None, title=""):
    """Scatter plot; c is an optional integer class per point (used for color)."""
    _emit("scatter", x=_clean(x), y=_clean(y), c=None if c is None else np.asarray(c).astype(int).tolist(), title=title)


def hist(*datas, bins=50, labels=None, title=""):
    """Histogram(s) of one or more arrays, drawn as overlaid density curves."""
    out = []
    for d in datas:
        d = np.asarray(d, dtype=float).ravel()
        d = d[np.isfinite(d)]
        h, edges = np.histogram(d, bins=bins, density=True)
        out.append({"x": _clean((edges[:-1] + edges[1:]) / 2), "y": _clean(h)})
    _emit("line", series=out, labels=labels, title=title, xlabel="value", ylabel="density", logy=False, logx=False)


def imshow(m, title="", xticks=None, yticks=None):
    """Heatmap of a 2D array. xticks/yticks: optional lists of labels."""
    m = np.asarray(m, dtype=float)
    assert m.ndim == 2, f"imshow needs a 2D array, got shape {m.shape}"
    _emit("heat", z=_clean(m), title=title,
          xticks=None if xticks is None else [str(t) for t in xticks],
          yticks=None if yticks is None else [str(t) for t in yticks])
`),n.FS.writeFile(`nanograd.py`,`"""nanograd: the micrograd you built in chapter 1, with numpy arrays inside instead of scalars.

Read this file. It is ~200 lines and there is no magic in it: every op computes a
forward value and registers a closure that pushes gradients back to its inputs.
PyTorch is this, plus speed and breadth.
"""
import numpy as np


def _unbroadcast(g, shape):
    """Sum g down to \`shape\`: the backward pass of broadcasting is summation."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, _prev=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._prev = _prev
        self._backward = lambda: None

    # ---- bookkeeping -------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    def item(self):
        return float(self.data)

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, data={self.data})"

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def backward(self):
        """Reverse-mode autodiff: topological order, then chain rule from the output back."""
        topo, seen, stack = [], set(), [(self, False)]
        while stack:  # iterative DFS: deep graphs would overflow Python's recursion limit
            node, done = stack.pop()
            if done:
                topo.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((p, False) for p in node._prev)
        self.grad = np.ones_like(self.data)
        for node in reversed(topo):
            node._backward()

    # ---- elementwise -------------------------------------------------
    def __add__(self, other):
        other = Tensor._wrap(other)
        out = Tensor(self.data + other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = Tensor._wrap(other)
        out = Tensor(self.data * other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant exponents"
        out = Tensor(self.data ** k, (self,))

        def _backward():
            self.grad += out.grad * k * self.data ** (k - 1)
        out._backward = _backward
        return out

    def __neg__(self): return self * -1.0
    def __sub__(self, other): return self + (-Tensor._wrap(other))
    def __truediv__(self, other): return self * Tensor._wrap(other) ** -1
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __rsub__(self, other): return Tensor._wrap(other) - self
    def __rtruediv__(self, other): return Tensor._wrap(other) / self

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,))

        def _backward():
            self.grad += out.grad * (1 - t ** 2)
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0), (self,))

        def _backward():
            self.grad += out.grad * (self.data > 0)
        out._backward = _backward
        return out

    def exp(self):
        e = np.exp(self.data)
        out = Tensor(e, (self,))

        def _backward():
            self.grad += out.grad * e
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,))

        def _backward():
            self.grad += out.grad / self.data
        out._backward = _backward
        return out

    # ---- reductions --------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.data.shape)
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    # ---- linear algebra & shape ---------------------------------------
    def __matmul__(self, other):
        other = Tensor._wrap(other)
        out = Tensor(self.data @ other.data, (self, other))

        def _backward():
            self.grad += _unbroadcast(out.grad @ np.swapaxes(other.data, -1, -2), self.data.shape)
            other.grad += _unbroadcast(np.swapaxes(self.data, -1, -2) @ out.grad, other.data.shape)
        out._backward = _backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,))

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)
        out._backward = _backward
        return out

    def transpose(self, a, b):
        out = Tensor(np.swapaxes(self.data, a, b), (self,))

        def _backward():
            self.grad += np.swapaxes(out.grad, a, b)
        out._backward = _backward
        return out

    def __getitem__(self, idx):
        """Indexing, including integer-array indexing (this is what an embedding lookup is)."""
        out = Tensor(self.data[idx], (self,))

        def _backward():
            np.add.at(self.grad, idx, out.grad)  # add.at: repeated indices must accumulate
        out._backward = _backward
        return out

    def masked_fill(self, mask, value):
        out = Tensor(np.where(mask, value, self.data), (self,))

        def _backward():
            self.grad += np.where(mask, 0.0, out.grad)
        out._backward = _backward
        return out

    # ---- fused ops (fused for numerical stability) ---------------------
    def softmax(self, axis=-1):
        z = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(z)
        s = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(s, (self,))

        def _backward():
            g = out.grad
            self.grad += s * (g - (g * s).sum(axis=axis, keepdims=True))
        out._backward = _backward
        return out


def cross_entropy(logits, targets):
    """Mean negative log-likelihood. logits: (..., C) Tensor, targets: integer array of shape (...)."""
    C = logits.data.shape[-1]
    z = logits.data.reshape(-1, C)
    t = np.asarray(targets).reshape(-1)
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(t)
    out = Tensor(-logp[np.arange(n), t].mean(), (logits,))

    def _backward():
        d = np.exp(logp)
        d[np.arange(n), t] -= 1
        logits.grad += out.grad * (d / n).reshape(logits.data.shape)
    out._backward = _backward
    return out


def randn(*shape, scale=1.0):
    return Tensor(np.random.randn(*shape) * scale)


def zeros(*shape):
    return Tensor(np.zeros(shape))


def ones(*shape):
    return Tensor(np.ones(shape))


class SGD:
    def __init__(self, params, lr=0.1):
        self.params, self.lr = list(params), lr

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self):
        for p in self.params:
            p.data -= self.lr * p.grad


class AdamW(SGD):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr)
        self.b1, self.b2 = betas
        self.eps, self.wd, self.t = eps, weight_decay, 0
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            m[:] = self.b1 * m + (1 - self.b1) * p.grad
            v[:] = self.b2 * v + (1 - self.b2) * p.grad ** 2
            mhat = m / (1 - self.b1 ** self.t)
            vhat = v / (1 - self.b2 ** self.t)
            if self.wd and p.data.ndim >= 2:  # decay matrices only, not biases/gains
                p.data -= self.lr * self.wd * p.data
            p.data -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


if __name__ == "__main__":
    # self-check: every op against a numerical gradient
    np.random.seed(0)

    def check(f, *shapes):
        xs = [randn(*s) for s in shapes]
        f(*xs).backward()
        for x in xs:
            num = np.zeros_like(x.data)
            for i in np.ndindex(*x.data.shape):
                old = x.data[i]
                x.data[i] = old + 1e-5; hi = f(*xs).item()
                x.data[i] = old - 1e-5; lo = f(*xs).item()
                x.data[i] = old
                num[i] = (hi - lo) / 2e-5
            assert np.allclose(num, x.grad, atol=1e-6), (num, x.grad)

    m = np.tril(np.ones((3, 3))) == 0
    idx = np.array([[0, 2], [2, 2]])
    check(lambda a, b: ((a + b) * a - b / (a * a + 1.0)).sum(), (3, 4), (4,))
    check(lambda a, b: (a @ b).tanh().sum(), (2, 3, 4), (4, 5))
    check(lambda a, b: (a @ b).relu().mean(), (2, 3, 4), (2, 4, 3))
    check(lambda a: (a.exp() + (a * a + 1.0).log() + a ** 3).mean(axis=1).sum(), (3, 4))
    check(lambda a: (a.reshape(2, 6).transpose(0, 1)[idx] * np.arange(2.0)).sum(), (3, 4))
    check(lambda a: (a.masked_fill(m, -1e9).softmax() * np.arange(9.0).reshape(3, 3)).sum(), (2, 3, 3))
    check(lambda a: cross_entropy(a, np.array([[0, 1, 2], [3, 3, 0]])), (2, 3, 4))
    check(lambda a: (a.sum(axis=0, keepdims=True) * a).sum(), (3, 4))
    print("nanograd ok")
`),n.FS.writeFile(`names.txt`,await(await fetch(`/names.txt`)).text());let r=e=>postMessage({type:`out`,text:e+`
`});return n.setStdout({batched:r}),n.setStderr({batched:r}),n.runPython(`"""Runs one cell: setup, then the learner's code, then the tests, each in the same fresh namespace."""
import linecache
import sys
import traceback

sys.path.insert(0, ".")


def _tb():
    et, ev, tb = sys.exc_info()
    if tb.tb_next:  # drop the driver's own frame
        tb = tb.tb_next
    return "".join(traceback.format_exception(et, ev, tb))


def _run(setup, code, tests):
    g = {"__name__": "__main__"}
    for name, src in (("<setup>", setup), ("<cell>", code)):
        linecache.cache[name] = (len(src), None, src.splitlines(True), name)  # so tracebacks show source lines
        try:
            exec(compile(src, name, "exec"), g)
        except BaseException:
            return ["error", _tb()]
    if not tests.strip():
        return ["ok", ""]
    linecache.cache["<tests>"] = (len(tests), None, tests.splitlines(True), "<tests>")
    try:
        exec(compile(tests, "<tests>", "exec"), g)
    except AssertionError as e:
        return ["fail", str(e) or _tb()]
    except BaseException:
        return ["fail", _tb()]
    return ["pass", ""]
`),postMessage({type:`ready`}),n})();onmessage=async e=>{try{let[n,r]=(await t).globals.get(`_run`)(e.data.setup,e.data.code,e.data.tests).toJs();postMessage({type:`done`,status:n,msg:r})}catch(e){postMessage({type:`done`,status:`error`,msg:`Python runtime failed to load or crashed (it is fetched from a CDN on first use, so check your connection).\n${e}`})}}})();