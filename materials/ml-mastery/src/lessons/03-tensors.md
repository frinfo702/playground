# Tensors and matrix gradients
> The same backprop, done to whole arrays at once. The shapes will tell you the answer, if you learn to listen to them.

:::lib id=numgrad
import numpy as np

def numerical_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        old = x[i]
        x[i] = old + h; fp = f()
        x[i] = old - h; fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g
:::

:::lib id=ce
import numpy as np

def softmax_cross_entropy(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logp[np.arange(n), y].mean()
    dlogits = np.exp(logp)
    dlogits[np.arange(n), y] -= 1
    return loss, dlogits / n
:::

## Why arrays

Your scalar engine made one Python object per number. A real network does the same arithmetic, but organized into arrays, so that a whole layer for a whole batch of examples is a single matrix multiplication executed by optimized code:

```python
h = np.tanh(X @ W + b)     # X: (N, D) batch of inputs   W: (D, H)   b: (H,)   h: (N, H)
```

Nothing conceptual changes. Backprop is still the chain rule with local derivatives. What changes is that you must now get the *bookkeeping of shapes* right, and that is where most real bugs live. So this chapter is about two skills: reading shapes, and deriving the backward pass of array operations.

## Broadcasting: the rule

When NumPy (or PyTorch) combines two arrays of different shapes, it:

1. lines the shapes up **from the right**
2. treats a missing dimension as size 1
3. requires each pair of dimensions to be **equal, or one of them to be 1**; size-1 dimensions are stretched (copied) to match

```
(4, 3) + (3,)   ->  (4, 3) + (1, 3)  ->  (4, 3)     the vector is added to every row
(4, 3) + (4, 1) ->  (4, 3)                           the column is added to every column
```

:::predict id=bc1
`A` has shape `(4, 3)` and `v` has shape `(4,)`. What does `A + v` do?
- [ ] Adds `v` to every column, giving `(4, 3)`
- [ ] Adds `v` to every row, giving `(4, 3)`
- [x] Raises an error
- [ ] Gives shape `(4, 4, 3)`
---
Line up from the right: `(4, 3)` against `(4,)` compares 3 with 4. They are not equal and neither is 1, so it is an error. To add `v` down the columns you must make it a column: `v[:, None]` or `v.reshape(4, 1)`. An error is the *good* outcome. The dangerous case is the next one.
:::

:::predict id=bc2
`N` is a `(27, 27)` matrix of counts. You want each **row** to sum to 1, so you write `P = N / N.sum(axis=1)`. What happens?
- [ ] It works: every row of `P` sums to 1
- [ ] It raises a shape error
- [x] It runs without error, but normalizes the wrong way: rows of `P` do not sum to 1
- [ ] Every entry of `P` becomes the same value
---
`N.sum(axis=1)` has shape `(27,)`. Broadcasting aligns it from the right, so it is treated as a **row** `(1, 27)`: entry `P[i, j]` is divided by the sum of row `j`, not row `i`. Because the matrix is square, nothing complains. The fix is `N.sum(axis=1, keepdims=True)`, shape `(27, 1)`, a column. This is the bug Karpathy singles out in his bigram lecture, and the lesson generalizes: **after any reduction that feeds a broadcast, check the shape, and prefer `keepdims=True`.**
:::

## A tool before anything else: the gradient checker

You are about to write backward passes for array operations. You need a way to know whether they are right. Generalize `deriv` from chapter 1 to arrays: nudge each entry in turn.

:::code id=gradcheck title="Numerical gradient for arrays"
Write `numerical_grad(f, x, h=1e-5)`.

- `x` is a NumPy float array of any shape.
- `f` is a function of **no arguments** that returns a scalar; it reads `x` (a closure). You measure how `f()` changes as you modify entries of `x` **in place**.
- Return an array of the same shape as `x` whose entry `i` is the central-difference derivative of `f` with respect to `x[i]`.
- Restore every entry: `x` must be unchanged when you return.

`np.ndindex(*x.shape)` iterates over all index tuples of an array of any dimension.
--- starter
import numpy as np

def numerical_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    ...
    return g


x = np.array([[1.0, 2.0], [3.0, 4.0]])
print(numerical_grad(lambda: (x**2).sum(), x))   # should be 2x
--- tests
import numpy as np
_x = np.random.RandomState(0).randn(3, 4)
_x0 = _x.copy()
_g = numerical_grad(lambda: (_x**2).sum(), _x)
assert _g is not None and _g.shape == (3, 4), "should return an array with the same shape as x"
assert np.array_equal(_x, _x0), "x was modified: after measuring each entry you must restore its original value exactly (save `old = x[i]` and assign it back; do not rely on `x[i] += h; x[i] -= 2*h; x[i] += h`, which accumulates floating-point error)"
assert np.allclose(_g, 2 * _x0, atol=1e-7), f"gradient of sum(x^2) should be 2x. Max error: {abs(_g - 2*_x0).max():.2e}"
_v = np.random.RandomState(1).randn(5)
_g = numerical_grad(lambda: np.sin(_v).prod(), _v)
_want = np.array([np.cos(_v[i]) * np.prod(np.delete(np.sin(_v), i)) for i in range(5)])
assert np.allclose(_g, _want, atol=1e-7), "wrong gradient on a 1-D input"
_t = np.ones((2, 2, 2))
assert np.allclose(numerical_grad(lambda: (3 * _t).sum(), _t), 3), "should work for arrays of any dimension (use np.ndindex)"
--- solution
import numpy as np

def numerical_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        old = x[i]
        x[i] = old + h
        fp = f()
        x[i] = old - h
        fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g
--- hint
Loop `for i in np.ndindex(*x.shape):`. Inside, `i` is an index tuple, so `x[i]` reads and writes one entry.
--- hint
For each entry: save `old = x[i]`; set `x[i] = old + h` and call `f()`; set `x[i] = old - h` and call `f()`; set `x[i] = old`; store `(fp - fm) / (2 * h)`.
--- debrief
This function is slow (two forward passes per entry) and that is fine: its job is to be obviously correct. Rules of thumb for using it: check in float64, on tiny shapes (a 3×4 weight matrix is as good as a 300×400 one), and expect agreement to about 1e-7 or better. Agreement to only 1e-2 or 1e-3 is not "close enough": it almost always means one term of the gradient is missing.
:::

## The backward pass of a linear layer

The central operation of deep learning is `Y = X @ W + b`. Given `dY` (the gradient of the loss with respect to `Y`, same shape as `Y`), we need `dX`, `dW` and `db`.

You can derive it the honest way, once. Take the smallest case, write out one entry: `Y[n, m] = Σ_d X[n, d] * W[d, m] + b[m]`. The weight `W[d, m]` appears in `Y[n, m]` for every example `n`, multiplied by `X[n, d]`. So, summing its contributions (gradients accumulate!):

```
dW[d, m] = Σ_n X[n, d] * dY[n, m]          which is exactly   dW = X.T @ dY
```

Do that once on paper for `dX`. After that, use the trick that experienced people use.

**The shape trick.** `dW` must have the same shape as `W`: `(D, M)`. The gradient of a product involves the *other* factor (`X`, shape `(N, D)`) and the incoming gradient (`dY`, shape `(N, M)`). There is exactly one way to matrix-multiply those two into a `(D, M)` result: `X.T @ dY`. The shapes force the answer.

For the bias: `b` of shape `(M,)` was broadcast, copied to every one of the `N` rows. A value that is used `N` times receives `N` gradients, and they add. So **the backward pass of a broadcast is a sum** over the broadcast dimension.

:::code id=linear title="Backward through a linear layer"
Write `linear_backward(dY, X, W, b)` for the forward pass `Y = X @ W + b`, returning `(dX, dW, db)`.

Shapes: `X (N, D)`, `W (D, M)`, `b (M,)`, `Y` and `dY (N, M)`. Each gradient has the shape of the thing it is the gradient of.
--- setup
#use: numgrad
--- starter
import numpy as np

def linear_backward(dY, X, W, b):
    dX = ...
    dW = ...
    db = ...
    return dX, dW, db


# check yourself against the numerical gradient (numerical_grad is preloaded)
rng = np.random.RandomState(0)
X, W, b = rng.randn(5, 3), rng.randn(3, 4), rng.randn(4)
T = rng.randn(5, 4)
loss = lambda: ((X @ W + b) * T).sum()   # for this loss, dY is simply T
dX, dW, db = linear_backward(T, X, W, b)
for name, analytic, arr in [("dX", dX, X), ("dW", dW, W), ("db", db, b)]:
    print(name, "max error:", abs(analytic - numerical_grad(loss, arr)).max())
--- tests
import numpy as np
_r = np.random.RandomState(3)
_X, _W, _b, _T = _r.randn(6, 3), _r.randn(3, 4), _r.randn(4), _r.randn(6, 4)
_f = lambda: (np.tanh(_X @ _W + _b) * _T).sum()
_dY = (1 - np.tanh(_X @ _W + _b)**2) * _T
_out = linear_backward(_dY, _X, _W, _b)
assert isinstance(_out, tuple) and len(_out) == 3, "return a tuple (dX, dW, db)"
_dX, _dW, _db = _out
for _n, _g, _a in [("dX", _dX, _X), ("dW", _dW, _W), ("db", _db, _b)]:
    assert hasattr(_g, "shape") and _g.shape == _a.shape, f"{_n} must have the shape of the array it is the gradient of, {_a.shape}; got {getattr(_g, 'shape', type(_g).__name__)}"
    _e = abs(_g - numerical_grad(_f, _a)).max()
    assert _e < 1e-6, f"{_n} disagrees with the numerical gradient (max error {_e:.2e})"
--- solution
import numpy as np

def linear_backward(dY, X, W, b):
    dX = dY @ W.T
    dW = X.T @ dY
    db = dY.sum(axis=0)
    return dX, dW, db
--- hint
`dW` has shape `(D, M)`. You have `X` with shape `(N, D)` and `dY` with shape `(N, M)`. Which product, with which transpose, gives `(D, M)`?
--- hint
`dX` has shape `(N, D)`; build it from `dY (N, M)` and `W (D, M)`.
--- hint
`b` was broadcast across the `N` rows of the batch, so its gradient is the sum of `dY` over that axis: `dY.sum(axis=0)`.
--- debrief
Three lines: `dX = dY @ W.T`, `dW = X.T @ dY`, `db = dY.sum(0)`. You will type them so often that they become reflex. Two ideas to keep: (1) **the gradient has the shape of the variable**, and that constraint usually determines the formula; (2) **broadcast forward ⇒ sum backward** (and, symmetrically, sum forward ⇒ broadcast backward).
:::

## Softmax and cross-entropy

A classifier outputs one number per class, the **logits**. To turn logits into a probability distribution we exponentiate (making everything positive) and normalize (making it sum to 1). That is **softmax**:

```
p_i = exp(z_i) / Σ_j exp(z_j)
```

The loss for one example whose correct class is `y` is the **negative log-likelihood**: `-log p_y`. If the model gives the correct class probability 1, the loss is 0. If it gives it a small probability, the loss is large. Averaged over a batch, this is the **cross-entropy loss**, the loss used by essentially every classifier and every language model.

Two facts about it are worth more than the formula.

**Fact 1: it must be computed carefully.** `exp(1000)` overflows to `inf`, and `inf / inf` is `nan`. Softmax does not change if you subtract a constant from all logits (the constant cancels in the ratio), so subtract the row maximum first: the largest exponent becomes `exp(0) = 1` and nothing can overflow. Then compute log-probabilities directly as `z - log(Σ exp(z))` rather than taking `log` of a probability that may have underflowed to 0.

**Fact 2: its gradient is beautiful.** Predict it.

:::predict id=cegrad
For a single example, the model outputs probabilities `p = [0.7, 0.2, 0.1]` and the correct class is index 1. What is the gradient of the loss `-log p[1]` with respect to the three **logits**?
- [ ] `[0, -5, 0]`
- [ ] `[0.7, 0.2, 0.1]`
- [x] `[0.7, -0.8, 0.1]`
- [ ] `[-0.7, 0.8, -0.1]`
---
The gradient with respect to the logits is `p - onehot(y)`: the probabilities, with 1 subtracted at the correct class. Read it as a force on each logit. The correct class has gradient `-0.8`: gradient descent will push its logit **up**, with strength proportional to how far its probability is from 1. Every wrong class gets pushed **down** in proportion to the probability the model wrongly gave it. The entries sum to zero: probability mass is only moved around. When the model is confidently right, `p ≈ onehot(y)` and the gradient vanishes. (`[0, -5, 0]` is the gradient with respect to the *probabilities*, `-1/p_y`; the softmax's own backward pass turns it into the simple form.)
:::

:::code id=softmax title="Stable softmax cross-entropy, with its gradient"
Write `softmax_cross_entropy(logits, y)`:

- `logits`: `(N, C)` float array. `y`: `(N,)` integer array of correct classes.
- Return `(loss, dlogits)`: the **mean** negative log-likelihood over the batch, and its gradient with respect to `logits` (shape `(N, C)`).
- It must be numerically stable: logits of ±1000 must not produce `nan` or `inf`.

To pick out the log-probability of the correct class in every row: `logp[np.arange(N), y]`.
--- setup
#use: numgrad
--- starter
import numpy as np

def softmax_cross_entropy(logits, y):
    ...
    return loss, dlogits


logits = np.array([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]])
y = np.array([0, 2])
loss, dlogits = softmax_cross_entropy(logits, y)
print(loss)       # for all-zero logits over 3 classes, the loss of that row is log(3) = 1.0986
print(dlogits)
--- tests
import numpy as np
_out = softmax_cross_entropy(np.zeros((5, 10)), np.arange(5))
assert isinstance(_out, tuple) and len(_out) == 2, "return a tuple (loss, dlogits)"
assert abs(_out[0] - np.log(10)) < 1e-9, f"all-zero logits over 10 classes means a uniform prediction, so the loss must be log(10) = 2.3026; got {_out[0]}"
_r = np.random.RandomState(0)
_L, _y = _r.randn(6, 5) * 2, _r.randint(0, 5, 6)
_loss, _d = softmax_cross_entropy(_L, _y)
_p = np.exp(_L) / np.exp(_L).sum(1, keepdims=True)
assert abs(_loss - (-np.log(_p[np.arange(6), _y]).mean())) < 1e-9, "loss value is wrong: it should be the MEAN over the batch of -log(probability of the correct class)"
assert _d.shape == (6, 5), f"dlogits must have the shape of logits, (6, 5); got {_d.shape}"
_e = abs(_d - numerical_grad(lambda: softmax_cross_entropy(_L, _y)[0], _L)).max()
assert _e < 1e-6, f"dlogits disagrees with the numerical gradient (max error {_e:.2e}). It should be (p - onehot(y)) / N. Did you divide by N for the mean?"
_big = np.array([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0]])
_lb, _db = softmax_cross_entropy(_big, np.array([0, 0]))
assert np.isfinite(_lb) and np.all(np.isfinite(_db)), f"logits of ±1000 gave loss={_lb}: not numerically stable. Subtract the row max before exponentiating, and compute log-probabilities as z - log(sum(exp(z)))."
assert abs(_lb - 1000.0) < 1e-6, f"for those extreme logits the loss should be 1000.0 (row 0 is right with p≈1: loss 0; row 1 is wrong by a margin of 2000: loss 2000), got {_lb}"
assert np.array_equal(_L, _r.__class__(0).randn(6, 5) * 2), "do not modify the `logits` array in place"
--- solution
import numpy as np

def softmax_cross_entropy(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logp[np.arange(n), y].mean()
    dlogits = np.exp(logp)
    dlogits[np.arange(n), y] -= 1
    dlogits /= n
    return loss, dlogits
--- hint
Stability: `z = logits - logits.max(axis=1, keepdims=True)`, then `logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))`. Note `keepdims=True` both times.
--- hint
Loss: `-logp[np.arange(N), y].mean()`.
--- hint
Gradient: start from the probabilities `np.exp(logp)`, subtract 1 at the positions `[np.arange(N), y]`, and divide everything by `N` because the loss is a mean over `N` examples.
--- debrief
This function is `F.cross_entropy` in PyTorch. Three things to carry with you. (1) The gradient `(p - y) / N` is why softmax and cross-entropy are always fused into one op: separately, each has an awkward and unstable derivative; together, a subtraction. (2) The loss for a uniform prediction over `C` classes is `log(C)`. You will use that number constantly as a sanity check. (3) The `/ N` matters: forget it and your effective learning rate silently scales with batch size.
:::

## Put it together: a network with no autograd

Now train a two-layer network on a problem a linear model cannot solve: three interleaved spirals. You write the entire backward pass by hand, by walking the forward pass in reverse, one line at a time.

The forward pass:

```python
h      = np.tanh(X @ W1 + b1)       # (N, H)
logits = h @ W2 + b2                # (N, C)
loss, dlogits = softmax_cross_entropy(logits, y)
```

The backward pass visits the same lines bottom to top. You have every piece: `softmax_cross_entropy` gives you `dlogits`; a linear layer you just did; and `tanh` is elementwise with local derivative `1 - h²`.

:::code id=spiral title="Train an MLP by hand"
`softmax_cross_entropy` and `numerical_grad` are preloaded. Complete `loss_and_grads`. The training loop below it is given.
--- setup
#use: numgrad
#use: ce
--- starter
import numpy as np
import lab

def spiral(n=100, classes=3, seed=0):
    rng = np.random.RandomState(seed)
    X = np.zeros((n * classes, 2)); y = np.zeros(n * classes, dtype=int)
    for k in range(classes):
        r = np.linspace(0.0, 1.0, n)
        t = np.linspace(k * 4, (k + 1) * 4, n) + rng.randn(n) * 0.2
        X[k * n:(k + 1) * n] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[k * n:(k + 1) * n] = k
    return X, y


def loss_and_grads(p, X, y):
    """p is a dict with W1 (D, H), b1 (H,), W2 (H, C), b2 (C,). Returns (loss, grads) where
    grads is a dict with the same keys and shapes."""
    # forward
    h = np.tanh(X @ p["W1"] + p["b1"])
    logits = h @ p["W2"] + p["b2"]
    loss, dlogits = softmax_cross_entropy(logits, y)
    # backward: your code
    grads = {"W1": ..., "b1": ..., "W2": ..., "b2": ...}
    return loss, grads


X, y = spiral()
lab.scatter(X[:, 0], X[:, 1], c=y, title="the data")

rng = np.random.RandomState(1)
H = 64
p = {"W1": rng.randn(2, H), "b1": np.zeros(H), "W2": rng.randn(H, 3) * 0.1, "b2": np.zeros(3)}
losses = []
for step in range(3000):
    loss, grads = loss_and_grads(p, X, y)
    for k in p:
        p[k] -= 1.0 * grads[k]
    losses.append(loss)

pred = (np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]).argmax(axis=1)
acc = (pred == y).mean()
print(f"first loss {losses[0]:.4f} (log 3 = {np.log(3):.4f})   final loss {losses[-1]:.4f}   accuracy {acc:.3f}")
lab.plot(losses, title="loss", xlabel="step")
--- tests
import numpy as np
_r = np.random.RandomState(5)
_p = {"W1": _r.randn(2, 4), "b1": _r.randn(4) * 0.1, "W2": _r.randn(4, 3), "b2": _r.randn(3) * 0.1}
_X, _y = _r.randn(7, 2), _r.randint(0, 3, 7)
_loss, _g = loss_and_grads(_p, _X, _y)
for _k in ["W2", "b2", "W1", "b1"]:
    assert hasattr(_g[_k], "shape") and _g[_k].shape == _p[_k].shape, f"grads['{_k}'] must have shape {_p[_k].shape}, got {getattr(_g[_k], 'shape', _g[_k])}"
    _e = abs(_g[_k] - numerical_grad(lambda: loss_and_grads(_p, _X, _y)[0], _p[_k])).max()
    assert _e < 1e-6, f"grads['{_k}'] disagrees with the numerical gradient (max error {_e:.2e}). " + ("The second layer is a plain linear layer: use h as its input." if _k in ("W2", "b2") else "For the first layer you need the gradient at the tanh's input: dh = dlogits @ W2.T, then multiply by the local derivative (1 - h**2).")
assert acc > 0.95, f"gradients are correct, but the trained accuracy is only {acc:.3f}; expected > 0.95. Did you change the training loop?"
--- solution
import numpy as np
import lab

def spiral(n=100, classes=3, seed=0):
    rng = np.random.RandomState(seed)
    X = np.zeros((n * classes, 2)); y = np.zeros(n * classes, dtype=int)
    for k in range(classes):
        r = np.linspace(0.0, 1.0, n)
        t = np.linspace(k * 4, (k + 1) * 4, n) + rng.randn(n) * 0.2
        X[k * n:(k + 1) * n] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[k * n:(k + 1) * n] = k
    return X, y


def loss_and_grads(p, X, y):
    h = np.tanh(X @ p["W1"] + p["b1"])
    logits = h @ p["W2"] + p["b2"]
    loss, dlogits = softmax_cross_entropy(logits, y)
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ p["W2"].T
    dz = dh * (1 - h**2)
    dW1 = X.T @ dz
    db1 = dz.sum(axis=0)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


X, y = spiral()
rng = np.random.RandomState(1)
H = 64
p = {"W1": rng.randn(2, H), "b1": np.zeros(H), "W2": rng.randn(H, 3) * 0.1, "b2": np.zeros(3)}
losses = []
for step in range(3000):
    loss, grads = loss_and_grads(p, X, y)
    for k in p:
        p[k] -= 1.0 * grads[k]
    losses.append(loss)

pred = (np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]).argmax(axis=1)
acc = (pred == y).mean()
--- hint
Work backward from `dlogits`. The last layer is `logits = h @ W2 + b2`, a linear layer whose input is `h`: `dW2 = h.T @ dlogits`, `db2 = dlogits.sum(axis=0)`, and the gradient flowing into `h` is `dh = dlogits @ W2.T`.
--- hint
`h = tanh(z)` where `z = X @ W1 + b1`. Elementwise, so `dz = dh * (1 - h**2)`.
--- hint
`z = X @ W1 + b1` is again a linear layer, with input `X` and incoming gradient `dz`: `dW1 = X.T @ dz`, `db1 = dz.sum(axis=0)`.
--- debrief
Six lines of backward for three lines of forward, each one the mirror image of a forward line, in reverse order. That mirror structure is all an autograd engine automates. Look also at the first loss it printed: very close to `log 3 = 1.0986`. With small output weights the network starts out predicting roughly uniform probabilities, so the loss *must* start near `log(number of classes)`. If it had started at 5.0, that would have told you something was wrong before a single step of training. This check gets its own section in chapter 6.
:::

:::reflect id=shapes
Without looking back: for `Y = X @ W + b`, write down `dW`, `dX`, `db` in terms of `dY`, and for each one explain, using shapes or the "used many times, so gradients add" argument, why it could not be anything else.
---
`dW = X.T @ dY`: `dW` must be `(D, M)`, and the only way to combine `X (N, D)` and `dY (N, M)` into that shape is `X.T @ dY`. Intuitively `W[d, m]` connects input feature `d` to output `m` for every example, so its gradient sums `X[n, d] * dY[n, m]` over examples `n`. `dX = dY @ W.T`: must be `(N, D)`; input `X[n, d]` feeds all `M` outputs of example `n` through `W[d, :]`, so its gradient sums `dY[n, m] * W[d, m]` over `m`. `db = dY.sum(axis=0)`: `b[m]` was broadcast to all `N` rows, i.e. used `N` times with local derivative 1, so it receives the sum of `dY[:, m]`.
:::

## What you now know

- Broadcasting aligns shapes from the right; the silent failures are worse than the errors. Use `keepdims=True`.
- The gradient of a variable has that variable's shape, and this usually pins down the formula.
- Broadcast forward ⇔ sum backward.
- Cross-entropy on logits has gradient `(p - onehot) / N`, and a uniform prediction over `C` classes has loss `log C`.
- You can write the backward pass of a network by reversing its forward pass line by line, and verify it numerically.

Next you point all this at language.
