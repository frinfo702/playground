# Backprop ninja
> Autograd is a leaky abstraction. The people who debug networks well are the ones who can still do its job by hand.

:::lib id=tools
import numpy as np
from nanograd import Tensor, cross_entropy

def numerical_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        old = x[i]
        x[i] = old + h; fp = f()
        x[i] = old - h; fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g

def softmax_cross_entropy(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logp[np.arange(n), y].mean()
    dlogits = np.exp(logp)
    dlogits[np.arange(n), y] -= 1
    return loss, dlogits / n

def batchnorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=0)
    xc = x - mu
    var = (xc**2).mean(axis=0)
    inv = (var + eps) ** -0.5
    xhat = xc * inv
    out = gamma * xhat + beta
    return out, (gamma, xc, var, inv, xhat, eps)
:::

:::lib id=parts
#use: tools
def embedding_backward(demb, X, vocab_size):
    dC = np.zeros((vocab_size, demb.shape[-1]))
    np.add.at(dC, X, demb)
    return dC

def batchnorm_backward(dout, cache):
    gamma, xc, var, inv, xhat, eps = cache
    n = dout.shape[0]
    dx = gamma * inv / n * (n * dout - dout.sum(axis=0) - xhat * (dout * xhat).sum(axis=0))
    return dx, (dout * xhat).sum(axis=0), dout.sum(axis=0)
:::

## Why do this when `loss.backward()` exists

Because the abstraction leaks. Gradients that vanish in saturated units, dead ReLUs, updates that explode, a layer that silently receives no gradient because the graph was cut by a stray `.data` or `.detach()`: none of these raise an error. They show up as a model that trains badly, and you can only reason about them if you know what `backward()` is doing at each node.

There is a second reason. Being able to derive a backward pass is what lets you write a new layer, read a paper that says "the gradient with respect to the attention logits is…", or notice that an implementation is wrong. This chapter is a workout for exactly that skill. It is short, and the exercises are hard. Use paper.

The method never changes:

1. Write the forward pass as a sequence of **small** steps, each one simple.
2. Walk the steps in reverse. For each one, turn "gradient of the output" into "gradient of the inputs" using its local derivative.
3. If a variable is used in more than one place, **add** the gradients from each use.
4. Check shapes at every line: `dx` has the shape of `x`. Check the result numerically.

## Warm-up: the embedding lookup

The forward pass is `emb = C[X]`: row `X[n, t]` of the table `C` is copied to position `[n, t]` of the output. You have met this once already: the neural bigram of chapter 4 was an embedding lookup `W[xs]`.

:::predict id=unused
In one minibatch, the character `q` never appears in any context. After backprop, what is the gradient of the loss with respect to `q`'s row of the embedding table?
- [ ] Small but nonzero: every parameter affects the loss a little
- [x] Exactly zero
- [ ] Equal to the average gradient of the other rows
- [ ] Undefined (NaN)
---
That row was never read during the forward pass, so the loss does not depend on it and its gradient is exactly zero. Embedding gradients are **sparse**: only the rows that were looked up receive anything. Conversely, a row that was looked up several times (the `.` padding row appears in a large share of contexts) receives the **sum** of the gradients from every position where it was used: the "used many times, gradients add" rule again.
:::

:::code id=embed title="Backward through an embedding"
Write `embedding_backward(demb, X, vocab_size)`.

- Forward was `emb = C[X]` with `C` of shape `(vocab_size, E)` and `X` an integer array of shape `(n, T)`, so `emb` and `demb` have shape `(n, T, E)`.
- Return `dC`, shape `(vocab_size, E)`: each row accumulates the gradients from every position where that row was used.

Beware: `dC[X] += demb` is **wrong** when an index appears more than once (NumPy applies only one of the duplicate updates). Use a loop, or `np.add.at(dC, X, demb)`, which accumulates properly.
--- setup
#use: tools
--- starter
def embedding_backward(demb, X, vocab_size):
    ...


X = np.array([[0, 0, 5], [0, 5, 13]])          # index 0 appears three times, 5 twice
demb = np.ones((2, 3, 4))
print(embedding_backward(demb, X, vocab_size=27)[[0, 5, 13, 1]])   # rows should be all 3s, 2s, 1s, 0s
--- tests
_r = np.random.RandomState(0)
_X = _r.randint(0, 6, (5, 3))
_d = _r.randn(5, 3, 4)
_got = embedding_backward(_d, _X, 6)
assert _got is not None and _got.shape == (6, 4), f"dC should have shape (vocab_size, E) = (6, 4), got {getattr(_got, 'shape', None)}"
_C = Tensor(_r.randn(6, 4))
(_C[_X] * _d).sum().backward()
assert np.allclose(_got, _C.grad), "dC is wrong. If a row index appears several times in X, its gradients must ADD UP. `dC[X] += demb` silently drops duplicates; use np.add.at(dC, X, demb)."
--- solution
def embedding_backward(demb, X, vocab_size):
    dC = np.zeros((vocab_size, demb.shape[-1]))
    np.add.at(dC, X, demb)
    return dC
--- hint
Start from `dC = np.zeros((vocab_size, demb.shape[-1]))`.
--- hint
The explicit version: `for n in range(X.shape[0]): for t in range(X.shape[1]): dC[X[n, t]] += demb[n, t]`. The one-liner `np.add.at(dC, X, demb)` does the same.
--- debrief
Indexing forward, scatter-add backward. Every "gather" operation (indexing, slicing, selecting the correct-class log-probability with `logp[np.arange(n), y]`) has this backward pass. The `+=` duplicate trap you just avoided is a real one: it is a silent wrong-gradient bug in hand-written NumPy code.
:::

## The real test: batch normalization

Batch norm is the standard exercise for a reason: every example's output depends on every other example through the mean and the variance, so `x` is used in three places and the gradient has three paths.

Here is the forward pass, broken into small steps (`x` has shape `(n, d)`; the statistics are per column):

```python
mu   = x.mean(axis=0)            # (d,)
xc   = x - mu                    # (n, d)   centered
var  = (xc**2).mean(axis=0)      # (d,)
inv  = (var + eps) ** -0.5       # (d,)     1 / std
xhat = xc * inv                  # (n, d)   standardized
out  = gamma * xhat + beta       # (n, d)
```

Walk it backward. Two reminders that cover every line:

- A `mean` over `n` rows is a sum times `1/n`. Forward it reduces `(n, d)` to `(d,)`; backward it **broadcasts** the gradient back to `(n, d)` and multiplies by `1/n`.
- Where a `(d,)` quantity was broadcast against an `(n, d)` one (as `mu`, `inv`, `gamma`, `beta` are), its gradient is a **sum over axis 0**.

:::code id=bnsteps title="Batch norm backward, step by step"
`batchnorm_forward(x, gamma, beta)` is preloaded and returns `(out, cache)` with `cache = (gamma, xc, var, inv, xhat, eps)`. Write `batchnorm_backward(dout, cache)` returning `(dx, dgamma, dbeta)`, by computing the gradient of each intermediate in reverse order. `xc` is used twice (in `var` and in `xhat`): its gradient has two contributions.
--- setup
#use: tools
--- starter
def batchnorm_backward(dout, cache):
    gamma, xc, var, inv, xhat, eps = cache
    n = dout.shape[0]
    # out = gamma * xhat + beta
    dgamma = ...
    dbeta = ...
    dxhat = ...
    # xhat = xc * inv
    dinv = ...
    dxc = ...            # first contribution to dxc
    # inv = (var + eps) ** -0.5
    dvar = ...
    # var = (xc**2).mean(axis=0)
    dxc = dxc + ...      # second contribution to dxc
    # xc = x - mu
    dmu = ...
    dx = ...             # first contribution to dx
    # mu = x.mean(axis=0)
    dx = dx + ...        # second contribution to dx
    return dx, dgamma, dbeta


rng = np.random.RandomState(0)
x, gamma, beta, T = rng.randn(8, 3) * 2 + 1, rng.rand(3) + 0.5, rng.randn(3), rng.randn(8, 3)
loss = lambda: (batchnorm_forward(x, gamma, beta)[0] * T).sum()     # so that dout = T
out, cache = batchnorm_forward(x, gamma, beta)
dx, dgamma, dbeta = batchnorm_backward(T, cache)
for name, analytic, arr in [("dgamma", dgamma, gamma), ("dbeta", dbeta, beta), ("dx", dx, x)]:
    print(f"{name:>6} max error: {abs(analytic - numerical_grad(loss, arr)).max():.2e}")
--- tests
_r = np.random.RandomState(1)
_x, _g, _b, _T = _r.randn(7, 4) * 3 + 2, _r.rand(4) + 0.5, _r.randn(4), _r.randn(7, 4)
_f = lambda: (batchnorm_forward(_x, _g, _b)[0] * _T).sum()
_res = batchnorm_backward(_T, batchnorm_forward(_x, _g, _b)[1])
assert isinstance(_res, tuple) and len(_res) == 3, "return (dx, dgamma, dbeta)"
_msgs = {"dgamma": "out = gamma * xhat + beta with gamma broadcast over the batch: dgamma = (dout * xhat).sum(axis=0)",
         "dbeta": "beta is broadcast over the batch: dbeta = dout.sum(axis=0)",
         "dx": "dgamma and dbeta are right, so the error is further down. Common misses: the second contribution to dxc (through var): 2 * xc * dvar / n; the sign of dmu (xc = x - mu, so dmu = -dxc.sum(axis=0)); the second contribution to dx (through mu): dmu / n."}
for _n, _got, _arr in [("dgamma", _res[1], _g), ("dbeta", _res[2], _b), ("dx", _res[0], _x)]:
    assert hasattr(_got, "shape") and _got.shape == _arr.shape, f"{_n} must have shape {_arr.shape}, got {getattr(_got, 'shape', _got)}"
    _e = abs(_got - numerical_grad(_f, _arr)).max()
    assert _e < 1e-6, f"{_n} disagrees with the numerical gradient (max error {_e:.2e}). {_msgs[_n]}"
--- solution
def batchnorm_backward(dout, cache):
    gamma, xc, var, inv, xhat, eps = cache
    n = dout.shape[0]
    dgamma = (dout * xhat).sum(axis=0)
    dbeta = dout.sum(axis=0)
    dxhat = dout * gamma
    dinv = (dxhat * xc).sum(axis=0)
    dxc = dxhat * inv
    dvar = dinv * -0.5 * (var + eps) ** -1.5
    dxc = dxc + 2 * xc * dvar / n
    dmu = -dxc.sum(axis=0)
    dx = dxc
    dx = dx + dmu / n
    return dx, dgamma, dbeta
--- hint
First block: `dgamma = (dout * xhat).sum(axis=0)`, `dbeta = dout.sum(axis=0)`, `dxhat = dout * gamma`.
--- hint
`xhat = xc * inv`, where `inv` (shape `(d,)`) was broadcast: `dinv = (dxhat * xc).sum(axis=0)` and the first part of `dxc` is `dxhat * inv`.
--- hint
`inv = (var + eps) ** -0.5` is elementwise: `dvar = dinv * -0.5 * (var + eps) ** -1.5`. Then `var` is a mean of `xc**2` over `n` rows: the gradient is broadcast back with a factor `1/n` and the local derivative `2 * xc`: `2 * xc * dvar / n`.
--- hint
`xc = x - mu`: `dx` gets `dxc` directly, and `dmu = -dxc.sum(axis=0)` (minus sign, and summed because `mu` was broadcast). Finally `mu` is a mean of `x`, so each row of `x` gets `dmu / n`.
--- debrief
Ten mechanical lines. No single step required insight, only care. That is the point of decomposing: **any** differentiable computation, however intimidating, can be backpropagated by breaking it into steps this small. Before the next card, add a line to your cell that prints `dx.sum(axis=0)`, and look at it.
:::

:::predict id=dxsum
For any `dout`, what is the sum of batch norm's `dx` over the batch dimension, `dx.sum(axis=0)`?
- [x] Exactly zero for every column
- [ ] Equal to `dout.sum(axis=0)`
- [ ] Equal to `gamma`
- [ ] It depends on the data
---
Think about what the layer does, not the algebra. If you add the same constant to every example's `x` in a column, the batch mean rises by that constant and is subtracted right back out: the output does not change at all. So the loss is insensitive to a uniform shift of the inputs, and the directional derivative along "shift everything equally" (which is `dx.sum(axis=0)`) must be zero. The same argument shows the output is unchanged if you multiply every `x` by a constant, so `(dx * xc).sum(axis=0)` is zero too. Arguments like this let you sanity-check a gradient without computing it, and they are how experienced people spot a wrong formula at a glance.
:::

## Collapse it

The step-by-step version is correct but does more work than necessary. Substituting each line into the next and simplifying gives a single expression for `dx`. Deriving it is the classic pencil-and-paper exercise; here is its shape:

```
dx = (gamma * inv / n) * ( n * dout  -  [something summed over the batch]  -  xhat * [something summed over the batch] )
```

The two subtracted terms are precisely what enforce the two invariances from the card above: one removes the mean of the gradient (shift invariance), the other removes its component along `xhat` (scale invariance).

:::code id=bnfast title="Batch norm backward in one expression"
Write `batchnorm_backward(dout, cache)` again, computing `dx` in a single expression of the form shown above, using only `gamma`, `inv`, `xhat`, `dout` and `n`. Derive it on paper from your step-by-step version (substitute, and use `xhat = xc * inv`), or reason from the two invariances.
--- setup
#use: tools
--- starter
def batchnorm_backward(dout, cache):
    gamma, xc, var, inv, xhat, eps = cache
    n = dout.shape[0]
    dx = ...
    return dx, (dout * xhat).sum(axis=0), dout.sum(axis=0)
--- tests
import inspect
_r = np.random.RandomState(2)
_x, _g, _b, _T = _r.randn(9, 3) * 3 + 2, _r.rand(3) + 0.5, _r.randn(3), _r.randn(9, 3)
_f = lambda: (batchnorm_forward(_x, _g, _b)[0] * _T).sum()
_dx = batchnorm_backward(_T, batchnorm_forward(_x, _g, _b)[1])[0]
assert hasattr(_dx, "shape") and _dx.shape == _x.shape, "dx must have the shape of x"
assert abs(_dx.sum(axis=0)).max() < 1e-9, "dx.sum(axis=0) should be zero (shift invariance). The first subtracted term should be dout.sum(axis=0)."
_e = abs(_dx - numerical_grad(_f, _x)).max()
assert _e < 1e-6, f"dx disagrees with the numerical gradient (max error {_e:.2e}). The second subtracted term is xhat * (dout * xhat).sum(axis=0)."
--- solution
def batchnorm_backward(dout, cache):
    gamma, xc, var, inv, xhat, eps = cache
    n = dout.shape[0]
    dx = gamma * inv / n * (n * dout - dout.sum(axis=0) - xhat * (dout * xhat).sum(axis=0))
    return dx, (dout * xhat).sum(axis=0), dout.sum(axis=0)
--- hint
From the step version: `dx = dxc - dxc.sum(0)/n`, where `dxc = dxhat*inv + 2*xc*dvar/n`. The second term of `dxc` sums to zero over the batch (because `xc` does), so `dx = dxhat*inv - (dxhat*inv).sum(0)/n + 2*xc*dvar/n`.
--- hint
`dvar = -0.5 * inv**3 * (dxhat * xc).sum(0)`. Substitute, replace `xc * inv` by `xhat` everywhere, and `dxhat` by `gamma * dout`. Factor out `gamma * inv / n`.
--- hint
The result: `dx = gamma * inv / n * (n * dout - dout.sum(axis=0) - xhat * (dout * xhat).sum(axis=0))`.
--- debrief
This is the form used inside real frameworks. You have also seen, twice now (softmax-cross-entropy in chapter 3, batch norm here), the pattern that justifies fused operations: a chain of fragile little steps collapses into a short, stable expression. When you read a framework's source and find a hand-written backward for a composite op, this is why it is there.
:::

## Assemble: a language model with no autograd

Now the whole thing. The model from chapter 6, with batch norm, trained without a single call to `backward()`:

```python
emb    = C[X]                                  # (n, 3, E)
flat   = emb.reshape(n, 3 * E)                 # (n, 3E)
hpre   = flat @ W1                             # (n, H)     no bias: batch norm follows
hbn, cache = batchnorm_forward(hpre, gamma, beta)
h      = np.tanh(hbn)                          # (n, H)
logits = h @ W2 + b2                           # (n, 27)
loss, dlogits = softmax_cross_entropy(logits, Y)
```

:::code id=full title="You are the autograd"
Preloaded: `softmax_cross_entropy`, `batchnorm_forward`, and reference versions of `batchnorm_backward` and `embedding_backward` (the ones you just wrote). Complete `loss_and_grads` so that it returns the loss and a dict of gradients for all six parameters: `C`, `W1`, `gamma`, `beta`, `W2`, `b2`. The tests compare every gradient against nanograd's autograd.

The training loop below then trains the model on names using your gradients.
--- setup
#use: parts
--- starter
import lab

def loss_and_grads(p, X, Y):
    n = X.shape[0]
    # forward
    emb = p["C"][X]
    flat = emb.reshape(n, -1)
    hpre = flat @ p["W1"]
    hbn, cache = batchnorm_forward(hpre, p["gamma"], p["beta"])
    h = np.tanh(hbn)
    logits = h @ p["W2"] + p["b2"]
    loss, dlogits = softmax_cross_entropy(logits, Y)
    # backward: your code
    grads = {}
    ...
    return loss, grads


# ---- data and training (given) ----
words = open("names.txt").read().splitlines()
stoi = {c: i + 1 for i, c in enumerate(sorted(set("".join(words))))}
X, Y = [], []
for w in words:
    context = [0, 0, 0]
    for ch in w + ".":
        X.append(context); Y.append(stoi.get(ch, 0)); context = context[1:] + [stoi.get(ch, 0)]
X, Y = np.array(X), np.array(Y)

rng = np.random.RandomState(0)
E, H = 10, 100
p = {"C": rng.randn(27, E), "W1": rng.randn(3 * E, H) * (5 / 3) / (3 * E) ** 0.5, "gamma": np.ones(H),
     "beta": np.zeros(H), "W2": rng.randn(H, 27) * 0.01, "b2": np.zeros(27)}
losses = []
for step in range(3000):
    ix = rng.randint(0, len(X), 32)
    loss, grads = loss_and_grads(p, X[ix], Y[ix])
    for k in p:
        p[k] -= 0.1 * grads[k]
    losses.append(loss)

print(f"first loss {losses[0]:.3f} | mean of last 100: {np.mean(losses[-100:]):.3f}")
lab.plot(np.array(losses).reshape(-1, 50).mean(axis=1), title="trained with hand-written gradients", xlabel="step / 50")
--- tests
_r = np.random.RandomState(4)
_p = {"C": _r.randn(27, 4), "W1": _r.randn(12, 6) * 0.5, "gamma": _r.rand(6) + 0.5, "beta": _r.randn(6) * 0.1,
      "W2": _r.randn(6, 27) * 0.5, "b2": _r.randn(27) * 0.1}
_X, _Y = _r.randint(0, 27, (9, 3)), _r.randint(0, 27, 9)
_loss, _g = loss_and_grads(_p, _X, _Y)
_t = {k: Tensor(v.copy()) for k, v in _p.items()}
_hpre = _t["C"][_X].reshape(9, -1) @ _t["W1"]
_mu = _hpre.mean(axis=0, keepdims=True)
_var = ((_hpre - _mu) ** 2).mean(axis=0, keepdims=True)
_h = (_t["gamma"] * (_hpre - _mu) * (_var + 1e-5) ** -0.5 + _t["beta"]).tanh()
_ref = cross_entropy(_h @ _t["W2"] + _t["b2"], _Y)
_ref.backward()
assert abs(_loss - _ref.item()) < 1e-9, "the loss value changed: do not modify the forward pass"
_hint = {"W2": "logits = h @ W2 + b2 is a linear layer with input h", "b2": "sum dlogits over the batch",
         "gamma": "comes straight out of batchnorm_backward", "beta": "comes straight out of batchnorm_backward",
         "W1": "hpre = flat @ W1: dW1 = flat.T @ dhpre, where dhpre is the dx returned by batchnorm_backward(dhbn, cache) and dhbn = dh * (1 - h**2)",
         "C": "dflat = dhpre @ W1.T, reshape it back to emb's shape (n, 3, E), then embedding_backward(demb, X, 27)"}
for _k in ["W2", "b2", "gamma", "beta", "W1", "C"]:
    assert _k in _g, f"grads is missing '{_k}'"
    assert getattr(_g[_k], "shape", None) == _p[_k].shape, f"grads['{_k}'] must have shape {_p[_k].shape}, got {getattr(_g[_k], 'shape', None)}"
    _e = abs(_g[_k] - _t[_k].grad).max()
    assert _e < 1e-8, f"grads['{_k}'] disagrees with autograd (max error {_e:.2e}). Hint: {_hint[_k]}."
--- solution
def loss_and_grads(p, X, Y):
    n = X.shape[0]
    emb = p["C"][X]
    flat = emb.reshape(n, -1)
    hpre = flat @ p["W1"]
    hbn, cache = batchnorm_forward(hpre, p["gamma"], p["beta"])
    h = np.tanh(hbn)
    logits = h @ p["W2"] + p["b2"]
    loss, dlogits = softmax_cross_entropy(logits, Y)
    grads = {}
    grads["W2"] = h.T @ dlogits
    grads["b2"] = dlogits.sum(axis=0)
    dh = dlogits @ p["W2"].T
    dhbn = dh * (1 - h**2)
    dhpre, grads["gamma"], grads["beta"] = batchnorm_backward(dhbn, cache)
    grads["W1"] = flat.T @ dhpre
    dflat = dhpre @ p["W1"].T
    grads["C"] = embedding_backward(dflat.reshape(emb.shape), X, p["C"].shape[0])
    return loss, grads
--- hint
Go line by line from the bottom of the forward pass. The last layer: `grads["W2"] = h.T @ dlogits`, `grads["b2"] = dlogits.sum(axis=0)`, `dh = dlogits @ p["W2"].T`.
--- hint
Through the tanh: `dhbn = dh * (1 - h**2)`. Through batch norm: `dhpre, grads["gamma"], grads["beta"] = batchnorm_backward(dhbn, cache)`.
--- hint
Through the first linear layer: `grads["W1"] = flat.T @ dhpre` and `dflat = dhpre @ p["W1"].T`. A reshape's backward pass is a reshape back: `demb = dflat.reshape(emb.shape)`. Then `grads["C"] = embedding_backward(demb, X, 27)`.
--- debrief
You trained a language model with batch norm and learned embeddings using only arithmetic you derived. Nothing inside a deep learning framework is beyond you now: `loss.backward()` does exactly this, generated automatically from the forward pass. From here on the course uses autograd without guilt, because you know what it stands for.
:::

:::reflect id=leaky
Give two concrete examples of training problems that produce **no error message** and can only be diagnosed by someone who understands what the backward pass is doing. For each, say what you would look at to confirm it.
---
Several good answers exist. (1) **Saturated activations**: tanh or sigmoid units pushed into their flat regions multiply incoming gradients by nearly zero, so earlier layers stop learning; confirm with a histogram of activations, or by comparing gradient magnitudes layer by layer. (2) **Dead ReLUs**: a unit whose pre-activation is negative for every example has zero gradient forever; confirm by measuring the fraction of units that never activate over a large batch. (3) **A cut graph**: a `.detach()`, a `.data`, a conversion to NumPy, or a non-differentiable operation (argmax, rounding) in the forward pass means some parameters receive exactly zero gradient; confirm by checking for parameters whose `.grad` is zero or `None` after `backward()`. (4) **Exploding gradients**: repeated multiplication through many layers or time steps makes the gradient huge and one update destroys the model; confirm by logging the gradient norm, and treat with clipping. (5) **Clipping the wrong thing**: clipping the *loss* (or using `max`/`min` on it) zeroes the gradient wherever the clip is active, which is very different from clipping the gradient. In every case the forward pass looks fine and the code runs; only the gradients reveal the problem.
:::

## What you now know

- The method: small steps forward, mirror them backward, add gradients where a value is reused, check shapes, check numerically.
- Gather forward ⇔ scatter-add backward. Mean forward ⇔ broadcast-and-divide backward.
- How to backpropagate through batch norm, step by step and in closed form, and how invariances (`dx.sum(0) == 0`) let you check a gradient by thought alone.

Next: what to do with the gradient once you have it.
