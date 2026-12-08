# Neurons and the training loop
> Forward, loss, zero the gradients, backward, update. Five lines that you will write ten thousand times, and that hide three classic bugs.

:::lib id=value
import math, random

class Value:
    def __init__(self, data, _prev=()):
        self.data = data
        self.grad = 0.0
        self._prev = set(_prev)
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        out = Value(self.data**k, (self,))
        def _backward():
            self.grad += k * self.data**(k - 1) * out.grad
        out._backward = _backward
        return out

    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __truediv__(self, other): return self * other**-1
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __rsub__(self, other): return (-self) + other
    def __rtruediv__(self, other): return self**-1 * other

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
:::

## A neuron is a small expression

You have an engine that differentiates any expression built from `+`, `*`, `tanh` and friends. A neural network is just a particular family of such expressions, with some of the leaf values designated as *parameters* that we are allowed to change.

The basic unit is the neuron:

```
out = tanh(w1*x1 + w2*x2 + ... + wn*xn + b)
```

A weighted sum of the inputs, plus a bias, squashed by a nonlinearity. The weights say how much each input matters and in which direction; the bias shifts the threshold; the `tanh` keeps the output in (-1, 1) and, crucially, makes the function non-linear. Without the nonlinearity, stacking layers would be pointless: a composition of linear functions is one linear function.

A **layer** is a list of neurons that all look at the same inputs. A **multi-layer perceptron** (MLP) is a sequence of layers, each feeding the next.

:::code id=mlp title="Neuron, Layer, MLP"
Your `Value` class from chapter 1 is preloaded (`Value`, `math`, `random`). Build the three classes:

- `Neuron(nin)`: `nin` weights, each `Value(random.uniform(-1, 1))`, and a bias `Value(0.0)`. Calling `n(x)` with a list `x` of `nin` numbers or Values returns one `Value`: `tanh(w·x + b)`. `n.parameters()` returns the list of weights followed by the bias.
- `Layer(nin, nout)`: `nout` neurons. Calling it returns a list of `nout` Values, or the single `Value` itself if `nout == 1`.
- `MLP(nin, nouts)`: `nouts` is a list of layer sizes, e.g. `MLP(3, [4, 4, 1])`. Calling it feeds `x` through all layers.

`Layer` and `MLP` also need `parameters()`, returning a flat list of all their parameters.
--- setup
#use: value
--- starter
class Neuron:
    def __init__(self, nin):
        ...

    def __call__(self, x):
        ...

    def parameters(self):
        ...


class Layer:
    def __init__(self, nin, nout):
        ...

    def __call__(self, x):
        ...

    def parameters(self):
        ...


class MLP:
    def __init__(self, nin, nouts):
        ...

    def __call__(self, x):
        ...

    def parameters(self):
        ...


random.seed(0)
model = MLP(3, [4, 4, 1])
print(model([2.0, 3.0, -1.0]))
print(len(model.parameters()), "parameters")
--- tests
random.seed(1)
n = Neuron(3)
assert len(n.parameters()) == 4, f"Neuron(3) should have 4 parameters (3 weights + 1 bias), got {len(n.parameters())}"
assert all(isinstance(p, Value) for p in n.parameters()), "parameters must be Value objects"
o = n([1.0, -2.0, 0.5])
assert isinstance(o, Value), f"calling a neuron should return a Value, got {type(o).__name__}"
w, b = n.parameters()[:3], n.parameters()[3]
want = math.tanh(w[0].data * 1.0 + w[1].data * -2.0 + w[2].data * 0.5 + b.data)
assert abs(o.data - want) < 1e-12, f"neuron output should be tanh(w·x + b) = {want:.6f}, got {o.data:.6f}"
l = Layer(3, 5)
assert len(l([1.0, 2.0, 3.0])) == 5, "Layer(3, 5) should return a list of 5 Values"
assert len(l.parameters()) == 20, f"Layer(3, 5) should have 5 * (3 + 1) = 20 parameters, got {len(l.parameters())}"
assert isinstance(Layer(3, 1)([1.0, 2.0, 3.0]), Value), "a Layer with nout == 1 should return the Value itself, not a list of one"
m = MLP(3, [4, 4, 1])
assert len(m.parameters()) == 41, f"MLP(3, [4, 4, 1]) should have 41 parameters, got {len(m.parameters())}. Layers: 3->4 (16), 4->4 (20), 4->1 (5)."
y = m([2.0, 3.0, -1.0])
assert isinstance(y, Value) and -1 < y.data < 1, "the MLP output should be a single Value in (-1, 1)"
assert m([2.0, 3.0, -1.0]).data == y.data, "calling the model twice on the same input must give the same output"
y.backward()
nz = sum(p.grad != 0 for p in m.parameters())
assert nz >= 30, f"after backward(), almost all parameters should have a nonzero gradient, but only {nz} of 41 do. Is every parameter actually part of the expression?"
--- solution
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
--- hint
In `Neuron.__call__`: `sum((wi * xi for wi, xi in zip(self.w, x)), self.b)` starts the sum at the bias and adds each product. Then call `.tanh()` on the result.
--- hint
`Layer` holds `self.neurons = [Neuron(nin) for _ in range(nout)]`, and its parameters are a flattened list: `[p for n in self.neurons for p in n.parameters()]`.
--- hint
For `MLP`, make the size list `[nin] + nouts`, and build one `Layer(sizes[i], sizes[i+1])` for each consecutive pair. In `__call__`, loop: `x = layer(x)`.
--- debrief
41 numbers, and one call produces an expression graph with a few hundred nodes. A modern language model is this same structure with more parameters and with tensors instead of scalars. There is no other ingredient.
:::

## What "learning" means

We have a tiny dataset: four inputs, and the output we would like for each.

```python
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]
```

To improve the network we first need a single number that measures how wrong it is: the **loss**. Here we use the sum of squared errors, `loss = Σ (prediction - target)²`. It is zero only when every prediction is exactly right, and grows as predictions drift away.

Now the loss is one more expression, built on top of the network, and its leaves include the 41 parameters. Call `loss.backward()` and every parameter gets a `grad`: how the loss changes if that parameter increases.

:::predict id=sign
After `loss.backward()`, a weight has `w.data = 0.5` and `w.grad = -2.0`. We want the loss to go **down**. What should we do to `w`?
- [x] Increase it
- [ ] Decrease it
- [ ] Set it to `-2.0`
- [ ] It depends on the sign of `w.data`
---
A gradient of `-2.0` means: increasing `w` *decreases* the loss (by about 2 per unit). So we increase `w`. The update rule `w.data -= lr * w.grad` handles both signs: you always step **against** the gradient, because the gradient points in the direction of increasing loss. Getting this sign wrong (writing `+=`) gives gradient *ascent*, a loss that climbs steadily, and is one of the first things to check when a loss goes up from step one.
:::

One training step is therefore:

1. **Forward**: compute predictions and the loss.
2. **Zero the gradients**: set every `p.grad = 0.0`, because `backward()` accumulates with `+=`.
3. **Backward**: `loss.backward()`.
4. **Update**: `p.data -= lr * p.grad` for every parameter.

The small number `lr` is the **learning rate**: how far to step. The gradient is only valid locally (it describes an infinitesimal nudge), so the step has to be small enough that it is still roughly true at the place you land.

:::code id=train title="Write the training loop"
`Value`, `Neuron`, `Layer`, `MLP` are preloaded. Write `train(model, xs, ys, steps, lr)`:

- run `steps` iterations of gradient descent with the sum-of-squared-errors loss
- return a list of `steps` floats: `losses[i]` is the loss at step `i`, measured **before** that step's update
--- setup
#use: mlp
--- starter
def train(model, xs, ys, steps, lr):
    losses = []
    for step in range(steps):
        ...  # forward, zero grad, backward, update
    return losses


xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

random.seed(42)
model = MLP(3, [4, 4, 1])
losses = train(model, xs, ys, steps=100, lr=0.05)

import lab
lab.plot(losses, title="training loss", xlabel="step", logy=True)
print("first loss", losses[0], "| last loss", losses[-1])
print("predictions:", [round(model(x).data, 3) for x in xs], "| targets:", ys)
--- tests
_xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
_ys = [1.0, -1.0, -1.0, 1.0]

def _ref(model, steps, lr):
    out = []
    for _ in range(steps):
        loss = sum(((model(x) - y)**2 for x, y in zip(_xs, _ys)), Value(0.0))
        for p in model.parameters(): p.grad = 0.0
        loss.backward()
        for p in model.parameters(): p.data -= lr * p.grad
        out.append(loss.data)
    return out

random.seed(7); _m1 = MLP(3, [4, 4, 1])
random.seed(7); _m2 = MLP(3, [4, 4, 1])
_got = train(_m1, _xs, _ys, 30, 0.05)
_want = _ref(_m2, 30, 0.05)
assert isinstance(_got, list) and len(_got) == 30, f"train should return a list of 30 losses for steps=30, got {type(_got).__name__} of length {len(_got) if hasattr(_got, '__len__') else '?'}"
assert all(isinstance(v, float) for v in _got), "losses should be plain floats: append loss.data, not the Value itself (keeping Values keeps every old graph alive)"
assert abs(_got[0] - _want[0]) < 1e-9, f"the first loss should be {_want[0]:.6f} (sum of squared errors over the 4 examples, before any update), got {_got[0]:.6f}"
assert _got[1] < _got[0] or abs(_got[1] - _want[1]) < 1e-9, f"the loss went UP after the first update ({_got[0]:.4f} -> {_got[1]:.4f}). Check the sign of your update: p.data -= lr * p.grad"
_bad = next((i for i in range(30) if abs(_got[i] - _want[i]) > 1e-6), None)
assert _bad is None, f"your loss matches the reference up to step {_bad - 1} and then diverges (step {_bad}: yours {_got[_bad]:.6f}, reference {_want[_bad]:.6f}). The first step is right but later ones are not: that is the signature of gradients that were not reset to zero before backward()."
--- solution
def train(model, xs, ys, steps, lr):
    losses = []
    for step in range(steps):
        preds = [model(x) for x in xs]
        loss = sum(((p - y)**2 for p, y in zip(preds, ys)), Value(0.0))
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        losses.append(loss.data)
    return losses
--- hint
Forward: `preds = [model(x) for x in xs]`, then `loss = sum(((p - y)**2 for p, y in zip(preds, ys)), Value(0.0))`.
--- hint
Before `loss.backward()`, loop over `model.parameters()` and set `p.grad = 0.0`.
--- hint
Update the `.data` of each parameter, not the parameter object: `p.data -= lr * p.grad`. Append `loss.data` (a float) to `losses`.
--- debrief
You trained a neural network on an engine you wrote. In PyTorch the same loop reads `loss = ...; optimizer.zero_grad(); loss.backward(); optimizer.step()`: now you know what each of those four calls does, line for line.
:::

## Break it

A training loop has very few lines, so it has very few ways to be wrong, and each has a recognizable signature. Learn the signatures by causing them.

:::predict id=nozero
You delete the "zero the gradients" step. Everything else is unchanged. What happens?
- [ ] An error is raised on the second step
- [ ] Nothing changes: gradients are overwritten by each `backward()` anyway
- [x] Training still "runs", but each step uses the sum of all gradients so far, so it overshoots and is erratic
- [ ] The loss stays exactly constant
---
`backward()` uses `+=`, so without zeroing, `p.grad` after step `k` holds the *sum of the gradients from steps 1..k*. The update direction is polluted by stale gradients from old parameter values, and the effective step size grows as the sum grows. On an easy problem like this one it may still stumble to a low loss, which is exactly what makes this bug dangerous: it does not crash, it just trains worse. Karpathy made this very mistake on camera in his micrograd lecture, and it is on his list of the most common neural net bugs.
:::

:::code id=break title="Three ways to ruin a training loop"
A correct loop is below (`MLP` is preloaded). Run it once to see the healthy curve, then try each experiment, **predicting the shape of the loss curve before you run**:

1. Comment out the zero-grad line.
2. Flip the update sign to `+=`.
3. Set `lr = 1.0`. Then `lr = 0.0005`.

For each, describe the curve in one sentence. Those sentences are your diagnostic table.
--- setup
#use: mlp
--- starter
import lab

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]
lr = 0.05

random.seed(42)
model = MLP(3, [4, 4, 1])
losses = []
for step in range(100):
    loss = sum(((model(x) - y)**2 for x, y in zip(xs, ys)), Value(0.0))
    for p in model.parameters():
        p.grad = 0.0                      # experiment 1: comment this out
    loss.backward()
    for p in model.parameters():
        p.data -= lr * p.grad             # experiment 2: flip the sign
    losses.append(loss.data)

lab.plot(losses, title=f"lr = {lr}", xlabel="step", ylabel="loss")
print("final loss", losses[-1])
:::

Here is the table you should have arrived at. Keep it; it applies unchanged to billion-parameter models.

| What you see | Most likely cause |
|---|---|
| Loss rises smoothly from the first step | Update has the wrong sign |
| Loss jumps around or explodes, possibly to a plateau | Learning rate too high (with `tanh`, the neurons saturate at ±1 and gradients vanish, so it can get *stuck* rather than blow up) |
| Loss decreases, but painfully slowly and almost linearly | Learning rate too low |
| Loss decreases at first, then becomes erratic | Gradients not zeroed (or learning rate slightly too high) |

:::reflect id=whylocal
The gradient tells you the effect of an *infinitesimal* nudge, but a training step changes all parameters by a finite amount, all at once. Why does gradient descent work anyway, and what does that tell you about why a learning rate that is too large fails?
---
The gradient gives the best *linear* approximation of the loss around the current parameters. For a small enough step, the true loss is close to that linear approximation, so stepping against the gradient reliably decreases it. For a large step, the approximation is no longer valid at the place you land: the loss surface curves, and you can step right across a valley and end up higher on the other side. The learning rate is therefore a statement of how far you trust the local linear picture. The maximum safe step is set by the curvature of the loss (you will make this precise in chapter 8), which is why sharply curved directions force small learning rates.
:::

## What you now know

- A network is an expression whose leaves include parameters; the loss is one more node on top.
- The loop: forward, zero-grad, backward, update. Step against the gradient.
- The three classic loop bugs (no zero-grad, wrong sign, bad learning rate) each have a signature in the loss curve.

The scalar engine is clear but slow: each number is a Python object. Next you redo all of this with arrays, where a whole layer is one matrix multiplication, and learn to derive gradients for matrices.
