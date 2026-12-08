# Backprop from scratch
> A neural network is a mathematical expression. Training it means asking one question of every number in it: if I nudge you, what happens to the loss?

## The only idea

Everything in deep learning rests on one quantity: the derivative of a single output (the loss) with respect to every input and parameter. If you know, for each weight, whether increasing it makes the loss go up or down and how strongly, you can improve the network by nudging every weight a little in the helpful direction. That is all training is.

So forget neural networks for a moment. The derivative of `f` at `x` answers: *if I increase `x` by a tiny amount `h`, how much does `f(x)` change, per unit of `h`?*

```
df/dx  ≈  (f(x + h) - f(x)) / h        for small h
```

You can measure this for any function without knowing any calculus. Do that first.

:::code id=numgrad title="Measure a derivative"
Write `deriv(f, x, h=1e-5)` that returns the numerical derivative of `f` at `x` using the **central difference** `(f(x+h) - f(x-h)) / (2h)`. It is much more accurate than the one-sided version, for the same cost, and you will use it for the rest of the course to check your gradients.
--- starter
def deriv(f, x, h=1e-5):
    ...

f = lambda x: 3 * x**2 - 4 * x + 5
print(deriv(f, 3.0))    # calculus says 6x - 4 = 14
print(deriv(f, 2 / 3))  # what should this be, and what does that mean about the curve here?
--- tests
import math
assert deriv(lambda x: x, 1.0) is not None, "deriv returned None. Did you forget to return?"
assert abs(deriv(lambda x: 3*x**2 - 4*x + 5, 3.0) - 14) < 1e-6, f"d/dx (3x^2-4x+5) at x=3 should be 14, got {deriv(lambda x: 3*x**2 - 4*x + 5, 3.0)}"
_one_sided_err = abs((math.exp(1 + 1e-3) - math.exp(1)) / 1e-3 - math.e)
_err = abs(deriv(math.exp, 1.0, h=1e-3) - math.e)
assert _err < _one_sided_err / 100, f"with h=1e-3 your error on exp is {_err:.2e}; the central difference should get about 5e-7. Are you using (f(x+h) - f(x-h)) / (2h)?"
--- solution
def deriv(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)
--- hint
Evaluate `f` twice: once slightly to the right of `x`, once slightly to the left. Divide the difference by the distance between those two points, which is `2 * h`.
--- debrief
The one-sided difference has error proportional to `h`; the central difference has error proportional to `h²`, because the first-order error terms on the two sides cancel. This is why every gradient checker uses it. Also notice the second print: the derivative at `x = 2/3` is 0. That is the bottom of the parabola. "Derivative is zero" is what "nothing left to improve locally" looks like.
:::

## Several inputs, and the chain rule

With more than one input, you ask the same question of each input separately, holding the others fixed.

:::predict id=local
`L = a * b + c` with `a = 2`, `b = -3`, `c = 10`. What is `dL/da`: how much does `L` change per unit increase in `a`?
- [ ] `2`
- [x] `-3`
- [ ] `10`
- [ ] `-6`
---
Nudge `a` by `h`: `L` becomes `(a + h) * b + c = L + h * b`. So the rate is `b = -3`. Remember this pattern for multiplication: **the gradient of one input is the value of the other input**. And for addition, `dL/dc = 1`: a plus node just passes change through.
:::

Now the part that makes it all work. Real expressions are long chains. If `x` affects `y`, and `y` affects `z`, then the effect of `x` on `z` is the product of the two local effects:

```
dz/dx = dz/dy * dy/dx
```

"If a car travels twice as fast as a bicycle, and the bicycle is four times as fast as a walking man, then the car is 2 × 4 = 8 times as fast as the man." That is the entire chain rule.

:::predict id=chain
You are told `dz/dy = 2` and `dy/dx = -3`. You increase `x` by `0.01`. Approximately how does `z` change?
- [ ] increases by 0.06
- [x] decreases by 0.06
- [ ] decreases by 0.01
- [ ] decreases by 0.03
---
`dz/dx = 2 × (-3) = -6`, so a nudge of `+0.01` in `x` changes `z` by about `-6 × 0.01 = -0.06`. This is how you should read every gradient from now on: *sensitivity*. A gradient of `-6` on a weight means "increase me a little and the loss drops six times as fast as I move".
:::

## The plan: a `Value` that remembers where it came from

Backpropagation is the chain rule applied mechanically, from the output backward. To automate it, wrap every number in an object that knows:

- its `data` (the number)
- its `grad`: the derivative of the *final output* with respect to this value (0 until computed)
- its `_prev`: the values it was computed from
- its `_backward`: a small function that knows how to push this node's gradient to its inputs

Each operation only needs to know its own **local** derivative. For `out = a + b`: `d out/d a = 1`. For `out = a * b`: `d out/d a = b`. The chain rule says: *my input's gradient gets my local derivative times my own gradient*.

```python
def __add__(self, other):
    out = Value(self.data + other.data, (self, other))
    def _backward():
        self.grad  += 1.0 * out.grad     # local derivative (1) times the gradient flowing in from above
        other.grad += 1.0 * out.grad
    out._backward = _backward
    return out
```

Read that closure until it is obvious. `out.grad` is "how much the final output cares about `out`". Multiply by "how much `out` cares about `self`". The result is "how much the final output cares about `self`" via this path.

:::code id=ops title="Write the local derivatives"
`__add__` is done. Write the `_backward` closures for `__mul__` and `tanh`. (`backward()` at the bottom is given; you will write it yourself in the next exercise.)

The derivative of `tanh(x)` is `1 - tanh(x)²`.
--- starter
import math

class Value:
    def __init__(self, data, _prev=()):
        self.data = data
        self.grad = 0.0
        self._prev = set(_prev)
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def _backward():
            ...  # your code
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        def _backward():
            ...  # your code
        out._backward = _backward
        return out

    def backward(self):  # given for now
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


a, b, c = Value(2.0), Value(-3.0), Value(10.0)
L = a * b + c
L.backward()
print(a, b, c)   # you predicted a.grad above
--- tests
a, b, c = Value(2.0), Value(-3.0), Value(10.0)
L = a * b + c
L.backward()
assert (a.grad, b.grad, c.grad) == (-3.0, 2.0, 1.0), f"for L = a*b + c expected grads (-3, 2, 1), got ({a.grad}, {b.grad}, {c.grad}). For a product, each input's local derivative is the OTHER input's data."
x = Value(0.5)
y = x.tanh()
y.backward()
assert abs(x.grad - (1 - math.tanh(0.5)**2)) < 1e-12, f"tanh: expected grad {1 - math.tanh(0.5)**2:.6f}, got {x.grad:.6f}"
x = Value(0.5)
y = (x * Value(3.0)).tanh()
y.backward()
assert abs(x.grad - 3 * (1 - math.tanh(1.5)**2)) < 1e-12, "chain rule broken: in tanh's _backward, did you multiply the local derivative by out.grad?"
a = Value(3.0)
b = a * a
b.backward()
assert a.grad == 6.0, f"b = a * a should give a.grad = 6 (d/da a^2 = 2a), got {a.grad}. A value used twice receives gradient twice: you must accumulate with +=, not assign with =."
--- solution
import math

class Value:
    def __init__(self, data, _prev=()):
        self.data = data
        self.grad = 0.0
        self._prev = set(_prev)
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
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
--- hint
Every `_backward` has the same form: `input.grad += (local derivative) * out.grad`. Only the local derivative changes from op to op.
--- hint
For `out = self * other`, the local derivative with respect to `self` is `other.data`, and with respect to `other` it is `self.data`.
--- hint
For tanh you already have `t = math.tanh(self.data)` in the closure's scope. The local derivative is `1 - t**2`.
--- debrief
Look at what you did *not* have to do: you never derived the gradient of the whole expression. Each op knows only its own tiny derivative, and the chain rule composes them. This locality is why autograd scales to networks with billions of parameters: adding a new op means writing one forward line and one backward line.
:::

:::predict id=accumulate
Suppose every `_backward` used `=` instead of `+=`. For `b = a + a`, what would `a.grad` be after `b.backward()`?
- [ ] 0
- [x] 1
- [ ] 2
- [ ] It would raise an error
---
The correct answer for `d(a + a)/da` is 2, but with `=` the second assignment overwrites the first and you get 1. No error, just a wrong gradient. Whenever a value is used in more than one place, the gradients from all its uses must **add** (this is the multivariate chain rule: total effect = sum over paths). In a real network every weight is used by every example in the batch, so this matters everywhere. It is also why you must reset gradients to zero between training steps, a bug you will meet in the next chapter.
:::

## The order matters

A node's `_backward` pushes its `grad` to its inputs. That only makes sense once the node's own `grad` is *complete*: once every node that uses it has already pushed its contribution. So you must process nodes in an order where each node comes after everything that depends on it.

That is a **topological order** of the expression graph, reversed: output first, inputs last.

:::code id=backward title="Write backward()"
Write `backward()`: build a topological ordering of all nodes that `self` depends on, set `self.grad = 1.0` (the output's derivative with respect to itself), then call `_backward()` on each node from the output back to the leaves.
--- starter
import math

class Value:
    def __init__(self, data, _prev=()):
        self.data = data
        self.grad = 0.0
        self._prev = set(_prev)
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def backward(self):
        ...  # your code


a, b = Value(2.0), Value(-3.0)
d = a * b      # d is used twice below: a "diamond" in the graph
e = d + a
f = d * e
f.backward()
print(a, b)
--- tests
a, b = Value(2.0), Value(-3.0)
d = a * b
e = d + a
f = d * e
f.backward()
assert f.grad == 1.0, "the output's own grad must be set to 1.0 before propagating (df/df = 1)"
# f = d*(d+a) = (ab)^2 + a^2 b ; df/da = 2ab^2 + 2ab = 36 - 12 = 24 ; df/db = 2a^2 b + a^2 = -24 + 4 = -20
assert (a.grad, b.grad) == (24.0, -20.0), f"expected a.grad=24, b.grad=-20, got {a.grad}, {b.grad}. Here d feeds both e and f. If d._backward() runs before BOTH have pushed their gradient into d, or runs more than once, the result is wrong. Visit each node once, in reverse topological order."
x = Value(1.0)
y = x
for _ in range(200):
    y = y + x
y.backward()
assert x.grad == 201.0, f"a chain of 200 additions of x should give x.grad = 201, got {x.grad}"
--- solution
import math

class Value:
    def __init__(self, data, _prev=()):
        self.data = data
        self.grad = 0.0
        self._prev = set(_prev)
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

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
--- hint
Topological sort by depth-first search: to add a node to the list, first (recursively) add all of its `_prev` nodes, then append the node itself. Keep a `visited` set so each node is added once.
--- hint
That list has leaves first and `self` last. You want the opposite order for backprop: iterate over `reversed(topo)`.
--- hint
Do not forget the seed: `self.grad = 1.0` before the loop. Without it every gradient is 0 times something.
--- debrief
This function, about ten lines, is backpropagation. Notice its cost: every node's `_backward` runs exactly once, and each does about as much work as the forward op did. So **one backward pass costs about the same as one forward pass and gives you the gradient with respect to every input at once**. Hold on to that fact; the next card asks you why it matters.
:::

:::reflect id=cost
You could also get the gradient numerically: nudge each parameter in turn and re-run the forward pass (your `deriv` from the first exercise). A network has `n` parameters. Compare the cost of the numerical approach with backprop, and say what that means for a model with a billion parameters.
---
The numerical gradient needs at least one extra forward pass *per parameter*: `n + 1` forward passes (or `2n` with central differences). Backprop needs one forward pass and one backward pass of about the same cost, regardless of `n`. For a billion-parameter model that is the difference between ~2 passes and ~1,000,000,000 passes per training step: backprop is what makes deep learning computationally possible at all. This is "reverse-mode" differentiation, and it is efficient precisely because there is *one* output (the scalar loss) and many inputs. Numerical gradients are still valuable, but only as a slow, trustworthy check on a few entries of a gradient you computed by backprop.
:::

## Finish the engine

Two things are missing for real use: more operations, and the ability to mix `Value`s with plain numbers (`a + 1`, `2 * a`).

You do not need a `_backward` for everything. Subtraction is addition of a negation; division is multiplication by a power of -1. Build the new ops from old ones wherever you can, and they get correct gradients for free.

:::code id=full title="Complete Value"
Add to the class below:

- `__pow__(self, k)` for a constant number `k` (local derivative: `k * x**(k-1)`)
- `exp(self)` (local derivative: `exp(x)` itself)
- `__neg__`, `__sub__`, `__truediv__` built from existing ops
- `__radd__`, `__rmul__`, `__rsub__`, `__rtruediv__` so that `2 * a`, `1 + a`, `1 - a` and `1 / a` work

The first line of `__add__` and `__mul__` already wraps plain numbers into `Value`s.
--- starter
import math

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

    # your code: __pow__, exp, __neg__, __sub__, __truediv__, __radd__, __rmul__, __rsub__, __rtruediv__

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


# tanh written out by hand: (e^(2x) - 1) / (e^(2x) + 1). Its gradient must match the built-in tanh.
x1, x2 = Value(0.7), Value(0.7)
e = (2 * x1).exp()
y1 = (e - 1) / (e + 1)
y2 = x2.tanh()
y1.backward(); y2.backward()
print(y1.data, y2.data)
print(x1.grad, x2.grad)
--- tests
def _num(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)

def _check(name, f, x0):
    x = Value(x0)
    y = f(x)
    y.backward()
    want = _num(lambda v: f(Value(v)).data, x0)
    assert abs(x.grad - want) < 1e-5, f"{name}: gradient at x={x0} should be {want:.6f}, got {x.grad:.6f}"

_check("x**3", lambda x: x**3, 1.5)
_check("x**-1", lambda x: x**-1, 2.0)
_check("exp", lambda x: x.exp(), 0.3)
_check("-x", lambda x: -x, 0.3)
_check("x - 2", lambda x: x - 2, 0.3)
_check("2 - x  (needs __rsub__)", lambda x: 2 - x, 0.3)
_check("2 * x  (needs __rmul__)", lambda x: 2 * x, 0.3)
_check("1 + x  (needs __radd__)", lambda x: 1 + x, 0.3)
_check("x / 4", lambda x: x / 4, 0.3)
_check("1 / x  (needs __rtruediv__)", lambda x: 1 / x, 0.3)
_check("x / x * x  (x used three times)", lambda x: x / x * x, 0.9)
_check("hand-written tanh", lambda x: ((2 * x).exp() - 1) / ((2 * x).exp() + 1), 0.7)
_check("a small expression", lambda x: (x * x + 1).tanh() * x.exp() - x**2 / (x + 3), 0.4)
--- solution
import math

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

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,))
        def _backward():
            self.grad += e * out.grad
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
--- hint
`__pow__` and `exp` need real `_backward` closures, following the same pattern as `tanh`. Everything else is a one-liner in terms of existing ops, e.g. `def __neg__(self): return self * -1`.
--- hint
`__sub__`: `self + (-other)`. `__truediv__`: `self * other**-1`. But careful: `other` may be a plain number in `__truediv__`. `2**-1` works on plain numbers and `Value.__pow__` works on Values, so `other**-1` is fine in both cases.
--- hint
Python calls `a.__rmul__(2)` when it sees `2 * a` and `int` does not know how to multiply by a `Value`. So `__rmul__(self, other)` is just `self * other`. For `__rsub__(self, other)` you want `other - self`, which is `(-self) + other`.
--- debrief
You now have a complete scalar autograd engine: the same design as PyTorch's, minus tensors. Notice the "hand-written tanh" test: the same function, written as one op or decomposed into five, gives the same gradient. **The granularity of your ops is a choice.** You can fuse any sub-expression into a single op as long as you can write its local derivative. Frameworks fuse for speed and numerical stability (you will see `softmax` + `log` + `nll` fused into one `cross_entropy` in chapter 3).
:::

## Trust, but verify

You will write many backward passes in this course. Every one of them can be checked against the numerical derivative. Make this a reflex: nobody, at any level of experience, trusts a hand-written gradient that has not been checked.

:::code id=verify title="Break it and catch it"
`Value` (complete) is preloaded. This cell compares backprop against the numerical gradient for an expression with two inputs. Run it. Then go and **introduce a bug**: paste the `Value` class from your last exercise into this cell, change one `+=` to `=`, or one local derivative, and confirm the check catches it.
--- setup
#use: full
--- starter
def f(a, b):
    c = a * b + b**3
    d = c.tanh() * a - b / (a + 2)
    return d * d + c

a, b = Value(0.8), Value(-0.4)
out = f(a, b)
out.backward()

h = 1e-6
num_a = (f(Value(0.8 + h), Value(-0.4)).data - f(Value(0.8 - h), Value(-0.4)).data) / (2 * h)
num_b = (f(Value(0.8), Value(-0.4 + h)).data - f(Value(0.8), Value(-0.4 - h)).data) / (2 * h)

print(f"a: backprop {a.grad:+.8f}   numerical {num_a:+.8f}   diff {abs(a.grad - num_a):.1e}")
print(f"b: backprop {b.grad:+.8f}   numerical {num_b:+.8f}   diff {abs(b.grad - num_b):.1e}")
:::

## What you now know

- A gradient is a sensitivity: how much the output moves per unit nudge of an input.
- Backprop is the chain rule applied node by node in reverse topological order. Each op needs only its local derivative.
- Gradients **accumulate** (`+=`) when a value is used more than once.
- One backward pass costs about one forward pass and yields all gradients.
- Any backward pass can and should be verified numerically.

Next: put neurons on top of this engine and train something.
