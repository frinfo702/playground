(function(){let e=document.createElement(`link`).relList;if(e&&e.supports&&e.supports(`modulepreload`))return;for(let e of document.querySelectorAll(`link[rel="modulepreload"]`))n(e);new MutationObserver(e=>{for(let t of e)if(t.type===`childList`)for(let e of t.addedNodes)e.tagName===`LINK`&&e.rel===`modulepreload`&&n(e)}).observe(document,{childList:!0,subtree:!0});function t(e){let t={};return e.integrity&&(t.integrity=e.integrity),e.referrerPolicy&&(t.referrerPolicy=e.referrerPolicy),t.credentials=e.crossOrigin===`use-credentials`?`include`:e.crossOrigin===`anonymous`?`omit`:`same-origin`,t}function n(e){if(e.ep)return;e.ep=!0;let n=t(e);fetch(e.href,n)}})();var e=`# Start here
> You do not learn deep learning by reading about it. You learn it by building it, breaking it, and being surprised.

## What this is

This is a course for people who want to become machine learning engineers or researchers, and who want the kind of understanding that lets them open a training run that is not working and know where to look.

That understanding has a specific shape. People who have it can:

- derive the gradient of any layer on paper, and know why the answer has the shape it has
- look at a loss curve, a histogram of activations, or a single number at initialization and say what is wrong
- write a small GPT from an empty file, because they know what every line is for
- distrust a result that looks too good, and know the three most likely ways it is fake

None of that comes from reading. It comes from a loop, repeated a few hundred times:

1. **Predict.** Before you run anything, say what you expect: the number, the shape, the curve.
2. **Build.** Write the thing yourself, from the level below. Backprop before autograd. Autograd before PyTorch.
3. **Break.** Change one thing and watch what happens. Remove the fix and see the failure it was fixing.
4. **Explain.** Say it in your own words. If you cannot, you have found the gap.

Every chapter here is built from those four moves. Blue cards ask you to predict. Orange cards ask you to build; your code is checked by real tests. Purple cards ask you to explain. Plain "experiment" cells are for breaking things.

## The rules that make it work

**Commit before you look.** The prediction cards lock in your first answer. That is deliberate. A wrong prediction followed by the right explanation is the single most efficient way to update an intuition. A right answer you never committed to teaches you nothing.

**Solutions are locked for a reason.** Reference solutions unlock after three failed attempts. Hints are free, and they are graded: take one at a time. Twenty minutes stuck on a gradient is not wasted time. It is the course.

**Type the code.** Do not paste it. The details you would skip when reading (an axis, a \`keepdims\`, a \`+=\`) are exactly the details that matter.

**Read the numbers.** When a cell prints a loss, ask whether that number is plausible before you move on. You will be taught what plausible means, starting in chapter 4.

## How the cells work

The code cells run real Python with NumPy, inside your browser (the interpreter is downloaded once, on your first run, so that one takes a few seconds). There is no server and nothing to install. Each run starts from a clean namespace, so cells never depend on hidden state from earlier cells: what you see in the editor, plus whatever the card says is preloaded, is everything.

Two small libraries ship with the course:

- \`lab\` draws plots under the cell: \`lab.plot\`, \`lab.hist\`, \`lab.imshow\`, \`lab.scatter\`.
- \`nanograd\` is a ~200 line autograd engine. You will build its scalar ancestor yourself in chapter 1, and use it from chapter 5 on.

Your code and progress are saved in this browser automatically. Press **Ctrl/Cmd + Enter** to run a cell.

:::code id=warmup title="Check that everything runs"
Run this. Then change the frequency, add a third curve, break it on purpose and read the traceback.
--- starter
import numpy as np
import lab

x = np.linspace(0, 2 * np.pi, 200)
print("numpy", np.__version__, "| x has shape", x.shape)
lab.plot((x, np.sin(x)), (x, np.sin(3 * x) / 3), labels=["sin(x)", "sin(3x)/3"], title="hello")
:::

## A first prediction

Here is the kind of question you will be asked constantly. Do not compute it in the cell first. Decide.

:::predict id=shape
\`a\` has shape \`(3,)\` and \`b\` has shape \`(3, 1)\`. What is the shape of \`a + b\`?
- [ ] \`(3,)\`
- [ ] \`(3, 1)\`
- [x] \`(3, 3)\`
- [ ] It raises an error
---
NumPy lines the shapes up from the right: \`(3,)\` is treated as \`(1, 3)\`, and then both size-1 dimensions are stretched, giving \`(3, 3)\`. No error, no warning. This exact silent broadcast, usually between predictions of shape \`(N, 1)\` and labels of shape \`(N,)\`, is one of the most common bugs in real training code: the loss still goes down, just toward the wrong thing. You will meet it again in chapter 11, where you have to find it in a broken training script.
:::

## A first exercise

Exercises have tests. The message of a failed test is written to help you, so read it.

:::code id=first title="Standardize the columns"
Write \`standardize(X)\`: for a 2D array \`X\` of shape \`(N, D)\`, return a new array where every **column** has mean 0 and standard deviation 1. No Python loops.
--- starter
import numpy as np

def standardize(X):
    # your code here
    ...

X = np.random.randn(5, 3) * [1.0, 10.0, 100.0] + [0.0, 5.0, -5.0]
print(standardize(X))
--- tests
import numpy as np
_X = np.random.RandomState(0).randn(50, 4) * [1, 10, 100, 0.1] + [0, 5, -5, 2]
_Z = standardize(_X)
assert _Z is not None, "standardize returned None. Did you forget the return statement?"
assert _Z.shape == _X.shape, f"output shape should be {_X.shape}, got {_Z.shape}"
assert np.allclose(_Z.mean(axis=0), 0, atol=1e-9), f"column means should be 0, got {_Z.mean(axis=0)}. Did you take the mean over the right axis?"
assert np.allclose(_Z.std(axis=0), 1, atol=1e-9), f"column stds should be 1, got {_Z.std(axis=0)}"
--- solution
import numpy as np

def standardize(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)
--- hint
\`X.mean(axis=0)\` collapses the rows and leaves one number per column: shape \`(D,)\`.
--- hint
\`(N, D) - (D,)\` broadcasts the way you want here: the \`(D,)\` vector is subtracted from every row.
--- debrief
\`axis=0\` means "the axis that disappears". You reduced over rows, so one value per column survived, and broadcasting put it back. You will write this exact pattern, with gradients flowing through it, when you implement batch normalization in chapter 6.
:::

## The road

| | Chapter | You will be able to |
|---|---|---|
| 01 | Backprop from scratch | build an autograd engine and explain every line of it |
| 02 | Neurons and the training loop | train an MLP on your own engine; recognize the classic loop bugs |
| 03 | Tensors and matrix gradients | derive vectorized gradients from shapes alone; gradient-check anything |
| 04 | Language modeling by counting | know what a loss number means and what it should be |
| 05 | The MLP language model | embeddings, minibatches, learning-rate finding, splits |
| 06 | Looking inside a network | diagnose initialization and saturation; implement batch norm |
| 07 | Backprop ninja | backprop through batch norm and embeddings by hand |
| 08 | Optimizers | implement momentum, Adam, AdamW, warmup and cosine decay |
| 09 | Attention and the Transformer | build a GPT and train it in your browser |
| 10 | Tokenization | implement byte-pair encoding |
| 11 | The debugging gym | find silent bugs in training code that "works" |
| 12 | From here to research | size models on a napkin; run experiments that mean something |

Chapters build on each other. Do them in order.

:::reflect id=why
Before you start: in two or three sentences, why do you think "building it yourself from the level below" produces better understanding than reading a clear explanation of the same thing?
---
There is no single right answer, but here is one that matters for this course. An explanation tells you what is true; building tells you what is *necessary*. When you implement backprop yourself you find out which details can be changed freely and which ones break everything (forgetting to accumulate a gradient, summing over the wrong axis). That map of "what breaks when" is what you later use to debug: a symptom in a real training run points you to the small set of mistakes that produce it. Reading gives you the facts; building gives you the failure modes.
:::
`,t=`# Backprop from scratch
> A neural network is a mathematical expression. Training it means asking one question of every number in it: if I nudge you, what happens to the loss?

## The only idea

Everything in deep learning rests on one quantity: the derivative of a single output (the loss) with respect to every input and parameter. If you know, for each weight, whether increasing it makes the loss go up or down and how strongly, you can improve the network by nudging every weight a little in the helpful direction. That is all training is.

So forget neural networks for a moment. The derivative of \`f\` at \`x\` answers: *if I increase \`x\` by a tiny amount \`h\`, how much does \`f(x)\` change, per unit of \`h\`?*

\`\`\`
df/dx  ≈  (f(x + h) - f(x)) / h        for small h
\`\`\`

You can measure this for any function without knowing any calculus. Do that first.

:::code id=numgrad title="Measure a derivative"
Write \`deriv(f, x, h=1e-5)\` that returns the numerical derivative of \`f\` at \`x\` using the **central difference** \`(f(x+h) - f(x-h)) / (2h)\`. It is much more accurate than the one-sided version, for the same cost, and you will use it for the rest of the course to check your gradients.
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
Evaluate \`f\` twice: once slightly to the right of \`x\`, once slightly to the left. Divide the difference by the distance between those two points, which is \`2 * h\`.
--- debrief
The one-sided difference has error proportional to \`h\`; the central difference has error proportional to \`h²\`, because the first-order error terms on the two sides cancel. This is why every gradient checker uses it. Also notice the second print: the derivative at \`x = 2/3\` is 0. That is the bottom of the parabola. "Derivative is zero" is what "nothing left to improve locally" looks like.
:::

## Several inputs, and the chain rule

With more than one input, you ask the same question of each input separately, holding the others fixed.

:::predict id=local
\`L = a * b + c\` with \`a = 2\`, \`b = -3\`, \`c = 10\`. What is \`dL/da\`: how much does \`L\` change per unit increase in \`a\`?
- [ ] \`2\`
- [x] \`-3\`
- [ ] \`10\`
- [ ] \`-6\`
---
Nudge \`a\` by \`h\`: \`L\` becomes \`(a + h) * b + c = L + h * b\`. So the rate is \`b = -3\`. Remember this pattern for multiplication: **the gradient of one input is the value of the other input**. And for addition, \`dL/dc = 1\`: a plus node just passes change through.
:::

Now the part that makes it all work. Real expressions are long chains. If \`x\` affects \`y\`, and \`y\` affects \`z\`, then the effect of \`x\` on \`z\` is the product of the two local effects:

\`\`\`
dz/dx = dz/dy * dy/dx
\`\`\`

"If a car travels twice as fast as a bicycle, and the bicycle is four times as fast as a walking man, then the car is 2 × 4 = 8 times as fast as the man." That is the entire chain rule.

:::predict id=chain
You are told \`dz/dy = 2\` and \`dy/dx = -3\`. You increase \`x\` by \`0.01\`. Approximately how does \`z\` change?
- [ ] increases by 0.06
- [x] decreases by 0.06
- [ ] decreases by 0.01
- [ ] decreases by 0.03
---
\`dz/dx = 2 × (-3) = -6\`, so a nudge of \`+0.01\` in \`x\` changes \`z\` by about \`-6 × 0.01 = -0.06\`. This is how you should read every gradient from now on: *sensitivity*. A gradient of \`-6\` on a weight means "increase me a little and the loss drops six times as fast as I move".
:::

## The plan: a \`Value\` that remembers where it came from

Backpropagation is the chain rule applied mechanically, from the output backward. To automate it, wrap every number in an object that knows:

- its \`data\` (the number)
- its \`grad\`: the derivative of the *final output* with respect to this value (0 until computed)
- its \`_prev\`: the values it was computed from
- its \`_backward\`: a small function that knows how to push this node's gradient to its inputs

Each operation only needs to know its own **local** derivative. For \`out = a + b\`: \`d out/d a = 1\`. For \`out = a * b\`: \`d out/d a = b\`. The chain rule says: *my input's gradient gets my local derivative times my own gradient*.

\`\`\`python
def __add__(self, other):
    out = Value(self.data + other.data, (self, other))
    def _backward():
        self.grad  += 1.0 * out.grad     # local derivative (1) times the gradient flowing in from above
        other.grad += 1.0 * out.grad
    out._backward = _backward
    return out
\`\`\`

Read that closure until it is obvious. \`out.grad\` is "how much the final output cares about \`out\`". Multiply by "how much \`out\` cares about \`self\`". The result is "how much the final output cares about \`self\`" via this path.

:::code id=ops title="Write the local derivatives"
\`__add__\` is done. Write the \`_backward\` closures for \`__mul__\` and \`tanh\`. (\`backward()\` at the bottom is given; you will write it yourself in the next exercise.)

The derivative of \`tanh(x)\` is \`1 - tanh(x)²\`.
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
Every \`_backward\` has the same form: \`input.grad += (local derivative) * out.grad\`. Only the local derivative changes from op to op.
--- hint
For \`out = self * other\`, the local derivative with respect to \`self\` is \`other.data\`, and with respect to \`other\` it is \`self.data\`.
--- hint
For tanh you already have \`t = math.tanh(self.data)\` in the closure's scope. The local derivative is \`1 - t**2\`.
--- debrief
Look at what you did *not* have to do: you never derived the gradient of the whole expression. Each op knows only its own tiny derivative, and the chain rule composes them. This locality is why autograd scales to networks with billions of parameters: adding a new op means writing one forward line and one backward line.
:::

:::predict id=accumulate
Suppose every \`_backward\` used \`=\` instead of \`+=\`. For \`b = a + a\`, what would \`a.grad\` be after \`b.backward()\`?
- [ ] 0
- [x] 1
- [ ] 2
- [ ] It would raise an error
---
The correct answer for \`d(a + a)/da\` is 2, but with \`=\` the second assignment overwrites the first and you get 1. No error, just a wrong gradient. Whenever a value is used in more than one place, the gradients from all its uses must **add** (this is the multivariate chain rule: total effect = sum over paths). In a real network every weight is used by every example in the batch, so this matters everywhere. It is also why you must reset gradients to zero between training steps, a bug you will meet in the next chapter.
:::

## The order matters

A node's \`_backward\` pushes its \`grad\` to its inputs. That only makes sense once the node's own \`grad\` is *complete*: once every node that uses it has already pushed its contribution. So you must process nodes in an order where each node comes after everything that depends on it.

That is a **topological order** of the expression graph, reversed: output first, inputs last.

:::code id=backward title="Write backward()"
Write \`backward()\`: build a topological ordering of all nodes that \`self\` depends on, set \`self.grad = 1.0\` (the output's derivative with respect to itself), then call \`_backward()\` on each node from the output back to the leaves.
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
Topological sort by depth-first search: to add a node to the list, first (recursively) add all of its \`_prev\` nodes, then append the node itself. Keep a \`visited\` set so each node is added once.
--- hint
That list has leaves first and \`self\` last. You want the opposite order for backprop: iterate over \`reversed(topo)\`.
--- hint
Do not forget the seed: \`self.grad = 1.0\` before the loop. Without it every gradient is 0 times something.
--- debrief
This function, about ten lines, is backpropagation. Notice its cost: every node's \`_backward\` runs exactly once, and each does about as much work as the forward op did. So **one backward pass costs about the same as one forward pass and gives you the gradient with respect to every input at once**. Hold on to that fact; the next card asks you why it matters.
:::

:::reflect id=cost
You could also get the gradient numerically: nudge each parameter in turn and re-run the forward pass (your \`deriv\` from the first exercise). A network has \`n\` parameters. Compare the cost of the numerical approach with backprop, and say what that means for a model with a billion parameters.
---
The numerical gradient needs at least one extra forward pass *per parameter*: \`n + 1\` forward passes (or \`2n\` with central differences). Backprop needs one forward pass and one backward pass of about the same cost, regardless of \`n\`. For a billion-parameter model that is the difference between ~2 passes and ~1,000,000,000 passes per training step: backprop is what makes deep learning computationally possible at all. This is "reverse-mode" differentiation, and it is efficient precisely because there is *one* output (the scalar loss) and many inputs. Numerical gradients are still valuable, but only as a slow, trustworthy check on a few entries of a gradient you computed by backprop.
:::

## Finish the engine

Two things are missing for real use: more operations, and the ability to mix \`Value\`s with plain numbers (\`a + 1\`, \`2 * a\`).

You do not need a \`_backward\` for everything. Subtraction is addition of a negation; division is multiplication by a power of -1. Build the new ops from old ones wherever you can, and they get correct gradients for free.

:::code id=full title="Complete Value"
Add to the class below:

- \`__pow__(self, k)\` for a constant number \`k\` (local derivative: \`k * x**(k-1)\`)
- \`exp(self)\` (local derivative: \`exp(x)\` itself)
- \`__neg__\`, \`__sub__\`, \`__truediv__\` built from existing ops
- \`__radd__\`, \`__rmul__\`, \`__rsub__\`, \`__rtruediv__\` so that \`2 * a\`, \`1 + a\`, \`1 - a\` and \`1 / a\` work

The first line of \`__add__\` and \`__mul__\` already wraps plain numbers into \`Value\`s.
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
\`__pow__\` and \`exp\` need real \`_backward\` closures, following the same pattern as \`tanh\`. Everything else is a one-liner in terms of existing ops, e.g. \`def __neg__(self): return self * -1\`.
--- hint
\`__sub__\`: \`self + (-other)\`. \`__truediv__\`: \`self * other**-1\`. But careful: \`other\` may be a plain number in \`__truediv__\`. \`2**-1\` works on plain numbers and \`Value.__pow__\` works on Values, so \`other**-1\` is fine in both cases.
--- hint
Python calls \`a.__rmul__(2)\` when it sees \`2 * a\` and \`int\` does not know how to multiply by a \`Value\`. So \`__rmul__(self, other)\` is just \`self * other\`. For \`__rsub__(self, other)\` you want \`other - self\`, which is \`(-self) + other\`.
--- debrief
You now have a complete scalar autograd engine: the same design as PyTorch's, minus tensors. Notice the "hand-written tanh" test: the same function, written as one op or decomposed into five, gives the same gradient. **The granularity of your ops is a choice.** You can fuse any sub-expression into a single op as long as you can write its local derivative. Frameworks fuse for speed and numerical stability (you will see \`softmax\` + \`log\` + \`nll\` fused into one \`cross_entropy\` in chapter 3).
:::

## Trust, but verify

You will write many backward passes in this course. Every one of them can be checked against the numerical derivative. Make this a reflex: nobody, at any level of experience, trusts a hand-written gradient that has not been checked.

:::code id=verify title="Break it and catch it"
\`Value\` (complete) is preloaded. This cell compares backprop against the numerical gradient for an expression with two inputs. Run it. Then go and **introduce a bug**: paste the \`Value\` class from your last exercise into this cell, change one \`+=\` to \`=\`, or one local derivative, and confirm the check catches it.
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
- Gradients **accumulate** (\`+=\`) when a value is used more than once.
- One backward pass costs about one forward pass and yields all gradients.
- Any backward pass can and should be verified numerically.

Next: put neurons on top of this engine and train something.
`,n=`# Neurons and the training loop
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

You have an engine that differentiates any expression built from \`+\`, \`*\`, \`tanh\` and friends. A neural network is just a particular family of such expressions, with some of the leaf values designated as *parameters* that we are allowed to change.

The basic unit is the neuron:

\`\`\`
out = tanh(w1*x1 + w2*x2 + ... + wn*xn + b)
\`\`\`

A weighted sum of the inputs, plus a bias, squashed by a nonlinearity. The weights say how much each input matters and in which direction; the bias shifts the threshold; the \`tanh\` keeps the output in (-1, 1) and, crucially, makes the function non-linear. Without the nonlinearity, stacking layers would be pointless: a composition of linear functions is one linear function.

A **layer** is a list of neurons that all look at the same inputs. A **multi-layer perceptron** (MLP) is a sequence of layers, each feeding the next.

:::code id=mlp title="Neuron, Layer, MLP"
Your \`Value\` class from chapter 1 is preloaded (\`Value\`, \`math\`, \`random\`). Build the three classes:

- \`Neuron(nin)\`: \`nin\` weights, each \`Value(random.uniform(-1, 1))\`, and a bias \`Value(0.0)\`. Calling \`n(x)\` with a list \`x\` of \`nin\` numbers or Values returns one \`Value\`: \`tanh(w·x + b)\`. \`n.parameters()\` returns the list of weights followed by the bias.
- \`Layer(nin, nout)\`: \`nout\` neurons. Calling it returns a list of \`nout\` Values, or the single \`Value\` itself if \`nout == 1\`.
- \`MLP(nin, nouts)\`: \`nouts\` is a list of layer sizes, e.g. \`MLP(3, [4, 4, 1])\`. Calling it feeds \`x\` through all layers.

\`Layer\` and \`MLP\` also need \`parameters()\`, returning a flat list of all their parameters.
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
In \`Neuron.__call__\`: \`sum((wi * xi for wi, xi in zip(self.w, x)), self.b)\` starts the sum at the bias and adds each product. Then call \`.tanh()\` on the result.
--- hint
\`Layer\` holds \`self.neurons = [Neuron(nin) for _ in range(nout)]\`, and its parameters are a flattened list: \`[p for n in self.neurons for p in n.parameters()]\`.
--- hint
For \`MLP\`, make the size list \`[nin] + nouts\`, and build one \`Layer(sizes[i], sizes[i+1])\` for each consecutive pair. In \`__call__\`, loop: \`x = layer(x)\`.
--- debrief
41 numbers, and one call produces an expression graph with a few hundred nodes. A modern language model is this same structure with more parameters and with tensors instead of scalars. There is no other ingredient.
:::

## What "learning" means

We have a tiny dataset: four inputs, and the output we would like for each.

\`\`\`python
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]
\`\`\`

To improve the network we first need a single number that measures how wrong it is: the **loss**. Here we use the sum of squared errors, \`loss = Σ (prediction - target)²\`. It is zero only when every prediction is exactly right, and grows as predictions drift away.

Now the loss is one more expression, built on top of the network, and its leaves include the 41 parameters. Call \`loss.backward()\` and every parameter gets a \`grad\`: how the loss changes if that parameter increases.

:::predict id=sign
After \`loss.backward()\`, a weight has \`w.data = 0.5\` and \`w.grad = -2.0\`. We want the loss to go **down**. What should we do to \`w\`?
- [x] Increase it
- [ ] Decrease it
- [ ] Set it to \`-2.0\`
- [ ] It depends on the sign of \`w.data\`
---
A gradient of \`-2.0\` means: increasing \`w\` *decreases* the loss (by about 2 per unit). So we increase \`w\`. The update rule \`w.data -= lr * w.grad\` handles both signs: you always step **against** the gradient, because the gradient points in the direction of increasing loss. Getting this sign wrong (writing \`+=\`) gives gradient *ascent*, a loss that climbs steadily, and is one of the first things to check when a loss goes up from step one.
:::

One training step is therefore:

1. **Forward**: compute predictions and the loss.
2. **Zero the gradients**: set every \`p.grad = 0.0\`, because \`backward()\` accumulates with \`+=\`.
3. **Backward**: \`loss.backward()\`.
4. **Update**: \`p.data -= lr * p.grad\` for every parameter.

The small number \`lr\` is the **learning rate**: how far to step. The gradient is only valid locally (it describes an infinitesimal nudge), so the step has to be small enough that it is still roughly true at the place you land.

:::code id=train title="Write the training loop"
\`Value\`, \`Neuron\`, \`Layer\`, \`MLP\` are preloaded. Write \`train(model, xs, ys, steps, lr)\`:

- run \`steps\` iterations of gradient descent with the sum-of-squared-errors loss
- return a list of \`steps\` floats: \`losses[i]\` is the loss at step \`i\`, measured **before** that step's update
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
Forward: \`preds = [model(x) for x in xs]\`, then \`loss = sum(((p - y)**2 for p, y in zip(preds, ys)), Value(0.0))\`.
--- hint
Before \`loss.backward()\`, loop over \`model.parameters()\` and set \`p.grad = 0.0\`.
--- hint
Update the \`.data\` of each parameter, not the parameter object: \`p.data -= lr * p.grad\`. Append \`loss.data\` (a float) to \`losses\`.
--- debrief
You trained a neural network on an engine you wrote. In PyTorch the same loop reads \`loss = ...; optimizer.zero_grad(); loss.backward(); optimizer.step()\`: now you know what each of those four calls does, line for line.
:::

## Break it

A training loop has very few lines, so it has very few ways to be wrong, and each has a recognizable signature. Learn the signatures by causing them.

:::predict id=nozero
You delete the "zero the gradients" step. Everything else is unchanged. What happens?
- [ ] An error is raised on the second step
- [ ] Nothing changes: gradients are overwritten by each \`backward()\` anyway
- [x] Training still "runs", but each step uses the sum of all gradients so far, so it overshoots and is erratic
- [ ] The loss stays exactly constant
---
\`backward()\` uses \`+=\`, so without zeroing, \`p.grad\` after step \`k\` holds the *sum of the gradients from steps 1..k*. The update direction is polluted by stale gradients from old parameter values, and the effective step size grows as the sum grows. On an easy problem like this one it may still stumble to a low loss, which is exactly what makes this bug dangerous: it does not crash, it just trains worse. Karpathy made this very mistake on camera in his micrograd lecture, and it is on his list of the most common neural net bugs.
:::

:::code id=break title="Three ways to ruin a training loop"
A correct loop is below (\`MLP\` is preloaded). Run it once to see the healthy curve, then try each experiment, **predicting the shape of the loss curve before you run**:

1. Comment out the zero-grad line.
2. Flip the update sign to \`+=\`.
3. Set \`lr = 1.0\`. Then \`lr = 0.0005\`.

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
| Loss jumps around or explodes, possibly to a plateau | Learning rate too high (with \`tanh\`, the neurons saturate at ±1 and gradients vanish, so it can get *stuck* rather than blow up) |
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
`,r='# Tensors and matrix gradients\n> The same backprop, done to whole arrays at once. The shapes will tell you the answer, if you learn to listen to them.\n\n:::lib id=numgrad\nimport numpy as np\n\ndef numerical_grad(f, x, h=1e-5):\n    g = np.zeros_like(x)\n    for i in np.ndindex(*x.shape):\n        old = x[i]\n        x[i] = old + h; fp = f()\n        x[i] = old - h; fm = f()\n        x[i] = old\n        g[i] = (fp - fm) / (2 * h)\n    return g\n:::\n\n:::lib id=ce\nimport numpy as np\n\ndef softmax_cross_entropy(logits, y):\n    z = logits - logits.max(axis=1, keepdims=True)\n    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))\n    n = len(y)\n    loss = -logp[np.arange(n), y].mean()\n    dlogits = np.exp(logp)\n    dlogits[np.arange(n), y] -= 1\n    return loss, dlogits / n\n:::\n\n## Why arrays\n\nYour scalar engine made one Python object per number. A real network does the same arithmetic, but organized into arrays, so that a whole layer for a whole batch of examples is a single matrix multiplication executed by optimized code:\n\n```python\nh = np.tanh(X @ W + b)     # X: (N, D) batch of inputs   W: (D, H)   b: (H,)   h: (N, H)\n```\n\nNothing conceptual changes. Backprop is still the chain rule with local derivatives. What changes is that you must now get the *bookkeeping of shapes* right, and that is where most real bugs live. So this chapter is about two skills: reading shapes, and deriving the backward pass of array operations.\n\n## Broadcasting: the rule\n\nWhen NumPy (or PyTorch) combines two arrays of different shapes, it:\n\n1. lines the shapes up **from the right**\n2. treats a missing dimension as size 1\n3. requires each pair of dimensions to be **equal, or one of them to be 1**; size-1 dimensions are stretched (copied) to match\n\n```\n(4, 3) + (3,)   ->  (4, 3) + (1, 3)  ->  (4, 3)     the vector is added to every row\n(4, 3) + (4, 1) ->  (4, 3)                           the column is added to every column\n```\n\n:::predict id=bc1\n`A` has shape `(4, 3)` and `v` has shape `(4,)`. What does `A + v` do?\n- [ ] Adds `v` to every column, giving `(4, 3)`\n- [ ] Adds `v` to every row, giving `(4, 3)`\n- [x] Raises an error\n- [ ] Gives shape `(4, 4, 3)`\n---\nLine up from the right: `(4, 3)` against `(4,)` compares 3 with 4. They are not equal and neither is 1, so it is an error. To add `v` down the columns you must make it a column: `v[:, None]` or `v.reshape(4, 1)`. An error is the *good* outcome. The dangerous case is the next one.\n:::\n\n:::predict id=bc2\n`N` is a `(27, 27)` matrix of counts. You want each **row** to sum to 1, so you write `P = N / N.sum(axis=1)`. What happens?\n- [ ] It works: every row of `P` sums to 1\n- [ ] It raises a shape error\n- [x] It runs without error, but normalizes the wrong way: rows of `P` do not sum to 1\n- [ ] Every entry of `P` becomes the same value\n---\n`N.sum(axis=1)` has shape `(27,)`. Broadcasting aligns it from the right, so it is treated as a **row** `(1, 27)`: entry `P[i, j]` is divided by the sum of row `j`, not row `i`. Because the matrix is square, nothing complains. The fix is `N.sum(axis=1, keepdims=True)`, shape `(27, 1)`, a column. This is the bug Karpathy singles out in his bigram lecture, and the lesson generalizes: **after any reduction that feeds a broadcast, check the shape, and prefer `keepdims=True`.**\n:::\n\n## A tool before anything else: the gradient checker\n\nYou are about to write backward passes for array operations. You need a way to know whether they are right. Generalize `deriv` from chapter 1 to arrays: nudge each entry in turn.\n\n:::code id=gradcheck title="Numerical gradient for arrays"\nWrite `numerical_grad(f, x, h=1e-5)`.\n\n- `x` is a NumPy float array of any shape.\n- `f` is a function of **no arguments** that returns a scalar; it reads `x` (a closure). You measure how `f()` changes as you modify entries of `x` **in place**.\n- Return an array of the same shape as `x` whose entry `i` is the central-difference derivative of `f` with respect to `x[i]`.\n- Restore every entry: `x` must be unchanged when you return.\n\n`np.ndindex(*x.shape)` iterates over all index tuples of an array of any dimension.\n--- starter\nimport numpy as np\n\ndef numerical_grad(f, x, h=1e-5):\n    g = np.zeros_like(x)\n    ...\n    return g\n\n\nx = np.array([[1.0, 2.0], [3.0, 4.0]])\nprint(numerical_grad(lambda: (x**2).sum(), x))   # should be 2x\n--- tests\nimport numpy as np\n_x = np.random.RandomState(0).randn(3, 4)\n_x0 = _x.copy()\n_g = numerical_grad(lambda: (_x**2).sum(), _x)\nassert _g is not None and _g.shape == (3, 4), "should return an array with the same shape as x"\nassert np.array_equal(_x, _x0), "x was modified: after measuring each entry you must restore its original value exactly (save `old = x[i]` and assign it back; do not rely on `x[i] += h; x[i] -= 2*h; x[i] += h`, which accumulates floating-point error)"\nassert np.allclose(_g, 2 * _x0, atol=1e-7), f"gradient of sum(x^2) should be 2x. Max error: {abs(_g - 2*_x0).max():.2e}"\n_v = np.random.RandomState(1).randn(5)\n_g = numerical_grad(lambda: np.sin(_v).prod(), _v)\n_want = np.array([np.cos(_v[i]) * np.prod(np.delete(np.sin(_v), i)) for i in range(5)])\nassert np.allclose(_g, _want, atol=1e-7), "wrong gradient on a 1-D input"\n_t = np.ones((2, 2, 2))\nassert np.allclose(numerical_grad(lambda: (3 * _t).sum(), _t), 3), "should work for arrays of any dimension (use np.ndindex)"\n--- solution\nimport numpy as np\n\ndef numerical_grad(f, x, h=1e-5):\n    g = np.zeros_like(x)\n    for i in np.ndindex(*x.shape):\n        old = x[i]\n        x[i] = old + h\n        fp = f()\n        x[i] = old - h\n        fm = f()\n        x[i] = old\n        g[i] = (fp - fm) / (2 * h)\n    return g\n--- hint\nLoop `for i in np.ndindex(*x.shape):`. Inside, `i` is an index tuple, so `x[i]` reads and writes one entry.\n--- hint\nFor each entry: save `old = x[i]`; set `x[i] = old + h` and call `f()`; set `x[i] = old - h` and call `f()`; set `x[i] = old`; store `(fp - fm) / (2 * h)`.\n--- debrief\nThis function is slow (two forward passes per entry) and that is fine: its job is to be obviously correct. Rules of thumb for using it: check in float64, on tiny shapes (a 3×4 weight matrix is as good as a 300×400 one), and expect agreement to about 1e-7 or better. Agreement to only 1e-2 or 1e-3 is not "close enough": it almost always means one term of the gradient is missing.\n:::\n\n## The backward pass of a linear layer\n\nThe central operation of deep learning is `Y = X @ W + b`. Given `dY` (the gradient of the loss with respect to `Y`, same shape as `Y`), we need `dX`, `dW` and `db`.\n\nYou can derive it the honest way, once. Take the smallest case, write out one entry: `Y[n, m] = Σ_d X[n, d] * W[d, m] + b[m]`. The weight `W[d, m]` appears in `Y[n, m]` for every example `n`, multiplied by `X[n, d]`. So, summing its contributions (gradients accumulate!):\n\n```\ndW[d, m] = Σ_n X[n, d] * dY[n, m]          which is exactly   dW = X.T @ dY\n```\n\nDo that once on paper for `dX`. After that, use the trick that experienced people use.\n\n**The shape trick.** `dW` must have the same shape as `W`: `(D, M)`. The gradient of a product involves the *other* factor (`X`, shape `(N, D)`) and the incoming gradient (`dY`, shape `(N, M)`). There is exactly one way to matrix-multiply those two into a `(D, M)` result: `X.T @ dY`. The shapes force the answer.\n\nFor the bias: `b` of shape `(M,)` was broadcast, copied to every one of the `N` rows. A value that is used `N` times receives `N` gradients, and they add. So **the backward pass of a broadcast is a sum** over the broadcast dimension.\n\n:::code id=linear title="Backward through a linear layer"\nWrite `linear_backward(dY, X, W, b)` for the forward pass `Y = X @ W + b`, returning `(dX, dW, db)`.\n\nShapes: `X (N, D)`, `W (D, M)`, `b (M,)`, `Y` and `dY (N, M)`. Each gradient has the shape of the thing it is the gradient of.\n--- setup\n#use: numgrad\n--- starter\nimport numpy as np\n\ndef linear_backward(dY, X, W, b):\n    dX = ...\n    dW = ...\n    db = ...\n    return dX, dW, db\n\n\n# check yourself against the numerical gradient (numerical_grad is preloaded)\nrng = np.random.RandomState(0)\nX, W, b = rng.randn(5, 3), rng.randn(3, 4), rng.randn(4)\nT = rng.randn(5, 4)\nloss = lambda: ((X @ W + b) * T).sum()   # for this loss, dY is simply T\ndX, dW, db = linear_backward(T, X, W, b)\nfor name, analytic, arr in [("dX", dX, X), ("dW", dW, W), ("db", db, b)]:\n    print(name, "max error:", abs(analytic - numerical_grad(loss, arr)).max())\n--- tests\nimport numpy as np\n_r = np.random.RandomState(3)\n_X, _W, _b, _T = _r.randn(6, 3), _r.randn(3, 4), _r.randn(4), _r.randn(6, 4)\n_f = lambda: (np.tanh(_X @ _W + _b) * _T).sum()\n_dY = (1 - np.tanh(_X @ _W + _b)**2) * _T\n_out = linear_backward(_dY, _X, _W, _b)\nassert isinstance(_out, tuple) and len(_out) == 3, "return a tuple (dX, dW, db)"\n_dX, _dW, _db = _out\nfor _n, _g, _a in [("dX", _dX, _X), ("dW", _dW, _W), ("db", _db, _b)]:\n    assert hasattr(_g, "shape") and _g.shape == _a.shape, f"{_n} must have the shape of the array it is the gradient of, {_a.shape}; got {getattr(_g, \'shape\', type(_g).__name__)}"\n    _e = abs(_g - numerical_grad(_f, _a)).max()\n    assert _e < 1e-6, f"{_n} disagrees with the numerical gradient (max error {_e:.2e})"\n--- solution\nimport numpy as np\n\ndef linear_backward(dY, X, W, b):\n    dX = dY @ W.T\n    dW = X.T @ dY\n    db = dY.sum(axis=0)\n    return dX, dW, db\n--- hint\n`dW` has shape `(D, M)`. You have `X` with shape `(N, D)` and `dY` with shape `(N, M)`. Which product, with which transpose, gives `(D, M)`?\n--- hint\n`dX` has shape `(N, D)`; build it from `dY (N, M)` and `W (D, M)`.\n--- hint\n`b` was broadcast across the `N` rows of the batch, so its gradient is the sum of `dY` over that axis: `dY.sum(axis=0)`.\n--- debrief\nThree lines: `dX = dY @ W.T`, `dW = X.T @ dY`, `db = dY.sum(0)`. You will type them so often that they become reflex. Two ideas to keep: (1) **the gradient has the shape of the variable**, and that constraint usually determines the formula; (2) **broadcast forward ⇒ sum backward** (and, symmetrically, sum forward ⇒ broadcast backward).\n:::\n\n## Softmax and cross-entropy\n\nA classifier outputs one number per class, the **logits**. To turn logits into a probability distribution we exponentiate (making everything positive) and normalize (making it sum to 1). That is **softmax**:\n\n```\np_i = exp(z_i) / Σ_j exp(z_j)\n```\n\nThe loss for one example whose correct class is `y` is the **negative log-likelihood**: `-log p_y`. If the model gives the correct class probability 1, the loss is 0. If it gives it a small probability, the loss is large. Averaged over a batch, this is the **cross-entropy loss**, the loss used by essentially every classifier and every language model.\n\nTwo facts about it are worth more than the formula.\n\n**Fact 1: it must be computed carefully.** `exp(1000)` overflows to `inf`, and `inf / inf` is `nan`. Softmax does not change if you subtract a constant from all logits (the constant cancels in the ratio), so subtract the row maximum first: the largest exponent becomes `exp(0) = 1` and nothing can overflow. Then compute log-probabilities directly as `z - log(Σ exp(z))` rather than taking `log` of a probability that may have underflowed to 0.\n\n**Fact 2: its gradient is beautiful.** Predict it.\n\n:::predict id=cegrad\nFor a single example, the model outputs probabilities `p = [0.7, 0.2, 0.1]` and the correct class is index 1. What is the gradient of the loss `-log p[1]` with respect to the three **logits**?\n- [ ] `[0, -5, 0]`\n- [ ] `[0.7, 0.2, 0.1]`\n- [x] `[0.7, -0.8, 0.1]`\n- [ ] `[-0.7, 0.8, -0.1]`\n---\nThe gradient with respect to the logits is `p - onehot(y)`: the probabilities, with 1 subtracted at the correct class. Read it as a force on each logit. The correct class has gradient `-0.8`: gradient descent will push its logit **up**, with strength proportional to how far its probability is from 1. Every wrong class gets pushed **down** in proportion to the probability the model wrongly gave it. The entries sum to zero: probability mass is only moved around. When the model is confidently right, `p ≈ onehot(y)` and the gradient vanishes. (`[0, -5, 0]` is the gradient with respect to the *probabilities*, `-1/p_y`; the softmax\'s own backward pass turns it into the simple form.)\n:::\n\n:::code id=softmax title="Stable softmax cross-entropy, with its gradient"\nWrite `softmax_cross_entropy(logits, y)`:\n\n- `logits`: `(N, C)` float array. `y`: `(N,)` integer array of correct classes.\n- Return `(loss, dlogits)`: the **mean** negative log-likelihood over the batch, and its gradient with respect to `logits` (shape `(N, C)`).\n- It must be numerically stable: logits of ±1000 must not produce `nan` or `inf`.\n\nTo pick out the log-probability of the correct class in every row: `logp[np.arange(N), y]`.\n--- setup\n#use: numgrad\n--- starter\nimport numpy as np\n\ndef softmax_cross_entropy(logits, y):\n    ...\n    return loss, dlogits\n\n\nlogits = np.array([[2.0, 1.0, 0.1], [0.0, 0.0, 0.0]])\ny = np.array([0, 2])\nloss, dlogits = softmax_cross_entropy(logits, y)\nprint(loss)       # for all-zero logits over 3 classes, the loss of that row is log(3) = 1.0986\nprint(dlogits)\n--- tests\nimport numpy as np\n_out = softmax_cross_entropy(np.zeros((5, 10)), np.arange(5))\nassert isinstance(_out, tuple) and len(_out) == 2, "return a tuple (loss, dlogits)"\nassert abs(_out[0] - np.log(10)) < 1e-9, f"all-zero logits over 10 classes means a uniform prediction, so the loss must be log(10) = 2.3026; got {_out[0]}"\n_r = np.random.RandomState(0)\n_L, _y = _r.randn(6, 5) * 2, _r.randint(0, 5, 6)\n_loss, _d = softmax_cross_entropy(_L, _y)\n_p = np.exp(_L) / np.exp(_L).sum(1, keepdims=True)\nassert abs(_loss - (-np.log(_p[np.arange(6), _y]).mean())) < 1e-9, "loss value is wrong: it should be the MEAN over the batch of -log(probability of the correct class)"\nassert _d.shape == (6, 5), f"dlogits must have the shape of logits, (6, 5); got {_d.shape}"\n_e = abs(_d - numerical_grad(lambda: softmax_cross_entropy(_L, _y)[0], _L)).max()\nassert _e < 1e-6, f"dlogits disagrees with the numerical gradient (max error {_e:.2e}). It should be (p - onehot(y)) / N. Did you divide by N for the mean?"\n_big = np.array([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 0.0]])\n_lb, _db = softmax_cross_entropy(_big, np.array([0, 0]))\nassert np.isfinite(_lb) and np.all(np.isfinite(_db)), f"logits of ±1000 gave loss={_lb}: not numerically stable. Subtract the row max before exponentiating, and compute log-probabilities as z - log(sum(exp(z)))."\nassert abs(_lb - 1000.0) < 1e-6, f"for those extreme logits the loss should be 1000.0 (row 0 is right with p≈1: loss 0; row 1 is wrong by a margin of 2000: loss 2000), got {_lb}"\nassert np.array_equal(_L, _r.__class__(0).randn(6, 5) * 2), "do not modify the `logits` array in place"\n--- solution\nimport numpy as np\n\ndef softmax_cross_entropy(logits, y):\n    z = logits - logits.max(axis=1, keepdims=True)\n    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))\n    n = len(y)\n    loss = -logp[np.arange(n), y].mean()\n    dlogits = np.exp(logp)\n    dlogits[np.arange(n), y] -= 1\n    dlogits /= n\n    return loss, dlogits\n--- hint\nStability: `z = logits - logits.max(axis=1, keepdims=True)`, then `logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))`. Note `keepdims=True` both times.\n--- hint\nLoss: `-logp[np.arange(N), y].mean()`.\n--- hint\nGradient: start from the probabilities `np.exp(logp)`, subtract 1 at the positions `[np.arange(N), y]`, and divide everything by `N` because the loss is a mean over `N` examples.\n--- debrief\nThis function is `F.cross_entropy` in PyTorch. Three things to carry with you. (1) The gradient `(p - y) / N` is why softmax and cross-entropy are always fused into one op: separately, each has an awkward and unstable derivative; together, a subtraction. (2) The loss for a uniform prediction over `C` classes is `log(C)`. You will use that number constantly as a sanity check. (3) The `/ N` matters: forget it and your effective learning rate silently scales with batch size.\n:::\n\n## Put it together: a network with no autograd\n\nNow train a two-layer network on a problem a linear model cannot solve: three interleaved spirals. You write the entire backward pass by hand, by walking the forward pass in reverse, one line at a time.\n\nThe forward pass:\n\n```python\nh      = np.tanh(X @ W1 + b1)       # (N, H)\nlogits = h @ W2 + b2                # (N, C)\nloss, dlogits = softmax_cross_entropy(logits, y)\n```\n\nThe backward pass visits the same lines bottom to top. You have every piece: `softmax_cross_entropy` gives you `dlogits`; a linear layer you just did; and `tanh` is elementwise with local derivative `1 - h²`.\n\n:::code id=spiral title="Train an MLP by hand"\n`softmax_cross_entropy` and `numerical_grad` are preloaded. Complete `loss_and_grads`. The training loop below it is given.\n--- setup\n#use: numgrad\n#use: ce\n--- starter\nimport numpy as np\nimport lab\n\ndef spiral(n=100, classes=3, seed=0):\n    rng = np.random.RandomState(seed)\n    X = np.zeros((n * classes, 2)); y = np.zeros(n * classes, dtype=int)\n    for k in range(classes):\n        r = np.linspace(0.0, 1.0, n)\n        t = np.linspace(k * 4, (k + 1) * 4, n) + rng.randn(n) * 0.2\n        X[k * n:(k + 1) * n] = np.c_[r * np.sin(t), r * np.cos(t)]\n        y[k * n:(k + 1) * n] = k\n    return X, y\n\n\ndef loss_and_grads(p, X, y):\n    """p is a dict with W1 (D, H), b1 (H,), W2 (H, C), b2 (C,). Returns (loss, grads) where\n    grads is a dict with the same keys and shapes."""\n    # forward\n    h = np.tanh(X @ p["W1"] + p["b1"])\n    logits = h @ p["W2"] + p["b2"]\n    loss, dlogits = softmax_cross_entropy(logits, y)\n    # backward: your code\n    grads = {"W1": ..., "b1": ..., "W2": ..., "b2": ...}\n    return loss, grads\n\n\nX, y = spiral()\nlab.scatter(X[:, 0], X[:, 1], c=y, title="the data")\n\nrng = np.random.RandomState(1)\nH = 64\np = {"W1": rng.randn(2, H), "b1": np.zeros(H), "W2": rng.randn(H, 3) * 0.1, "b2": np.zeros(3)}\nlosses = []\nfor step in range(3000):\n    loss, grads = loss_and_grads(p, X, y)\n    for k in p:\n        p[k] -= 1.0 * grads[k]\n    losses.append(loss)\n\npred = (np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]).argmax(axis=1)\nacc = (pred == y).mean()\nprint(f"first loss {losses[0]:.4f} (log 3 = {np.log(3):.4f})   final loss {losses[-1]:.4f}   accuracy {acc:.3f}")\nlab.plot(losses, title="loss", xlabel="step")\n--- tests\nimport numpy as np\n_r = np.random.RandomState(5)\n_p = {"W1": _r.randn(2, 4), "b1": _r.randn(4) * 0.1, "W2": _r.randn(4, 3), "b2": _r.randn(3) * 0.1}\n_X, _y = _r.randn(7, 2), _r.randint(0, 3, 7)\n_loss, _g = loss_and_grads(_p, _X, _y)\nfor _k in ["W2", "b2", "W1", "b1"]:\n    assert hasattr(_g[_k], "shape") and _g[_k].shape == _p[_k].shape, f"grads[\'{_k}\'] must have shape {_p[_k].shape}, got {getattr(_g[_k], \'shape\', _g[_k])}"\n    _e = abs(_g[_k] - numerical_grad(lambda: loss_and_grads(_p, _X, _y)[0], _p[_k])).max()\n    assert _e < 1e-6, f"grads[\'{_k}\'] disagrees with the numerical gradient (max error {_e:.2e}). " + ("The second layer is a plain linear layer: use h as its input." if _k in ("W2", "b2") else "For the first layer you need the gradient at the tanh\'s input: dh = dlogits @ W2.T, then multiply by the local derivative (1 - h**2).")\nassert acc > 0.95, f"gradients are correct, but the trained accuracy is only {acc:.3f}; expected > 0.95. Did you change the training loop?"\n--- solution\nimport numpy as np\nimport lab\n\ndef spiral(n=100, classes=3, seed=0):\n    rng = np.random.RandomState(seed)\n    X = np.zeros((n * classes, 2)); y = np.zeros(n * classes, dtype=int)\n    for k in range(classes):\n        r = np.linspace(0.0, 1.0, n)\n        t = np.linspace(k * 4, (k + 1) * 4, n) + rng.randn(n) * 0.2\n        X[k * n:(k + 1) * n] = np.c_[r * np.sin(t), r * np.cos(t)]\n        y[k * n:(k + 1) * n] = k\n    return X, y\n\n\ndef loss_and_grads(p, X, y):\n    h = np.tanh(X @ p["W1"] + p["b1"])\n    logits = h @ p["W2"] + p["b2"]\n    loss, dlogits = softmax_cross_entropy(logits, y)\n    dW2 = h.T @ dlogits\n    db2 = dlogits.sum(axis=0)\n    dh = dlogits @ p["W2"].T\n    dz = dh * (1 - h**2)\n    dW1 = X.T @ dz\n    db1 = dz.sum(axis=0)\n    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}\n\n\nX, y = spiral()\nrng = np.random.RandomState(1)\nH = 64\np = {"W1": rng.randn(2, H), "b1": np.zeros(H), "W2": rng.randn(H, 3) * 0.1, "b2": np.zeros(3)}\nlosses = []\nfor step in range(3000):\n    loss, grads = loss_and_grads(p, X, y)\n    for k in p:\n        p[k] -= 1.0 * grads[k]\n    losses.append(loss)\n\npred = (np.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]).argmax(axis=1)\nacc = (pred == y).mean()\n--- hint\nWork backward from `dlogits`. The last layer is `logits = h @ W2 + b2`, a linear layer whose input is `h`: `dW2 = h.T @ dlogits`, `db2 = dlogits.sum(axis=0)`, and the gradient flowing into `h` is `dh = dlogits @ W2.T`.\n--- hint\n`h = tanh(z)` where `z = X @ W1 + b1`. Elementwise, so `dz = dh * (1 - h**2)`.\n--- hint\n`z = X @ W1 + b1` is again a linear layer, with input `X` and incoming gradient `dz`: `dW1 = X.T @ dz`, `db1 = dz.sum(axis=0)`.\n--- debrief\nSix lines of backward for three lines of forward, each one the mirror image of a forward line, in reverse order. That mirror structure is all an autograd engine automates. Look also at the first loss it printed: very close to `log 3 = 1.0986`. With small output weights the network starts out predicting roughly uniform probabilities, so the loss *must* start near `log(number of classes)`. If it had started at 5.0, that would have told you something was wrong before a single step of training. This check gets its own section in chapter 6.\n:::\n\n:::reflect id=shapes\nWithout looking back: for `Y = X @ W + b`, write down `dW`, `dX`, `db` in terms of `dY`, and for each one explain, using shapes or the "used many times, so gradients add" argument, why it could not be anything else.\n---\n`dW = X.T @ dY`: `dW` must be `(D, M)`, and the only way to combine `X (N, D)` and `dY (N, M)` into that shape is `X.T @ dY`. Intuitively `W[d, m]` connects input feature `d` to output `m` for every example, so its gradient sums `X[n, d] * dY[n, m]` over examples `n`. `dX = dY @ W.T`: must be `(N, D)`; input `X[n, d]` feeds all `M` outputs of example `n` through `W[d, :]`, so its gradient sums `dY[n, m] * W[d, m]` over `m`. `db = dY.sum(axis=0)`: `b[m]` was broadcast to all `N` rows, i.e. used `N` times with local derivative 1, so it receives the sum of `dY[:, m]`.\n:::\n\n## What you now know\n\n- Broadcasting aligns shapes from the right; the silent failures are worse than the errors. Use `keepdims=True`.\n- The gradient of a variable has that variable\'s shape, and this usually pins down the formula.\n- Broadcast forward ⇔ sum backward.\n- Cross-entropy on logits has gradient `(p - onehot) / N`, and a uniform prediction over `C` classes has loss `log C`.\n- You can write the backward pass of a network by reversing its forward pass line by line, and verify it numerically.\n\nNext you point all this at language.\n',i=`# Language modeling by counting
> Before you train a language model, build the dumbest one that could possibly work. It will teach you what a loss number means, and it will be the baseline every later model has to beat.

:::lib id=data
import numpy as np
words = open("names.txt").read().splitlines()
chars = sorted(set("".join(words)))
stoi = {c: i + 1 for i, c in enumerate(chars)}
stoi["."] = 0
itos = {i: c for c, i in stoi.items()}
:::

:::lib id=counts
#use: data
def bigram_counts(words, stoi):
    N = np.zeros((27, 27), dtype=int)
    for w in words:
        s = ["."] + list(w) + ["."]
        for a, b in zip(s, s[1:]):
            N[stoi[a], stoi[b]] += 1
    return N
:::

## The task

A **language model** assigns probabilities to sequences. Equivalently, and more usefully: given what has come so far, it outputs a probability distribution over what comes next. GPT does this over word pieces with a context of thousands of tokens. We start with characters, and a context of one.

The dataset is 32,033 first names (\`emma\`, \`olivia\`, \`ava\`, ...). A model that has learned something about names can be sampled to produce new strings that *sound* like names.

A **bigram model** predicts the next character from the previous character only. One name actually contains several training examples. Take \`emma\`, and mark the start and the end with a special character \`.\`:

\`\`\`
. -> e      e -> m      m -> m      m -> a      a -> .
\`\`\`

Five examples: "names often start with e", "after e comes m", ..., "after a, names often end". The simplest possible way to learn these statistics is to count them.

:::code id=look title="Look at the data first"
The first rule of the craft: before any modeling, **look at the data**. Preloaded here: \`words\` (the list of names), \`chars\`, \`stoi\` (character to integer, with \`"."\` as 0) and \`itos\` (the reverse).

Run this, then answer for yourself: how long are the names? Are there duplicates? Any characters besides a-z? You cannot debug a model on data you have not looked at.
--- setup
#use: data
--- starter
import lab

print(len(words), "names. First ten:", words[:10])
print("shortest:", min(len(w) for w in words), "| longest:", max(len(w) for w in words))
print("vocabulary:", "".join(chars), "| stoi['.'] =", stoi["."], "| stoi['a'] =", stoi["a"])
print("unique names:", len(set(words)))

lengths = np.bincount([len(w) for w in words])
lab.plot(lengths, title="how many names have each length", xlabel="length")
:::

:::code id=count title="Count the bigrams"
Write \`bigram_counts(words, stoi)\` returning a \`(27, 27)\` integer array \`N\` where \`N[i, j]\` is the number of times character \`j\` follows character \`i\` across all names. Use \`"."\` (index 0) as both the start and the end marker of every name.
--- setup
#use: data
--- starter
import lab

def bigram_counts(words, stoi):
    N = np.zeros((27, 27), dtype=int)
    ...
    return N


N = bigram_counts(words, stoi)
labels = [itos[i] for i in range(27)]
lab.imshow(N, title="bigram counts: row = current char, column = next char", xticks=labels, yticks=labels)
print("total bigrams:", N.sum())
--- tests
_N = bigram_counts(["emma"], stoi)
assert _N is not None and _N.shape == (27, 27), "return the (27, 27) array"
assert _N.sum() == 5, f"'emma' contains 5 bigrams (.e em mm ma a.), but your counts sum to {_N.sum()}. Did you add the '.' marker at BOTH the start and the end?"
assert _N[0, stoi["e"]] == 1 and _N[stoi["a"], 0] == 1 and _N[stoi["m"], stoi["m"]] == 1, "for 'emma' expected N['.','e'] = N['a','.'] = N['m','m'] = 1. Row index = first character, column index = the character that follows."
_N = bigram_counts(words, stoi)
assert _N.sum() == 228146, f"total number of bigrams should be 228146, got {_N.sum()}"
assert _N[0, stoi["a"]] == 4410, f"4410 names start with 'a', but N['.', 'a'] = {_N[0, stoi['a']]}"
assert _N[stoi["n"], 0] == 6763, f"6763 names end with 'n', but N['n', '.'] = {_N[stoi['n'], 0]}"
--- solution
def bigram_counts(words, stoi):
    N = np.zeros((27, 27), dtype=int)
    for w in words:
        s = ["."] + list(w) + ["."]
        for a, b in zip(s, s[1:]):
            N[stoi[a], stoi[b]] += 1
    return N

N = bigram_counts(words, stoi)
--- hint
For each word build the padded sequence \`["."] + list(w) + ["."]\`.
--- hint
\`zip(s, s[1:])\` yields every consecutive pair \`(a, b)\`. Increment \`N[stoi[a], stoi[b]]\`.
--- debrief
Hover over the heatmap. The first row is "how names start", the first column is "how names end", and the bright cells (\`a.\`, \`n.\`, \`an\`, \`.a\`) are the strongest regularities in the data. That table **is** the model: a bigram model has nothing else to know. Notice that some cells are exactly zero, for example \`jq\`. Hold that thought.
:::

## From counts to a model, and how to score it

Divide each row by its sum and row \`i\` becomes a probability distribution: \`P[i, j]\` = probability that \`j\` comes next, given that the current character is \`i\`.

Now the important question: **how good is this model?** We need a single number.

The model assigns a probability to every bigram in the dataset. A good model gives high probability to what actually happened. The **likelihood** of the data is the product of all those probabilities. A product of 228,146 numbers below 1 is absurdly small, so we take the log, which turns the product into a sum; we negate it, so that lower is better, like a loss; and we average, so the number does not depend on dataset size:

\`\`\`
loss = average over all examples of  -log P(what actually came next)
\`\`\`

This is the **average negative log-likelihood**, and it is the same cross-entropy loss you implemented in chapter 3. It is 0 for a model that predicts every next character with certainty, and grows as the model is surprised.

:::predict id=uniform
A model that has learned nothing assigns equal probability to all 27 characters, always. What is its loss?
- [ ] 0
- [ ] 1/27 ≈ 0.037
- [x] log(27) ≈ 3.30
- [ ] 27
---
Every example gets probability 1/27, so the loss is \`-log(1/27) = log(27) ≈ 3.2958\`. **Memorize how to produce this number.** For any classifier over \`C\` classes, "knows nothing" means loss \`log(C)\`. It is the reference point for everything: a freshly initialized network should start near it, a trained model must be well below it, and a loss *above* it means the model is not merely ignorant but confidently wrong. For a GPT with a 50,257-token vocabulary, the number is \`log(50257) ≈ 10.82\`.
:::

:::predict id=zero
With the plain normalized counts, what loss does the model assign to the name \`andrejq\`? (The bigram \`jq\` never occurs in the dataset.)
- [ ] About 3.3, like any unlikely name
- [ ] 0
- [x] Infinity
- [ ] It raises a division error
---
\`P['j', 'q'] = 0\`, so \`-log(0) = inf\`, and the average over the name is infinite. The model claims this name is *impossible*, which is overconfident nonsense: it only means we never saw it. The classical fix is **smoothing**: add a fake count (say 1) to every cell before normalizing, so nothing has probability zero. More smoothing pulls every distribution toward uniform. Remember this; in a few minutes you will see that it is the same thing as *weight regularization* in a neural network.
:::

:::code id=nll title="Probabilities and loss"
\`N\` (the counts over all names), \`words\`, \`stoi\` are preloaded. Write:

- \`bigram_probs(N, smoothing)\`: add \`smoothing\` to every count, then normalize so each **row** sums to 1. Returns a float \`(27, 27)\` array.
- \`avg_nll(P, words, stoi)\`: the average negative log-likelihood of all bigrams in \`words\` under \`P\`.
--- setup
#use: counts
N = bigram_counts(words, stoi)
--- starter
def bigram_probs(N, smoothing=1):
    ...

def avg_nll(P, words, stoi):
    ...


P = bigram_probs(N, smoothing=1)
print("loss of the bigram model:", avg_nll(P, words, stoi))
print("loss of a uniform model: ", avg_nll(np.full((27, 27), 1 / 27), words, stoi))
for w in ["emma", "andrej", "andrejq", "xzqwv"]:
    print(f"{w:>8}: {avg_nll(P, [w], stoi):.3f}")
--- tests
_P = bigram_probs(N, 1)
assert _P is not None and _P.shape == (27, 27), "bigram_probs should return a (27, 27) array"
assert np.allclose(_P.sum(axis=1), 1), f"every ROW of P must sum to 1; your row sums range from {_P.sum(axis=1).min():.3f} to {_P.sum(axis=1).max():.3f}. This is the keepdims bug from chapter 3: N.sum(axis=1) has shape (27,) and broadcasts as a row."
assert abs(_P[0, stoi["a"]] - 4411 / (32033 + 27)) < 1e-12, "P['.', 'a'] should be (4410 + 1) / (32033 + 27) with smoothing=1"
assert abs(avg_nll(np.full((27, 27), 1 / 27), words[:100], stoi) - np.log(27)) < 1e-9, "the uniform model must score exactly log(27)"
_l = avg_nll(_P, words, stoi)
assert abs(_l - 2.45458) < 1e-4, f"the smoothed bigram model should score 2.4546, got {_l:.4f}. Average over all bigrams (228146 of them), including the ones with the '.' markers."
assert abs(avg_nll(bigram_probs(N, 0), words, stoi) - 2.45401) < 1e-4, "with smoothing=0 the loss should be 2.4540"
assert np.isfinite(avg_nll(_P, ["andrejq"], stoi)), "with smoothing=1 no name should have infinite loss"
--- solution
def bigram_probs(N, smoothing=1):
    P = (N + smoothing).astype(float)
    return P / P.sum(axis=1, keepdims=True)

def avg_nll(P, words, stoi):
    total, n = 0.0, 0
    for w in words:
        s = ["."] + list(w) + ["."]
        for a, b in zip(s, s[1:]):
            total += -np.log(P[stoi[a], stoi[b]])
            n += 1
    return total / n
--- hint
\`P = (N + smoothing).astype(float)\`, then divide by the row sums **with** \`keepdims=True\`.
--- hint
For the loss, loop over the same bigrams you counted. Accumulate \`-np.log(P[stoi[a], stoi[b]])\` and a count of how many bigrams you saw; return the ratio.
--- debrief
**2.45.** That is your first real baseline. Read it against the reference point: uniform is 3.30, and looking at one previous character brought it to 2.45. A useful way to feel a loss is to exponentiate it: \`exp(2.45) ≈ 11.6\`, the **perplexity**. The model is as uncertain as if it were choosing uniformly among about 11.6 characters, down from 27. Every later model in this course will be judged against 2.45. If one of them cannot beat a table of counts, it has a bug.
:::

:::code id=sample title="Sample from the model"
A language model generates by repeatedly sampling the next character from its predicted distribution and feeding it back in. \`N\`, \`itos\` are preloaded. Run it. The names are bad, but compare with sampling from the uniform model (swap the commented line): the bigram model has clearly learned *something*.
--- setup
#use: counts
N = bigram_counts(words, stoi)
--- starter
P = (N + 1) / (N + 1).sum(axis=1, keepdims=True)
# P = np.full((27, 27), 1 / 27)      # the model that knows nothing

rng = np.random.RandomState(0)
for _ in range(10):
    out, ix = [], 0                  # start at '.'
    while True:
        ix = rng.choice(27, p=P[ix])
        if ix == 0:                  # sampled the end marker
            break
        out.append(itos[ix])
    print("".join(out))
:::

## The same model, as a neural network

Counting worked because the context is one character: a 27×27 table holds everything. With a context of three characters the table would need 27³ ≈ 20,000 rows; with ten, more rows than there are examples. Counting does not scale. Gradient-based learning does. So rebuild the *same* bigram model as a neural network, the smallest possible one, to see that the two approaches meet.

The network:

- **Input**: the current character as a **one-hot** vector, 27 numbers that are all 0 except a 1 at the character's index.
- **One linear layer**, no bias, no nonlinearity: \`logits = X @ W\` with \`W\` of shape \`(27, 27)\`.
- **Softmax** turns the logits into next-character probabilities; **cross-entropy** scores them.

Multiplying a one-hot row vector by \`W\` simply selects one row of \`W\`. So row \`i\` of \`W\` holds the logits for "what follows character \`i\`", and the network has exactly as many parameters as the count table has cells.

That observation also tells you how to implement it. Building 228,146 one-hot vectors and multiplying them by \`W\` is a slow way to select rows. Just index: \`logits = W[xs]\`. The backward pass follows from a rule you already know. Row \`i\` of \`W\` was used by every example whose current character is \`i\`; a value used many times receives the **sum** of the gradients from each use. So \`dW[i]\` is the sum of the rows of \`dlogits\` over the examples where \`xs == i\`. NumPy has a function for exactly this accumulation: \`np.add.at(dW, xs, dlogits)\`.

:::predict id=converge
You train this network by gradient descent to minimize the same loss. Where will the loss end up, compared with the counting model's 2.454?
- [ ] Much lower: neural networks are more powerful than counting
- [x] It approaches about 2.454 from above and cannot go below it
- [ ] It stays near 3.3: one linear layer is too weak
- [ ] Unpredictable: it depends on the random initialization
---
The network can represent exactly the same family of models as the table: one free distribution per previous character. The normalized counts are the *provably optimal* member of that family for this loss (the maximum-likelihood solution). So gradient descent can only rediscover the count table, approaching 2.454 from above. More power comes from a richer architecture and more context, not from the word "neural". What the neural approach buys is that it keeps working when the table would not fit in the universe.
:::

:::code id=neural title="Train the neural bigram"
\`softmax_cross_entropy(logits, y)\` from chapter 3 is preloaded (returns \`(loss, dlogits)\`), along with \`N\`, \`words\`, \`stoi\`, \`itos\`. The dataset is built for you: \`xs[k]\` is the current character of example \`k\`, \`ys[k]\` the next one.

Write the training loop: 40 steps of full-batch gradient descent with learning rate 50, starting from \`W = 0\`. Record the loss of every step in \`losses\`. Forward by indexing, backward with \`np.add.at\`, as described above. (This takes several seconds: every step processes all 228,146 examples.)
--- setup
#use: counts
N = bigram_counts(words, stoi)
def softmax_cross_entropy(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(y)
    loss = -logp[np.arange(n), y].mean()
    dlogits = np.exp(logp)
    dlogits[np.arange(n), y] -= 1
    return loss, dlogits / n
--- starter
import lab

xs, ys = [], []
for w in words:
    s = ["."] + list(w) + ["."]
    for a, b in zip(s, s[1:]):
        xs.append(stoi[a]); ys.append(stoi[b])
xs, ys = np.array(xs), np.array(ys)

W = np.zeros((27, 27))
losses = []
for step in range(40):
    ...                       # forward, backward, update with lr = 50

print(f"first loss {losses[0]:.4f} | final loss {losses[-1]:.4f} | counting model: 2.4540")
lab.plot(losses, title="neural bigram", xlabel="step", ylabel="loss")

# compare what the network learned with the count table
labels = [itos[i] for i in range(27)]
learned = np.exp(W) / np.exp(W).sum(axis=1, keepdims=True)
lab.imshow(learned, title="softmax(W): learned by gradient descent", xticks=labels, yticks=labels)
lab.imshow(N / N.sum(axis=1, keepdims=True), title="normalized counts", xticks=labels, yticks=labels)
--- tests
assert len(losses) == 40, f"record one loss per step: expected 40, got {len(losses)}"
assert abs(losses[0] - np.log(27)) < 1e-6, f"with W = 0 the first loss must be exactly log(27) = 3.2958 (uniform predictions); got {losses[0]:.4f}"
assert losses[1] < losses[0], "the loss did not decrease after the first step. Check the sign of the update."
assert losses[-1] < 2.52, f"final loss should be below 2.52 after 40 steps with lr=50; got {losses[-1]:.4f}. The gradient: dW = np.zeros((27, 27)); np.add.at(dW, xs, dlogits)"
_P = N / N.sum(axis=1, keepdims=True)
_L = np.exp(W) / np.exp(W).sum(axis=1, keepdims=True)
assert abs(_L - _P)[0].max() < 0.02, "softmax(W) should already be close to the normalized counts in the first row"
--- solution
xs, ys = [], []
for w in words:
    s = ["."] + list(w) + ["."]
    for a, b in zip(s, s[1:]):
        xs.append(stoi[a]); ys.append(stoi[b])
xs, ys = np.array(xs), np.array(ys)

W = np.zeros((27, 27))
losses = []
for step in range(40):
    logits = W[xs]                          # same as onehot(xs) @ W
    loss, dlogits = softmax_cross_entropy(logits, ys)
    dW = np.zeros((27, 27))
    np.add.at(dW, xs, dlogits)              # each row of W collects the gradients of the examples that used it
    W -= 50 * dW
    losses.append(loss)
--- hint
Forward: \`logits = W[xs]\`, then \`loss, dlogits = softmax_cross_entropy(logits, ys)\`.
--- hint
Backward through the indexing: \`dW = np.zeros((27, 27))\`, then \`np.add.at(dW, xs, dlogits)\`. Update: \`W -= 50 * dW\`. Append \`loss\`.
--- debrief
Compare the two heatmaps: gradient descent rebuilt the count table. \`exp(W[i, j])\` plays the role of a count. That gives a precise meaning to two ideas you will use forever. **Initialization at zero** = all counts equal = the uniform model, which is why the first loss was exactly \`log 27\`. And **weight decay** (adding a penalty like \`0.01 * (W**2).mean()\` to the loss, pulling \`W\` toward 0) = pulling every distribution toward uniform = **smoothing**. Regularization is not an exotic trick; it is the neural version of "add one to every count". Also notice the learning rate: 50. There is nothing sacred about small learning rates. This loss surface is very flat (the gradient is averaged over 228,146 examples and spread over 729 weights), so it needs big steps.
:::

:::reflect id=whynll
Explain to a colleague why we minimize the *average negative log* of the probabilities rather than, say, maximizing the average probability assigned to the correct character. Include what the log does to a model that assigns a tiny probability to something that actually happened.
---
The quantity we care about is the probability the model assigns to the *whole* dataset, which (treating examples as independent) is the product of the per-example probabilities. Maximizing a product is equivalent to maximizing the sum of logs, which is numerically sane and decomposes into a per-example loss that can be averaged and minimized by stochastic gradient descent. The log also sets the right penalty: an event given probability 0.001 costs \`-log(0.001) ≈ 6.9\`, and probability 0 costs infinity, so the model is punished severely for being confidently wrong, which is exactly the behavior you want from something that outputs probabilities. Averaging raw probabilities would barely distinguish 0.001 from 0, and would not correspond to the likelihood of the data.
:::

## What you now know

- A language model predicts a distribution over the next token; its loss is the average negative log-likelihood.
- "Knows nothing" costs \`log(vocabulary size)\`. Know this number for whatever you train.
- A count table and a one-layer network are the same bigram model; the counts are its optimum: **2.45** on names.
- Smoothing and weight decay are the same idea.
- Always have a dumb baseline. A complicated model that cannot beat it is broken.

Next: more context, which the table cannot handle and the network can.
`,a=`# The MLP language model
> More context, learned embeddings, minibatches, and the working habits (learning-rate search, data splits) that separate training a model from hoping at one.

:::lib id=data
import numpy as np, random
from nanograd import Tensor, cross_entropy, randn, zeros, SGD
words = open("names.txt").read().splitlines()
chars = sorted(set("".join(words)))
stoi = {c: i + 1 for i, c in enumerate(chars)}
stoi["."] = 0
itos = {i: c for c, i in stoi.items()}
:::

:::lib id=splits
#use: data
def build_dataset(words, block_size=3):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            X.append(context)
            Y.append(stoi[ch])
            context = context[1:] + [stoi[ch]]
    return np.array(X), np.array(Y)

random.seed(42)
_w = list(words)
random.shuffle(_w)
_n1, _n2 = int(0.8 * len(_w)), int(0.9 * len(_w))
Xtr, Ytr = build_dataset(_w[:_n1])
Xdev, Ydev = build_dataset(_w[_n1:_n2])
Xte, Yte = build_dataset(_w[_n2:])

def init_params(E=10, H=100, seed=0):
    np.random.seed(seed)
    return {"C": randn(27, E), "W1": randn(3 * E, H, scale=0.3), "b1": zeros(H),
            "W2": randn(H, 27, scale=0.01), "b2": zeros(27)}
:::

## Why the table breaks, and the idea that fixes it

The bigram model is weak because it sees one character. Give it three characters of context and the count table needs 27³ = 19,683 rows; most of them would hold a handful of examples or none. Each context is treated as unrelated to every other context, so nothing learned about \`emm\` helps with \`amm\`.

The fix, from Bengio et al. (2003), is one of the most important ideas in the field. Give every character a small learned vector, an **embedding**. Feed the embeddings of the context characters into a neural network. Now two things happen:

- The network's size no longer depends on the number of possible contexts.
- Characters that behave similarly can be given similar vectors, and then the network *automatically* treats contexts containing them similarly. Knowledge transfers between contexts the table would have kept separate. This is **generalization**, and it comes from the representation.

The model:

\`\`\`
context: 3 character indices
   -> look up each one's embedding in a table C (27 x 10)        3 vectors of size 10
   -> concatenate them                                           one vector of size 30
   -> hidden layer: tanh(x @ W1 + b1)                            100 neurons
   -> output layer: h @ W2 + b2                                  27 logits
   -> softmax, cross-entropy
\`\`\`

## A grown-up engine

From here on you use \`nanograd\`, which ships with this course. It is your chapter 1 \`Value\`, with a NumPy array inside instead of a single float: same \`_prev\`, same \`_backward\` closures, same topological sort, and its backward passes are the ones you derived in chapter 3 (\`dW = X.T @ dY\`, sum over broadcast axes, and so on). Its API deliberately mirrors PyTorch.

:::code id=nanograd title="Meet nanograd"
Run this and compare the printed gradients with what you would have derived by hand. Then predict and check: what is \`b.grad\` if you change the loss to \`(a @ w + b).sum() * 2\`?
--- starter
import numpy as np
from nanograd import Tensor, cross_entropy

a = Tensor([[1.0, 2.0], [3.0, 4.0]])      # (2, 2)
w = Tensor([[0.5], [-1.0]])               # (2, 1)
b = Tensor([0.1])                         # (1,) broadcasts over the batch

out = (a @ w + b).tanh().sum()
out.backward()
print("out   ", out.item())
print("w.grad", w.grad.tolist())          # same shape as w
print("b.grad", b.grad.tolist())          # broadcast forward, summed backward

logits = Tensor(np.zeros((4, 27)))
print("cross-entropy of uniform logits:", cross_entropy(logits, np.array([1, 2, 3, 4])).item())
:::

## The dataset

Each training example is now (three previous characters → next character). For the name \`emma\`, padding the start with \`.\`:

\`\`\`
... -> e      ..e -> m      .em -> m      emm -> a      mma -> .
\`\`\`

:::code id=dataset title="Build the dataset"
Write \`build_dataset(words, block_size=3)\`. For every name, slide a window: the input is the previous \`block_size\` character indices (padded at the start with 0, the index of \`"."\`), the target is the index of the next character; the name's final target is the end marker \`"."\`. Return \`(X, Y)\` as integer NumPy arrays of shapes \`(n, block_size)\` and \`(n,)\`.

\`words\`, \`stoi\`, \`itos\` are preloaded.
--- setup
#use: data
--- starter
def build_dataset(words, block_size=3):
    X, Y = [], []
    ...
    return np.array(X), np.array(Y)


X, Y = build_dataset(["emma"])
for x, y in zip(X, Y):
    print("".join(itos[i] for i in x), "->", itos[y])
--- tests
_X, _Y = build_dataset(["emma"])
assert _X.shape == (5, 3) and _Y.shape == (5,), f"'emma' gives 5 examples: X should be (5, 3) and Y (5,), got {_X.shape} and {_Y.shape}"
assert _X.tolist() == [[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 13, 13], [13, 13, 1]], f"contexts for 'emma' should be ... ..e .em emm mma, got {[''.join(itos[i] for i in r) for r in _X]}"
assert _Y.tolist() == [5, 13, 13, 1, 0], f"targets for 'emma' should be e m m a . , got {[itos[i] for i in _Y]}"
_X, _Y = build_dataset(["ab", "c"], block_size=2)
assert _X.tolist() == [[0, 0], [0, 1], [1, 2], [0, 0], [0, 3]], "each name must start from a fresh all-'.' context, and block_size must be respected"
_X, _Y = build_dataset(words)
assert _X.shape == (228146, 3), f"the full dataset has 228146 examples, got {_X.shape}"
--- solution
def build_dataset(words, block_size=3):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            X.append(context)
            Y.append(stoi[ch])
            context = context[1:] + [stoi[ch]]
    return np.array(X), np.array(Y)
--- hint
For each word start with \`context = [0] * block_size\`, then loop over the characters of \`w + "."\`.
--- hint
Inside the loop: record \`(context, stoi[ch])\` as an example **first**, then slide the window: \`context = context[1:] + [stoi[ch]]\`.
--- debrief
Look closely at the order of the two steps inside your loop: *record the example, then update the context*. If you update first, the context contains the answer, and the model will reach a wonderful loss by copying its input. That is **target leakage**, and it is how most too-good-to-be-true results are made. You will hunt exactly this bug in chapter 11.
:::

## Embeddings are just indexing

:::predict id=embshape
\`C\` is the embedding table with shape \`(27, 10)\`. \`X\` is a batch of contexts, an integer array of shape \`(32, 3)\`. What is the shape of \`C[X]\`?
- [ ] \`(32, 10)\`
- [ ] \`(32, 30)\`
- [x] \`(32, 3, 10)\`
- [ ] It raises an error: you cannot index with a 2D array
---
Indexing with an integer array replaces every integer by the row it selects. \`X\` has shape \`(32, 3)\`, each entry becomes a row of 10 numbers: \`(32, 3, 10)\`. To feed that to a linear layer you flatten the last two dimensions: \`.reshape(-1, 30)\`, which lays the three embeddings side by side: a concatenation. An embedding layer is nothing more than this lookup. And its backward pass is the mirror image: each row of \`C\` receives the sum of the gradients from every place it was used.
:::

:::code id=forward title="The forward pass"
\`init_params()\` (preloaded) returns a dict of nanograd Tensors: \`C (27, 10)\`, \`W1 (30, 100)\`, \`b1 (100,)\`, \`W2 (100, 27)\`, \`b2 (27,)\`. Write \`forward(p, X)\` that maps a batch of contexts \`X\` (integer array \`(n, 3)\`) to logits (a Tensor \`(n, 27)\`), following the model diagram above.

Tensors support \`C[X]\`, \`.reshape(...)\`, \`@\`, \`+\`, \`.tanh()\`. Preloaded data: \`Xtr, Ytr, Xdev, Ydev\`.
--- setup
#use: splits
--- starter
def forward(p, X):
    ...


p = init_params()
logits = forward(p, Xtr[:32])
print("logits shape:", logits.shape)
print("loss at initialization:", cross_entropy(logits, Ytr[:32]).item(), "| log(27) =", np.log(27))
--- tests
_p = init_params(seed=3)
_out = forward(_p, Xtr[:7])
assert isinstance(_out, Tensor), f"forward should return a nanograd Tensor (so gradients can flow), got {type(_out).__name__}"
assert _out.shape == (7, 27), f"logits should have shape (7, 27) for 7 contexts, got {_out.shape}"
_emb = _p["C"].data[Xtr[:7]].reshape(7, 30)
_want = np.tanh(_emb @ _p["W1"].data + _p["b1"].data) @ _p["W2"].data + _p["b2"].data
assert np.allclose(_out.data, _want), "logits do not match the reference: embed -> reshape to (n, 30) -> tanh(x @ W1 + b1) -> h @ W2 + b2"
cross_entropy(_out, Ytr[:7]).backward()
assert abs(_p["C"].grad).sum() > 0, "no gradient reached the embedding table C. Index the Tensor itself (p['C'][X]), not its .data, or the graph is cut."
assert forward(_p, Xtr[:1]).shape == (1, 27), "must work for any batch size: use reshape(-1, 30), not a hard-coded batch size"
--- solution
def forward(p, X):
    emb = p["C"][X]
    h = (emb.reshape(-1, 30) @ p["W1"] + p["b1"]).tanh()
    return h @ p["W2"] + p["b2"]
--- hint
\`emb = p["C"][X]\` has shape \`(n, 3, 10)\`.
--- hint
Flatten to \`(n, 30)\` with \`emb.reshape(-1, 30)\`, then \`(… @ p["W1"] + p["b1"]).tanh()\`.
--- hint
Return \`h @ p["W2"] + p["b2"]\`. Return the logits, not probabilities: \`cross_entropy\` applies the softmax itself.
--- debrief
The loss at initialization printed about 3.30 = \`log 27\`. That is not luck: \`init_params\` scales the output weights \`W2\` by 0.01 so the initial logits are near zero and the initial prediction is near uniform. Chapter 6 is about why that matters and what happens when you get it wrong.
:::

## Minibatches

The training set has 182,000 examples. Computing the exact gradient over all of them for every single step is wasteful: a random sample of 32 examples gives a *noisy estimate* of the same gradient at a tiny fraction of the cost. It is far better to take many cheap, approximately-right steps than a few expensive exact ones. This is **stochastic gradient descent**, and with it comes a fact you must get used to: the training loss you log, measured on a different random batch each step, is itself noisy. A jagged loss curve is normal. Judge the trend.

## Finding a learning rate

The learning rate is the most important hyperparameter, and you do not have to guess it. Run a short experiment: start with a tiny learning rate and increase it exponentially over a few hundred steps, recording the loss. Then look at where the loss falls fastest and where it blows up.

:::code id=lrfind title="The learning-rate range test"
\`forward\`, \`init_params\` and the data are preloaded. Run it and study the plot: the x axis is the **exponent** of the learning rate (\`-3\` means \`lr = 0.001\`). Find three regions: too small to matter, productive, unstable.
--- setup
#use: forward
--- starter
import lab

p = init_params()
params = list(p.values())
exponents = np.linspace(-3, 0.5, 500)
losses = []
for e in exponents:
    ix = np.random.randint(0, len(Xtr), 64)
    loss = cross_entropy(forward(p, Xtr[ix]), Ytr[ix])
    for q in params:
        q.grad = np.zeros_like(q.data)
    loss.backward()
    for q in params:
        q.data -= 10**e * q.grad
    losses.append(loss.item())

lab.plot((exponents, np.minimum(losses, 6)), title="loss vs log10(learning rate)", xlabel="log10(lr)", ylabel="loss (clipped at 6)")
:::

:::predict id=picklr
In a range test like that one, the lowest loss on the curve occurs at some learning rate \`lr*\`. Which learning rate should you train with?
- [ ] Exactly \`lr*\`: it gave the lowest loss
- [x] Somewhat below \`lr*\`, in the region where the loss is still falling steeply
- [ ] Well above \`lr*\`, to train faster
- [ ] The smallest one tested, to be safe
---
The loss at each point of the sweep reflects the *accumulated* progress of all previous steps, so the curve's minimum lags behind: by the time the loss bottoms out, the learning rate is already at the edge of instability, and just beyond it the loss explodes. The useful region is the steep descent before the minimum, typically a factor of 3 to 10 below \`lr*\`. Here that suggests about \`10**-1 = 0.1\`. Then, late in training, when the loss plateaus, you **decay** the learning rate (say by 10x) to settle into the minimum instead of bouncing around it.
:::

## Train it, honestly

One more discipline before you train. A model with enough parameters can memorize its training set, so the training loss tells you little about whether it learned anything general. You split the data three ways:

- **Training set** (80%): used to compute gradients.
- **Dev / validation set** (10%): used to make decisions: hyperparameters, architecture, when to stop.
- **Test set** (10%): touched as rarely as possible, ideally once, to report the final number.

:::code id=train title="Beat the bigram"
Everything is preloaded: \`forward\`, \`init_params\`, \`Xtr, Ytr, Xdev, Ydev\`, and from nanograd \`SGD(params, lr)\` with \`.zero_grad()\`, \`.step()\` and a settable \`.lr\`.

Write the training loop: minibatch SGD that gets the **dev loss below 2.30**. A recipe that works: 10,000 steps, batch size 32, learning rate 0.1, decayed to 0.01 for the last 40% of the steps. Append each step's training loss (a float) to \`losses\`.
--- setup
#use: forward
--- starter
import lab

p = init_params()
opt = SGD(list(p.values()), lr=0.1)
losses = []
for step in range(10000):
    ...  # sample a minibatch, forward, loss, zero_grad, backward, set lr, step

def split_loss(X, Y):
    return cross_entropy(forward(p, X), Y).item()

print(f"train {split_loss(Xtr[:20000], Ytr[:20000]):.4f} | dev {split_loss(Xdev, Ydev):.4f} | bigram baseline 2.4546")
smooth = np.array(losses[: len(losses) // 100 * 100]).reshape(-1, 100).mean(axis=1)
lab.plot(losses, title="training loss, every minibatch (noisy)", xlabel="step")
lab.plot(smooth, title="training loss, averaged over 100 steps", xlabel="step / 100")

rng = np.random.RandomState(1)
for _ in range(12):
    context, out = [0, 0, 0], []
    while True:
        probs = forward(p, np.array([context])).softmax().data[0]
        ix = rng.choice(27, p=probs)
        if ix == 0:
            break
        out.append(itos[ix])
        context = context[1:] + [ix]
    print("".join(out))
--- tests
assert len(losses) >= 1000, f"expected a loss per training step in \`losses\`, found {len(losses)}"
assert all(isinstance(v, float) for v in losses[:10]), "append loss.item() (a float), not the Tensor: keeping Tensors keeps every graph alive in memory"
_emb = p["C"].data[Xdev].reshape(-1, 30)
_logits = np.tanh(_emb @ p["W1"].data + p["b1"].data) @ p["W2"].data + p["b2"].data
_dev = cross_entropy(Tensor(_logits), Ydev).item()
assert np.isfinite(_dev), "the dev loss is nan/inf: the training diverged. Lower the learning rate."
assert _dev < 2.4546, f"dev loss {_dev:.4f} is not even below the bigram baseline (2.4546). Is the model training at all? Check zero_grad / backward / step."
assert _dev < 2.30, f"dev loss {_dev:.4f}; the target is below 2.30. Train longer (10,000 steps), and decay the learning rate to 0.01 near the end."
--- solution
p = init_params()
opt = SGD(list(p.values()), lr=0.1)
losses = []
for step in range(10000):
    ix = np.random.randint(0, len(Xtr), 32)
    loss = cross_entropy(forward(p, Xtr[ix]), Ytr[ix])
    opt.zero_grad()
    loss.backward()
    opt.lr = 0.1 if step < 6000 else 0.01
    opt.step()
    losses.append(loss.item())
--- hint
Minibatch: \`ix = np.random.randint(0, len(Xtr), 32)\`, then use \`Xtr[ix]\` and \`Ytr[ix]\`.
--- hint
\`loss = cross_entropy(forward(p, Xtr[ix]), Ytr[ix])\`, then \`opt.zero_grad()\`, \`loss.backward()\`, \`opt.step()\`.
--- hint
Learning-rate decay: before \`opt.step()\`, set \`opt.lr = 0.1 if step < 6000 else 0.01\`.
--- debrief
About 2.23, against the bigram's 2.45, and the samples are starting to look like names. Two things to see in your plots. First, the raw loss is a thick noisy band: with 32 examples per batch, individual losses vary by ±0.3, so never read a single value; average. Second, look for the small drop at step 6000 in the smoothed curve: that is the learning-rate decay. With \`lr = 0.1\` the parameters jitter around the minimum because of gradient noise; lowering the rate lets them settle. Also: train and dev loss are nearly equal. The next card is about what that means.
:::

:::predict id=fit
A colleague trains a bigger version of this model and reports: **train loss 1.85, dev loss 2.41**. What is the best next step?
- [ ] Make the model bigger: the dev loss is still high
- [ ] Train longer at the same settings
- [x] The model is overfitting: regularize, get more data, or make it smaller
- [ ] Lower the learning rate
---
A large gap between train and dev loss means the model is fitting particulars of the training set that do not generalize: **overfitting**. Making it bigger or training longer widens the gap. The opposite pattern, train ≈ dev and both mediocre (as in your run: about 2.2 on both), is **underfitting**: the model has no trouble generalizing what it learned, it just cannot learn enough, so you scale it up (more neurons, larger embeddings, more context) or train longer. Reading this pair of numbers and knowing which way to move is the most-used diagnostic in applied deep learning.
:::

:::reflect id=splits
Why do we need a dev set **and** a test set? Explain what goes wrong if you tune hyperparameters on the test set, even though the model never computes a gradient on it.
---
Every time you look at a score on some data and make a decision based on it (pick the better learning rate, the better architecture, the checkpoint to keep), a little information about that data leaks into the model through *you*. After dozens of such decisions, the chosen configuration is partly fitted to the quirks of that particular set, and its score there is optimistically biased: it overestimates how the model will do on truly new data. The dev set exists to absorb that bias, so that the test set, used rarely or once, still gives an honest estimate. Tuning on the test set does not involve gradients, but it is still training on it, with a slower optimizer: the researcher.
:::

## What you now know

- Embeddings let a model share knowledge across contexts; an embedding layer is an indexing operation.
- Minibatch gradients are noisy and cheap; that trade is worth it. Smooth before you read a loss curve.
- A learning-rate range test replaces guessing. Train below the curve's minimum; decay at the end.
- Train/dev/test, and how to read the train-dev gap: overfitting versus underfitting.

Your model reached about 2.23. To go further you need a deeper network, and deeper networks are fragile in ways this one barely showed. Next: what actually happens inside.
`,o=`# Looking inside a network
> A network that trains badly usually tells you why, in its very first forward pass. Learn to read the loss at initialization, the activation histograms, and the size of the updates.

:::lib id=base
import numpy as np, random
from nanograd import Tensor, cross_entropy, randn, zeros, ones, SGD
words = open("names.txt").read().splitlines()
chars = sorted(set("".join(words)))
stoi = {c: i + 1 for i, c in enumerate(chars)}
stoi["."] = 0
itos = {i: c for c, i in stoi.items()}

def build_dataset(words, block_size=3):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            X.append(context)
            Y.append(stoi[ch])
            context = context[1:] + [stoi[ch]]
    return np.array(X), np.array(Y)

random.seed(42)
_w = list(words)
random.shuffle(_w)
_n1, _n2 = int(0.8 * len(_w)), int(0.9 * len(_w))
Xtr, Ytr = build_dataset(_w[:_n1])
Xdev, Ydev = build_dataset(_w[_n1:_n2])

def preact(p, X):
    return p["C"][X].reshape(-1, p["W1"].shape[0]) @ p["W1"] + p["b1"]

def forward(p, X):
    return preact(p, X).tanh() @ p["W2"] + p["b2"]

def train(p, steps, lr=0.1, batch=32, seed=0):
    rng = np.random.RandomState(seed)
    opt = SGD(list(p.values()), lr=lr)
    losses = []
    for _ in range(steps):
        ix = rng.randint(0, len(Xtr), batch)
        loss = cross_entropy(forward(p, Xtr[ix]), Ytr[ix])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return losses

def smooth(v, k=50):
    return np.array(v[: len(v) // k * k]).reshape(-1, k).mean(axis=1)
:::

## The model from last chapter, initialized carelessly

In chapter 5 the function \`init_params\` was handed to you, with some suspicious constants in it (\`scale=0.3\`, \`scale=0.01\`). Here is what happens without them, when every parameter is simply drawn from a standard normal distribution, which is what most people write first.

:::code id=bad title="A careless initialization"
Preloaded: the names data (\`Xtr, Ytr\`), \`forward(p, X)\`, \`preact(p, X)\` (the hidden layer's input, before the tanh), \`train(p, steps)\` and \`smooth\`. Run this and look at three things: the first loss, the shape of the loss curve, and the histogram of hidden activations.
--- setup
#use: base
--- starter
import lab

def init_params(H=200, E=10):
    np.random.seed(0)
    return {"C": randn(27, E), "W1": randn(3 * E, H), "b1": randn(H), "W2": randn(H, 27), "b2": randn(27)}

p = init_params()
X, Y = Xtr[:1000], Ytr[:1000]
print(f"loss at initialization: {cross_entropy(forward(p, X), Y).item():.2f}   (log 27 = {np.log(27):.2f})")

h = np.tanh(preact(p, X).data)
print(f"fraction of hidden activations with |h| > 0.99: {(np.abs(h) > 0.99).mean():.2f}")
lab.hist(h, title="hidden activations h = tanh(preact) at initialization")
lab.hist(preact(p, X).data, title="pre-activations at initialization")

losses = train(p, 1000)
lab.plot(losses, title="training loss", xlabel="step")
:::

Three symptoms, and they are worth naming because you will see them in real projects:

1. **The initial loss is about 26**, when a model that knows nothing should score 3.30.
2. **The loss curve looks like a hockey stick**: a huge drop in the first few steps, then slow progress.
3. **The activation histogram is piled up at -1 and +1.**

:::predict id=highloss
The loss at initialization is 26, far above \`log 27 = 3.30\`. What does that say about the network's initial predictions?
- [ ] They are close to uniform over the 27 characters
- [x] They are extremely confident, and wrong
- [ ] They are all exactly zero
- [ ] Nothing: the initial loss is random and carries no information
---
A loss of 26 means the correct character receives a probability around \`exp(-26)\`. The only way to do that badly is to put nearly all the probability mass on some *other* character: the random logits are large (tens of units apart), and softmax turns large differences into near-certainty. The network starts out confidently wrong, and the first hundred steps of training are wasted on the trivial job of shrinking the logits: that is the steep part of the hockey stick. The fix is to make the logits small at initialization, so the prediction starts near uniform. The last layer computes \`h @ W2 + b2\`, so: small \`W2\`, zero \`b2\`.
:::

## Saturation: where gradients go to die

Now the histogram. Recall the backward pass of tanh from chapter 1: \`dz = dh * (1 - h²)\`.

:::predict id=saturate
A hidden neuron outputs \`h = 0.999\` for some example. An incoming gradient \`dh\` arrives during backprop. Roughly how much of it passes through the tanh to the neuron's weights?
- [ ] All of it
- [ ] About half
- [x] About 0.2%
- [ ] It is amplified
---
\`1 - 0.999² ≈ 0.002\`. The neuron is in the flat tail of the tanh, where changing its input barely changes its output, so the loss is nearly insensitive to its weights and the gradient is multiplied by almost zero. This is **saturation**. If a neuron is saturated for *every* example, it receives no gradient at all and can never learn: a **dead neuron**. The same happens to a ReLU neuron whose input is negative for every example (gradient exactly zero, forever), which can be caused by bad initialization or by one oversized update that knocks it out during training. Your histogram shows most activations in the saturated region: the network is learning with most of its gradient signal switched off.
:::

Why are the pre-activations so large? Each one is a sum: \`Σ x_i * w_i\` over the 30 inputs.

:::predict id=fanin
The 30 inputs \`x_i\` and the 30 weights \`w_i\` are all independent with mean 0 and standard deviation 1. What is the standard deviation of the pre-activation \`Σ x_i * w_i\`?
- [ ] 1
- [x] √30 ≈ 5.5
- [ ] 30
- [ ] 1/√30 ≈ 0.18
---
Variances of independent terms add. Each product \`x_i * w_i\` has variance 1, so the sum of 30 of them has variance 30 and standard deviation \`√30 ≈ 5.5\`. A tanh fed values with a spread of 5.5 is saturated most of the time. To keep the pre-activation at a standard deviation near 1, scale the weights by \`1/√fan_in\`, where \`fan_in\` is the number of inputs to the neuron. That single idea is what the Xavier/Glorot and Kaiming/He initialization schemes are. Kaiming initialization adds a **gain** that compensates for the nonlinearity squashing the signal: \`std = gain / √fan_in\`, with gain \`5/3\` for tanh and \`√2\` for ReLU.
:::

:::code id=init title="Fix the initialization"
Rewrite \`init_params\` so that the network starts healthy. Keep the same keys and shapes (\`H=200\`, \`E=10\`). The tests measure, on the first 1000 training examples:

- loss at initialization **below 3.4**
- fraction of saturated hidden activations (\`|h| > 0.99\`) **below 20%**
- the hidden layer must still be alive: standard deviation of \`h\` **above 0.3**

\`randn(*shape, scale=s)\` multiplies standard normal samples by \`s\`; \`zeros(*shape)\` gives zeros.
--- setup
#use: base
--- starter
import lab

def init_params(H=200, E=10):
    np.random.seed(0)
    return {"C": randn(27, E), "W1": randn(3 * E, H), "b1": randn(H), "W2": randn(H, 27), "b2": randn(27)}

p = init_params()
X, Y = Xtr[:1000], Ytr[:1000]
h = np.tanh(preact(p, X).data)
print(f"loss at initialization: {cross_entropy(forward(p, X), Y).item():.3f}   (log 27 = {np.log(27):.3f})")
print(f"saturated: {(np.abs(h) > 0.99).mean():.3f}   std of h: {h.std():.3f}")
lab.hist(h, title="hidden activations at initialization")
lab.plot(smooth(train(p, 2000)), title="training loss (averaged over 50 steps)", xlabel="step / 50")
--- tests
_p = init_params()
assert set(_p) == {"C", "W1", "b1", "W2", "b2"}, "keep the same parameter names"
assert _p["W1"].shape == (30, 200) and _p["W2"].shape == (200, 27), "keep the same shapes (H=200, E=10)"
_X, _Y = Xtr[:1000], Ytr[:1000]
_l = cross_entropy(forward(_p, _X), _Y).item()
_h = np.tanh(preact(_p, _X).data)
_sat = (np.abs(_h) > 0.99).mean()
assert _h.std() > 0.3, f"std of hidden activations is {_h.std():.3f}: you shrank the first layer so much that the hidden layer is nearly switched off. (With all-zero W1 every neuron computes the same thing and they can never become different.) Aim for pre-activations with a standard deviation around 1."
assert _sat < 0.2, f"{_sat:.0%} of hidden activations are saturated; get it below 20%. The pre-activation std is about scale * sqrt(30) for W1, plus the bias. Scale W1 by about (5/3) / sqrt(fan_in), and make b1 zero or tiny."
assert _l < 3.4, f"loss at initialization is {_l:.2f}; it should be below 3.4 (uniform is 3.296). The logits are h @ W2 + b2: make W2 small (scale 0.01) and b2 zero."
--- solution
def init_params(H=200, E=10):
    np.random.seed(0)
    return {"C": randn(27, E), "W1": randn(3 * E, H, scale=(5 / 3) / (3 * E) ** 0.5), "b1": zeros(H),
            "W2": randn(H, 27, scale=0.01), "b2": zeros(27)}
--- hint
Two separate problems, two separate fixes. First the loss: the logits are \`h @ W2 + b2\`. Make them near zero at initialization.
--- hint
\`"W2": randn(H, 27, scale=0.01)\` and \`"b2": zeros(27)\` give an initial loss near 3.30. Do not set \`W2\` to exactly zero as a habit: for hidden layers that would be fatal, and small random values are just as good here.
--- hint
For saturation: the hidden layer has \`fan_in = 3 * E = 30\`. Use \`randn(3 * E, H, scale=(5/3) / (3 * E)**0.5)\` for \`W1\` and \`zeros(H)\` for \`b1\`.
--- debrief
Compare the training curve with the one from the careless version: the hockey stick is gone, because the network no longer spends its first steps undoing its own initialization, and it ends lower after the same number of steps. Since every extra layer multiplies these effects, the damage from bad initialization grows with depth: this shallow model survived it, a deep one would not train at all. The habit to take away: **before training anything, compute the loss on one batch and compare it with \`log(number of classes)\`.** It takes ten seconds and catches a whole family of bugs (bad init, wrong loss, mislabeled data, a broken output layer).
:::

## Depth makes it a balancing act

In a deep network each layer multiplies the scale of the signal by some factor. If the factor is below 1, activations shrink toward zero layer by layer (and so do the gradients flowing back): **vanishing**. If it is above 1, a tanh network saturates and a ReLU network explodes. The gain in Kaiming initialization is the value that keeps the factor at about 1.

:::code id=deep title="Six layers, four gains"
Pure NumPy, forward pass only: push random data through six tanh layers of width 100, with weights scaled by \`gain / sqrt(fan_in)\`. Run it and read the table: what happens to the standard deviation and the saturation as you go deeper, for each gain? Which gain keeps the layers looking the same?
--- starter
import numpy as np
import lab

def run(gain, layers=6, width=100, n=1000):
    rng = np.random.RandomState(0)
    x = rng.randn(n, width)
    print(f"gain {gain:.2f}")
    for i in range(layers):
        W = rng.randn(width, width) * gain / np.sqrt(width)
        x = np.tanh(x @ W)
        print(f"   layer {i + 1}: std {x.std():.3f}   saturated {(np.abs(x) > 0.97).mean():6.1%}")
    return x

outs = [run(g) for g in (0.5, 1.0, 5 / 3, 3.0)]
lab.hist(*outs, labels=["gain 0.5", "gain 1", "gain 5/3", "gain 3"], title="activations of the last layer")
:::

For years, getting this balance right was what made deep networks hard to train. Then came techniques that make networks far less sensitive to it: residual connections (chapter 9), better optimizers (chapter 8), and normalization layers.

## Batch normalization

The idea (Ioffe and Szegedy, 2015) is almost insolent. We want the pre-activations of each neuron to have roughly zero mean and unit standard deviation. So do not hope that initialization achieves it: **force it**. For each neuron, compute the mean and standard deviation of its pre-activation over the current batch, and standardize:

\`\`\`
xhat = (x - mean_over_batch) / sqrt(var_over_batch + eps)
out  = gamma * xhat + beta
\`\`\`

Standardizing is differentiable, so gradients flow through it (you will derive that backward pass in the next chapter). \`gamma\` and \`beta\` are learned per-neuron parameters, initialized to 1 and 0, that let the network undo the normalization where it wants to.

There is a catch. During training the output for one example now depends on the *other examples in the batch*. At inference time you want to process a single example, deterministically. So the layer keeps **running averages** of the mean and variance it sees during training, and uses those fixed numbers in evaluation mode. A batch-norm layer therefore behaves differently in training and in evaluation, and that is a rich source of bugs.

:::code id=batchnorm title="Implement batch norm (forward)"
Complete \`BatchNorm1d.__call__\` (plain NumPy, forward pass only).

- **Training mode** (\`self.training\` is \`True\`): normalize with the mean and variance of the batch (over axis 0; use the plain \`x.var(axis=0)\`), then update the running statistics: \`running = (1 - momentum) * running + momentum * batch_value\`.
- **Evaluation mode**: normalize with \`running_mean\` and \`running_var\`; do not update them.
- In both modes return \`gamma * xhat + beta\`, with \`xhat = (x - mean) / sqrt(var + eps)\`.
--- starter
import numpy as np

class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps, self.momentum = eps, momentum
        self.training = True
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.running_mean = np.zeros(dim)
        self.running_var = np.ones(dim)

    def __call__(self, x):
        ...


bn = BatchNorm1d(4)
x = np.random.randn(32, 4) * [1, 5, 0.1, 20] + [0, 3, -2, 100]
out = bn(x)
print("batch means:", out.mean(axis=0).round(4))
print("batch stds: ", out.std(axis=0).round(4))
--- tests
import numpy as np
_r = np.random.RandomState(0)
_bn = BatchNorm1d(3)
_x = _r.randn(64, 3) * [1, 5, 20] + [0, 3, 100]
_o = _bn(_x)
assert _o is not None and _o.shape == (64, 3), "return the normalized array, same shape as x"
assert np.allclose(_o.mean(0), 0, atol=1e-7) and np.allclose(_o.std(0), 1, atol=1e-3), f"in training mode each column of the output should have mean 0 and std 1 over the batch; got means {_o.mean(0).round(3)}, stds {_o.std(0).round(3)}"
assert np.allclose(_bn.running_mean, 0.1 * _x.mean(0)), f"after one training batch, running_mean should be 0.9 * 0 + 0.1 * batch_mean = {(0.1 * _x.mean(0)).round(3)}, got {np.round(_bn.running_mean, 3)}"
assert np.allclose(_bn.running_var, 0.9 + 0.1 * _x.var(0)), "after one training batch, running_var should be 0.9 * 1 + 0.1 * batch_var"
_bn.gamma, _bn.beta = np.array([2.0, 1.0, 1.0]), np.array([0.0, 0.5, 0.0])
_o = _bn(_x)
assert np.allclose(_o.std(0), [2, 1, 1], atol=1e-3) and np.allclose(_o.mean(0), [0, 0.5, 0], atol=1e-7), "gamma should scale and beta should shift the normalized output"
for _ in range(200):
    _bn(_r.randn(64, 3) * [1, 5, 20] + [0, 3, 100])
_bn.training = False
_rm, _rv = _bn.running_mean.copy(), _bn.running_var.copy()
_one = np.array([[0.0, 3.0, 100.0]])
_o = _bn(_one)
assert np.all(np.isfinite(_o)), "evaluation mode must work on a single example (batch statistics of one example are meaningless: the variance is 0)"
assert np.allclose(_o, _bn.gamma * (_one - _rm) / np.sqrt(_rv + 1e-5) + _bn.beta), "in evaluation mode, normalize with running_mean and running_var"
assert np.array_equal(_rm, _bn.running_mean) and np.array_equal(_rv, _bn.running_var), "evaluation mode must not update the running statistics"
assert abs(_o).max() < 0.5, "after 200 training batches the running statistics should be close to the true ones, so the 'average' example should map to nearly 0"
--- solution
import numpy as np

class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps, self.momentum = eps, momentum
        self.training = True
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.running_mean = np.zeros(dim)
        self.running_var = np.ones(dim)

    def __call__(self, x):
        if self.training:
            mean, var = x.mean(axis=0), x.var(axis=0)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            mean, var = self.running_mean, self.running_var
        xhat = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * xhat + self.beta
--- hint
Branch on \`self.training\` to choose \`mean\` and \`var\`; everything after that is shared between the two modes.
--- hint
Training branch: \`mean, var = x.mean(axis=0), x.var(axis=0)\`, then update both running statistics with the momentum formula.
--- hint
Shared ending: \`xhat = (x - mean) / np.sqrt(var + self.eps)\`; \`return self.gamma * xhat + self.beta\`.
--- debrief
You have just implemented the layer that made very deep networks routinely trainable, and also the layer with the worst reputation for bugs. The classic ones: evaluating in training mode (results depend on what else is in the batch; a batch of one gives garbage), tiny batches (noisy statistics), and train/test distribution shift (running statistics no longer match the data). That is why modern architectures prefer normalizations that do not couple examples: **layer norm**, which normalizes across the *features of one example* instead of across the batch, behaves identically in training and evaluation. It is what transformers use, and you will write it in chapter 9.
:::

:::predict id=bnbias
A linear layer \`x @ W + b\` is immediately followed by batch normalization. What is the role of the bias \`b\`?
- [ ] It sets the mean of the normalized output
- [x] None: it is subtracted out again, and its gradient is exactly zero
- [ ] It doubles the effective learning rate of \`beta\`
- [ ] It prevents division by zero
---
Batch norm subtracts the batch mean of each column. Adding a constant \`b\` to a column shifts its mean by exactly \`b\`, so the subtraction removes it: the output does not depend on \`b\` at all, hence its gradient is zero and it never changes. It is a wasted parameter; the batch-norm \`beta\` does the job of a bias instead. This is why you see \`nn.Linear(..., bias=False)\` in front of normalization layers in well-written code.
:::

:::code id=bnhelps title="Does it rescue a bad initialization?"
The one-hidden-layer model is too shallow to show the full effect, so this cell builds a network with **five** tanh layers, in three versions: weights of scale 1 (careless), the same with batch norm before every tanh, and Kaiming initialization without batch norm. Batch norm is written with nanograd operations so gradients flow through it. Predict the order of the three final losses, then run it (about ten seconds).
--- setup
#use: base
--- starter
import lab

L, H, E = 5, 100, 10

def make(scale, use_bn):
    np.random.seed(0)
    p = {"C": randn(27, E)}
    fan_in = 3 * E
    for i in range(L):
        p[f"W{i}"] = randn(fan_in, H, scale=scale(fan_in))
        p[f"b{i}"] = zeros(H)
        if use_bn:
            p[f"gamma{i}"], p[f"beta{i}"] = ones(H), zeros(H)
        fan_in = H
    p["Wout"], p["bout"] = randn(H, 27, scale=0.01), zeros(27)
    return p

def batchnorm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=0, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=0, keepdims=True)
    return gamma * (x - mean) * (var + eps) ** -0.5 + beta

def deep_forward(p, X, stats=None):
    x = p["C"][X].reshape(-1, 3 * E)
    for i in range(L):
        x = x @ p[f"W{i}"] + p[f"b{i}"]
        if f"gamma{i}" in p:
            x = batchnorm(x, p[f"gamma{i}"], p[f"beta{i}"])
        x = x.tanh()
        if stats is not None:
            stats.append((np.abs(x.data) > 0.97).mean())
    return x @ p["Wout"] + p["bout"]

def run(p, steps=1000):
    rng = np.random.RandomState(0)
    opt = SGD(list(p.values()), lr=0.1)
    losses = []
    for _ in range(steps):
        ix = rng.randint(0, len(Xtr), 32)
        loss = cross_entropy(deep_forward(p, Xtr[ix]), Ytr[ix])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return smooth(losses)

configs = {
    "scale 1": make(lambda fan_in: 1.0, False),
    "scale 1 + batch norm": make(lambda fan_in: 1.0, True),
    "Kaiming, no batch norm": make(lambda fan_in: (5 / 3) / fan_in**0.5, False),
}
curves = []
for name, p in configs.items():
    stats = []
    deep_forward(p, Xtr[:1000], stats)
    curve = run(p)
    curves.append(curve)
    print(f"{name:>24}: saturated per layer at init {[f'{s:.0%}' for s in stats]}  final loss {curve[-1]:.3f}")

lab.plot(*curves, labels=list(configs), title="5 tanh layers: training loss (averaged over 50 steps)", xlabel="step / 50")
:::

What you should have seen: with weights of scale 1, around 80% of every layer is saturated and the network learns slowly. Batch norm brings saturation down to a few percent at every depth **without touching the initialization**, and recovers much of the lost ground. But the carefully initialized network without batch norm still did best in this short run. That is the honest picture: normalization makes a network *tolerant* of bad scales, which is what makes very deep models practical; it is not a reason to stop thinking about scales. In practice you use both.

## The third diagnostic: how big are the updates?

The loss at initialization and the activation histograms are checks you do before training. During training, the most informative single quantity is the **update-to-data ratio**: for each weight matrix, how large is the change applied in one step, compared with the weights themselves?

\`\`\`
ratio = std(lr * grad) / std(weights)
\`\`\`

A widely used rule of thumb (Karpathy's) is that this should be around \`1e-3\`, that is \`-3\` on a log10 scale. Far above (say \`-1\`): the weights are being thrown around; the learning rate is too high for that layer. Far below (say \`-5\`): that layer is barely learning; the learning rate is too low, or its gradients are vanishing.

:::code id=ratio title="Watch the update ratio"
Run it with the given learning rate of 0.1. Then try \`lr = 1.0\` and \`lr = 0.001\` and see where the curves sit. The rule of thumb is the line at \`-3\`.
--- setup
#use: base
--- starter
import lab

lr = 0.1

np.random.seed(0)
p = {"C": randn(27, 10), "W1": randn(30, 200, scale=(5 / 3) / 30**0.5), "b1": zeros(200),
     "W2": randn(200, 27, scale=0.01), "b2": zeros(27)}
opt = SGD(list(p.values()), lr=lr)
track = {"C": [], "W1": [], "W2": []}
for step in range(1000):
    ix = np.random.randint(0, len(Xtr), 32)
    loss = cross_entropy(forward(p, Xtr[ix]), Ytr[ix])
    opt.zero_grad(); loss.backward()
    for k in track:
        track[k].append(np.log10(lr * p[k].grad.std() / p[k].data.std()))
    opt.step()

lab.plot(*[smooth(v, 20) for v in track.values()], np.full(50, -3.0), labels=list(track) + ["rule of thumb"],
         title=f"log10(update / data), lr = {lr}", xlabel="step / 20")
:::

Notice the output layer \`W2\` in that plot: its ratio sits near \`-1\`, two orders of magnitude above the others, and comes down only slowly. That is a side effect of the fix you made earlier. Shrinking \`W2\` by 100 to get a sane initial loss made its *data* tiny, so the same update is relatively huge, until the weights have grown. Diagnostics interact; you learn to read them together.

:::reflect id=bn
Batch normalization makes training much less sensitive to initialization. Explain why, and then name at least two costs or risks it introduces.
---
Bad initialization hurts by producing pre-activations with the wrong scale: too large and the nonlinearity saturates (gradients vanish), too small and the signal dies out, and the error compounds with depth. Batch norm removes the dependence on scale directly: whatever the weights are, each neuron's pre-activation is re-standardized to zero mean and unit variance over the batch, at every layer and at every step, so the nonlinearity always operates in its useful range. Costs: (1) each example's output depends on the other examples in its batch, which is a mathematically odd coupling and acts as noise; (2) training and evaluation behave differently (batch statistics versus running averages), a classic source of bugs, e.g. forgetting to switch to evaluation mode, or evaluating on data whose statistics differ; (3) it performs poorly with small batches, where the statistics are noisy; (4) it makes the preceding bias redundant, and more generally makes the code harder to reason about. These are the reasons layer norm and similar per-example normalizations replaced it in transformers.
:::

## What you now know

Three instruments, in the order you use them:

| Check | Healthy | If not |
|---|---|---|
| Loss at initialization | ≈ \`log(classes)\` | output layer too large; wrong loss; broken labels |
| Activation histograms | spread out, little mass at the extremes | rescale weights by \`gain / √fan_in\`; add normalization |
| Update-to-data ratio | around \`1e-3\` | adjust the learning rate; look for vanishing gradients |

Plus the mechanics of batch norm and why its train/eval split is dangerous. Next, you take the autograd engine away again and backpropagate through this network by hand, including through batch norm.
`,s=`# Backprop ninja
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

## Why do this when \`loss.backward()\` exists

Because the abstraction leaks. Gradients that vanish in saturated units, dead ReLUs, updates that explode, a layer that silently receives no gradient because the graph was cut by a stray \`.data\` or \`.detach()\`: none of these raise an error. They show up as a model that trains badly, and you can only reason about them if you know what \`backward()\` is doing at each node.

There is a second reason. Being able to derive a backward pass is what lets you write a new layer, read a paper that says "the gradient with respect to the attention logits is…", or notice that an implementation is wrong. This chapter is a workout for exactly that skill. It is short, and the exercises are hard. Use paper.

The method never changes:

1. Write the forward pass as a sequence of **small** steps, each one simple.
2. Walk the steps in reverse. For each one, turn "gradient of the output" into "gradient of the inputs" using its local derivative.
3. If a variable is used in more than one place, **add** the gradients from each use.
4. Check shapes at every line: \`dx\` has the shape of \`x\`. Check the result numerically.

## Warm-up: the embedding lookup

The forward pass is \`emb = C[X]\`: row \`X[n, t]\` of the table \`C\` is copied to position \`[n, t]\` of the output. You have met this once already: the neural bigram of chapter 4 was an embedding lookup \`W[xs]\`.

:::predict id=unused
In one minibatch, the character \`q\` never appears in any context. After backprop, what is the gradient of the loss with respect to \`q\`'s row of the embedding table?
- [ ] Small but nonzero: every parameter affects the loss a little
- [x] Exactly zero
- [ ] Equal to the average gradient of the other rows
- [ ] Undefined (NaN)
---
That row was never read during the forward pass, so the loss does not depend on it and its gradient is exactly zero. Embedding gradients are **sparse**: only the rows that were looked up receive anything. Conversely, a row that was looked up several times (the \`.\` padding row appears in a large share of contexts) receives the **sum** of the gradients from every position where it was used: the "used many times, gradients add" rule again.
:::

:::code id=embed title="Backward through an embedding"
Write \`embedding_backward(demb, X, vocab_size)\`.

- Forward was \`emb = C[X]\` with \`C\` of shape \`(vocab_size, E)\` and \`X\` an integer array of shape \`(n, T)\`, so \`emb\` and \`demb\` have shape \`(n, T, E)\`.
- Return \`dC\`, shape \`(vocab_size, E)\`: each row accumulates the gradients from every position where that row was used.

Beware: \`dC[X] += demb\` is **wrong** when an index appears more than once (NumPy applies only one of the duplicate updates). Use a loop, or \`np.add.at(dC, X, demb)\`, which accumulates properly.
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
assert np.allclose(_got, _C.grad), "dC is wrong. If a row index appears several times in X, its gradients must ADD UP. \`dC[X] += demb\` silently drops duplicates; use np.add.at(dC, X, demb)."
--- solution
def embedding_backward(demb, X, vocab_size):
    dC = np.zeros((vocab_size, demb.shape[-1]))
    np.add.at(dC, X, demb)
    return dC
--- hint
Start from \`dC = np.zeros((vocab_size, demb.shape[-1]))\`.
--- hint
The explicit version: \`for n in range(X.shape[0]): for t in range(X.shape[1]): dC[X[n, t]] += demb[n, t]\`. The one-liner \`np.add.at(dC, X, demb)\` does the same.
--- debrief
Indexing forward, scatter-add backward. Every "gather" operation (indexing, slicing, selecting the correct-class log-probability with \`logp[np.arange(n), y]\`) has this backward pass. The \`+=\` duplicate trap you just avoided is a real one: it is a silent wrong-gradient bug in hand-written NumPy code.
:::

## The real test: batch normalization

Batch norm is the standard exercise for a reason: every example's output depends on every other example through the mean and the variance, so \`x\` is used in three places and the gradient has three paths.

Here is the forward pass, broken into small steps (\`x\` has shape \`(n, d)\`; the statistics are per column):

\`\`\`python
mu   = x.mean(axis=0)            # (d,)
xc   = x - mu                    # (n, d)   centered
var  = (xc**2).mean(axis=0)      # (d,)
inv  = (var + eps) ** -0.5       # (d,)     1 / std
xhat = xc * inv                  # (n, d)   standardized
out  = gamma * xhat + beta       # (n, d)
\`\`\`

Walk it backward. Two reminders that cover every line:

- A \`mean\` over \`n\` rows is a sum times \`1/n\`. Forward it reduces \`(n, d)\` to \`(d,)\`; backward it **broadcasts** the gradient back to \`(n, d)\` and multiplies by \`1/n\`.
- Where a \`(d,)\` quantity was broadcast against an \`(n, d)\` one (as \`mu\`, \`inv\`, \`gamma\`, \`beta\` are), its gradient is a **sum over axis 0**.

:::code id=bnsteps title="Batch norm backward, step by step"
\`batchnorm_forward(x, gamma, beta)\` is preloaded and returns \`(out, cache)\` with \`cache = (gamma, xc, var, inv, xhat, eps)\`. Write \`batchnorm_backward(dout, cache)\` returning \`(dx, dgamma, dbeta)\`, by computing the gradient of each intermediate in reverse order. \`xc\` is used twice (in \`var\` and in \`xhat\`): its gradient has two contributions.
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
First block: \`dgamma = (dout * xhat).sum(axis=0)\`, \`dbeta = dout.sum(axis=0)\`, \`dxhat = dout * gamma\`.
--- hint
\`xhat = xc * inv\`, where \`inv\` (shape \`(d,)\`) was broadcast: \`dinv = (dxhat * xc).sum(axis=0)\` and the first part of \`dxc\` is \`dxhat * inv\`.
--- hint
\`inv = (var + eps) ** -0.5\` is elementwise: \`dvar = dinv * -0.5 * (var + eps) ** -1.5\`. Then \`var\` is a mean of \`xc**2\` over \`n\` rows: the gradient is broadcast back with a factor \`1/n\` and the local derivative \`2 * xc\`: \`2 * xc * dvar / n\`.
--- hint
\`xc = x - mu\`: \`dx\` gets \`dxc\` directly, and \`dmu = -dxc.sum(axis=0)\` (minus sign, and summed because \`mu\` was broadcast). Finally \`mu\` is a mean of \`x\`, so each row of \`x\` gets \`dmu / n\`.
--- debrief
Ten mechanical lines. No single step required insight, only care. That is the point of decomposing: **any** differentiable computation, however intimidating, can be backpropagated by breaking it into steps this small. Before the next card, add a line to your cell that prints \`dx.sum(axis=0)\`, and look at it.
:::

:::predict id=dxsum
For any \`dout\`, what is the sum of batch norm's \`dx\` over the batch dimension, \`dx.sum(axis=0)\`?
- [x] Exactly zero for every column
- [ ] Equal to \`dout.sum(axis=0)\`
- [ ] Equal to \`gamma\`
- [ ] It depends on the data
---
Think about what the layer does, not the algebra. If you add the same constant to every example's \`x\` in a column, the batch mean rises by that constant and is subtracted right back out: the output does not change at all. So the loss is insensitive to a uniform shift of the inputs, and the directional derivative along "shift everything equally" (which is \`dx.sum(axis=0)\`) must be zero. The same argument shows the output is unchanged if you multiply every \`x\` by a constant, so \`(dx * xc).sum(axis=0)\` is zero too. Arguments like this let you sanity-check a gradient without computing it, and they are how experienced people spot a wrong formula at a glance.
:::

## Collapse it

The step-by-step version is correct but does more work than necessary. Substituting each line into the next and simplifying gives a single expression for \`dx\`. Deriving it is the classic pencil-and-paper exercise; here is its shape:

\`\`\`
dx = (gamma * inv / n) * ( n * dout  -  [something summed over the batch]  -  xhat * [something summed over the batch] )
\`\`\`

The two subtracted terms are precisely what enforce the two invariances from the card above: one removes the mean of the gradient (shift invariance), the other removes its component along \`xhat\` (scale invariance).

:::code id=bnfast title="Batch norm backward in one expression"
Write \`batchnorm_backward(dout, cache)\` again, computing \`dx\` in a single expression of the form shown above, using only \`gamma\`, \`inv\`, \`xhat\`, \`dout\` and \`n\`. Derive it on paper from your step-by-step version (substitute, and use \`xhat = xc * inv\`), or reason from the two invariances.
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
From the step version: \`dx = dxc - dxc.sum(0)/n\`, where \`dxc = dxhat*inv + 2*xc*dvar/n\`. The second term of \`dxc\` sums to zero over the batch (because \`xc\` does), so \`dx = dxhat*inv - (dxhat*inv).sum(0)/n + 2*xc*dvar/n\`.
--- hint
\`dvar = -0.5 * inv**3 * (dxhat * xc).sum(0)\`. Substitute, replace \`xc * inv\` by \`xhat\` everywhere, and \`dxhat\` by \`gamma * dout\`. Factor out \`gamma * inv / n\`.
--- hint
The result: \`dx = gamma * inv / n * (n * dout - dout.sum(axis=0) - xhat * (dout * xhat).sum(axis=0))\`.
--- debrief
This is the form used inside real frameworks. You have also seen, twice now (softmax-cross-entropy in chapter 3, batch norm here), the pattern that justifies fused operations: a chain of fragile little steps collapses into a short, stable expression. When you read a framework's source and find a hand-written backward for a composite op, this is why it is there.
:::

## Assemble: a language model with no autograd

Now the whole thing. The model from chapter 6, with batch norm, trained without a single call to \`backward()\`:

\`\`\`python
emb    = C[X]                                  # (n, 3, E)
flat   = emb.reshape(n, 3 * E)                 # (n, 3E)
hpre   = flat @ W1                             # (n, H)     no bias: batch norm follows
hbn, cache = batchnorm_forward(hpre, gamma, beta)
h      = np.tanh(hbn)                          # (n, H)
logits = h @ W2 + b2                           # (n, 27)
loss, dlogits = softmax_cross_entropy(logits, Y)
\`\`\`

:::code id=full title="You are the autograd"
Preloaded: \`softmax_cross_entropy\`, \`batchnorm_forward\`, and reference versions of \`batchnorm_backward\` and \`embedding_backward\` (the ones you just wrote). Complete \`loss_and_grads\` so that it returns the loss and a dict of gradients for all six parameters: \`C\`, \`W1\`, \`gamma\`, \`beta\`, \`W2\`, \`b2\`. The tests compare every gradient against nanograd's autograd.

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
Go line by line from the bottom of the forward pass. The last layer: \`grads["W2"] = h.T @ dlogits\`, \`grads["b2"] = dlogits.sum(axis=0)\`, \`dh = dlogits @ p["W2"].T\`.
--- hint
Through the tanh: \`dhbn = dh * (1 - h**2)\`. Through batch norm: \`dhpre, grads["gamma"], grads["beta"] = batchnorm_backward(dhbn, cache)\`.
--- hint
Through the first linear layer: \`grads["W1"] = flat.T @ dhpre\` and \`dflat = dhpre @ p["W1"].T\`. A reshape's backward pass is a reshape back: \`demb = dflat.reshape(emb.shape)\`. Then \`grads["C"] = embedding_backward(demb, X, 27)\`.
--- debrief
You trained a language model with batch norm and learned embeddings using only arithmetic you derived. Nothing inside a deep learning framework is beyond you now: \`loss.backward()\` does exactly this, generated automatically from the forward pass. From here on the course uses autograd without guilt, because you know what it stands for.
:::

:::reflect id=leaky
Give two concrete examples of training problems that produce **no error message** and can only be diagnosed by someone who understands what the backward pass is doing. For each, say what you would look at to confirm it.
---
Several good answers exist. (1) **Saturated activations**: tanh or sigmoid units pushed into their flat regions multiply incoming gradients by nearly zero, so earlier layers stop learning; confirm with a histogram of activations, or by comparing gradient magnitudes layer by layer. (2) **Dead ReLUs**: a unit whose pre-activation is negative for every example has zero gradient forever; confirm by measuring the fraction of units that never activate over a large batch. (3) **A cut graph**: a \`.detach()\`, a \`.data\`, a conversion to NumPy, or a non-differentiable operation (argmax, rounding) in the forward pass means some parameters receive exactly zero gradient; confirm by checking for parameters whose \`.grad\` is zero or \`None\` after \`backward()\`. (4) **Exploding gradients**: repeated multiplication through many layers or time steps makes the gradient huge and one update destroys the model; confirm by logging the gradient norm, and treat with clipping. (5) **Clipping the wrong thing**: clipping the *loss* (or using \`max\`/\`min\` on it) zeroes the gradient wherever the clip is active, which is very different from clipping the gradient. In every case the forward pass looks fine and the code runs; only the gradients reveal the problem.
:::

## What you now know

- The method: small steps forward, mirror them backward, add gradients where a value is reused, check shapes, check numerically.
- Gather forward ⇔ scatter-add backward. Mean forward ⇔ broadcast-and-divide backward.
- How to backpropagate through batch norm, step by step and in closed form, and how invariances (\`dx.sum(0) == 0\`) let you check a gradient by thought alone.

Next: what to do with the gradient once you have it.
`,c=`# Optimizers
> The gradient tells you which way is downhill. How far to step, and how much to trust each direction, is the optimizer's job. You will write the ones everybody uses: momentum, Adam, AdamW, warmup and cosine decay.

:::lib id=base
import numpy as np, random
from nanograd import Tensor, cross_entropy, randn, zeros, SGD, AdamW
words = open("names.txt").read().splitlines()
stoi = {c: i + 1 for i, c in enumerate(sorted(set("".join(words))))}
stoi["."] = 0
Xtr, Ytr = [], []
for _w in words:
    _c = [0, 0, 0]
    for _ch in _w + ".":
        Xtr.append(_c); Ytr.append(stoi[_ch]); _c = _c[1:] + [stoi[_ch]]
Xtr, Ytr = np.array(Xtr), np.array(Ytr)
:::

## What makes optimization hard

If the loss surface were a round bowl, plain gradient descent would be all you need: the gradient would point straight at the minimum. Real loss surfaces are not round. They are steep in some directions and nearly flat in others, by factors of thousands. That mismatch, called **ill-conditioning**, is the central difficulty, and every optimizer in this chapter is a response to it.

You can see the whole problem in two dimensions:

\`\`\`
f(w) = 0.5 * (w[0]**2 + 50 * w[1]**2)         gradient: [w[0], 50 * w[1]]
\`\`\`

A long valley: gentle along \`w[0]\`, fifty times steeper along \`w[1]\`. The minimum is at the origin.

:::predict id=maxlr
Consider the steep direction alone: \`f = 0.5 * 50 * w**2\`, gradient \`50 * w\`. A gradient step gives \`w ← w - lr * 50 * w = (1 - 50 * lr) * w\`. What is the largest learning rate for which this does not diverge?
- [ ] 1.0
- [ ] 0.5
- [x] 0.04
- [ ] 0.02
---
Each step multiplies \`w\` by \`(1 - 50·lr)\`. The iteration shrinks only if that factor is between -1 and 1, which requires \`lr < 2/50 = 0.04\`. In general, for curvature \`c\`, gradient descent is stable only for \`lr < 2/c\`. (At \`lr = 0.02 = 1/c\` the factor is 0: you land on the minimum in one step. Between 0.02 and 0.04 you overshoot and oscillate but still converge.) The consequence is brutal: **the steepest direction sets the speed limit for all directions**. With \`lr < 0.04\`, the gentle direction, with curvature 1, shrinks by a factor of at most \`(1 - 0.04) = 0.96\` per step. You crawl along the valley floor because of the valley walls.
:::

:::code id=gd title="Watch gradient descent struggle"
Run it. The left plot is the loss; the right is the path in the plane. Try \`lr = 0.039\` (just under the limit) and \`lr = 0.041\` (just over). Find, by experiment, the fixed learning rate that reaches the lowest loss in 100 steps, and notice how bad even that is.
--- starter
import numpy as np
import lab

grad = lambda w: np.array([w[0], 50 * w[1]])
loss = lambda w: 0.5 * (w[0] ** 2 + 50 * w[1] ** 2)

def gd(lr, steps=100):
    w = np.array([10.0, 1.0])
    path = [w.copy()]
    for _ in range(steps):
        w = w - lr * grad(w)
        path.append(w.copy())
    return np.array(path)

lrs = [0.005, 0.02, 0.039]
paths = [gd(lr) for lr in lrs]
lab.plot(*[[loss(w) for w in p] for p in paths], labels=[f"lr={lr}" for lr in lrs], logy=True, title="loss", xlabel="step")
lab.plot(*[(p[:, 0], p[:, 1]) for p in paths], labels=[f"lr={lr}" for lr in lrs], title="path in the (w0, w1) plane", xlabel="w0 (gentle)", ylabel="w1 (steep)")
for lr, p in zip(lrs, paths):
    print(f"lr={lr}: final loss {loss(p[-1]):.2e}")
:::

## Momentum

Look at the path with a learning rate near the limit: it zigzags across the valley while inching along it. The zigzag steps point in *alternating* directions; the steps along the valley floor all point the *same* way. So average the gradients over time: the alternating components cancel, the consistent ones add up.

**Momentum** keeps a running "velocity" \`v\` and steps along it:

\`\`\`
v ← beta * v + g          # accumulate: old velocity decays by beta, new gradient is added
w ← w - lr * v
\`\`\`

With \`beta = 0.9\`, a gradient that keeps pointing the same way builds up to a velocity of \`1/(1 - beta) = 10\` times the gradient: the effective learning rate along consistent directions is ten times larger, without raising the speed limit of the steep ones as much. A physical picture: a heavy ball rolling down the valley rather than a walker who forgets each step.

:::code id=momentum title="Implement momentum"
Write \`sgd_momentum(grad_fn, w0, lr, beta, steps)\`:

- \`grad_fn(w)\` returns the gradient at \`w\` (a NumPy array like \`w\`); \`w0\` is the starting point.
- Start with velocity zero. For each step: \`v = beta * v + g\`, then \`w = w - lr * v\` (this is PyTorch's convention).
- Return an array of shape \`(steps + 1, len(w0))\`: the starting point followed by the position after every step.
--- starter
import numpy as np
import lab

def sgd_momentum(grad_fn, w0, lr, beta, steps):
    ...


grad = lambda w: np.array([w[0], 50 * w[1]])
loss = lambda w: 0.5 * (w[0] ** 2 + 50 * w[1] ** 2)
w0 = np.array([10.0, 1.0])
plain = sgd_momentum(grad, w0, lr=0.02, beta=0.0, steps=100)
heavy = sgd_momentum(grad, w0, lr=0.02, beta=0.9, steps=100)
lab.plot([loss(w) for w in plain], [loss(w) for w in heavy], labels=["beta = 0 (plain GD)", "beta = 0.9"], logy=True, title="loss", xlabel="step")
lab.plot((plain[:, 0], plain[:, 1]), (heavy[:, 0], heavy[:, 1]), labels=["beta = 0", "beta = 0.9"], title="path", xlabel="w0", ylabel="w1")
print(f"final loss: plain {loss(plain[-1]):.2e} | momentum {loss(heavy[-1]):.2e}")
--- tests
import numpy as np
_g = lambda w: np.array([w[0], 50 * w[1]])
_w0 = np.array([10.0, 1.0])
_p = sgd_momentum(_g, _w0, 0.02, 0.9, 50)
assert _p is not None, "return the trajectory"
_p = np.asarray(_p)
assert _p.shape == (51, 2), f"trajectory should have shape (steps + 1, 2) = (51, 2), got {_p.shape}"
assert np.allclose(_p[0], [10.0, 1.0]), "the first row should be the starting point w0"
assert np.allclose(_w0, [10.0, 1.0]), "w0 was modified in place; work on a copy (and append copies to the trajectory)"
_w, _v, _ref = _w0.copy(), np.zeros(2), [_w0.copy()]
for _ in range(50):
    _v = 0.9 * _v + _g(_w); _w = _w - 0.02 * _v; _ref.append(_w.copy())
assert np.allclose(_p[1], _ref[1]), f"after one step from zero velocity, momentum equals a plain gradient step: expected {_ref[1]}, got {_p[1]}"
assert np.allclose(_p, np.array(_ref)), "trajectory differs from v = beta * v + g; w = w - lr * v. (If all rows are identical you are appending the same array object each step: append w.copy().)"
_q = np.asarray(sgd_momentum(_g, _w0, 0.02, 0.0, 5))
assert np.allclose(_q[-1], [10 * 0.98**5, 0.0]), "with beta = 0 this must reduce to plain gradient descent"
--- solution
import numpy as np

def sgd_momentum(grad_fn, w0, lr, beta, steps):
    w = np.array(w0, dtype=float)
    v = np.zeros_like(w)
    path = [w.copy()]
    for _ in range(steps):
        v = beta * v + grad_fn(w)
        w = w - lr * v
        path.append(w.copy())
    return np.array(path)
--- hint
Initialize \`w = np.array(w0, dtype=float)\` (a copy) and \`v = np.zeros_like(w)\`.
--- hint
Each step: \`v = beta * v + grad_fn(w)\`, then \`w = w - lr * v\`, then \`path.append(w.copy())\`.
--- debrief
Same learning rate, and momentum ends about a thousand times lower. Note what it cost: one extra array the size of the parameters, and one hyperparameter that is almost always 0.9. Look at the path too: momentum overshoots and spirals in, like the heavy ball it imitates. A momentum that is too high for the problem makes the loss oscillate with a slow period, a signature worth remembering.
:::

## Adam: a learning rate per parameter

Momentum fixes the zigzag but still uses one learning rate for every parameter. In a deep network different parameters live at wildly different gradient scales: you saw in chapter 6 that the update-to-data ratios of different layers can differ by a factor of 100. The natural fix is to **normalize each parameter's step by the typical size of its own gradient**.

Adam (Kingma and Ba, 2014) keeps two running averages per parameter:

\`\`\`
m ← beta1 * m + (1 - beta1) * g           # average gradient            (momentum; beta1 = 0.9)
v ← beta2 * v + (1 - beta2) * g**2        # average squared gradient    (scale;    beta2 = 0.999)

m_hat = m / (1 - beta1**t)                # bias correction, t = 1, 2, 3, ...
v_hat = v / (1 - beta2**t)

w ← w - lr * m_hat / (sqrt(v_hat) + eps)
\`\`\`

The update is the (smoothed) gradient divided by its own (smoothed) magnitude. The **bias correction** exists because \`m\` and \`v\` start at zero: after one step \`m = 0.1 * g\`, an underestimate by a factor of 10. Dividing by \`1 - beta1**t\` (which is 0.1 at \`t = 1\` and approaches 1 later) undoes exactly that startup bias.

:::predict id=adamstep
Two parameters. On the first training step, one has gradient \`0.0001\`, the other has gradient \`10000\`. With Adam at \`lr = 0.001\`, how large is the first update to each?
- [ ] \`1e-7\` and \`10\`: proportional to the gradient
- [x] About \`0.001\` for both
- [ ] \`0.001\` for the large one, almost nothing for the small one
- [ ] Both are zero because \`m\` and \`v\` start at zero
---
At \`t = 1\`, after bias correction, \`m_hat = g\` and \`v_hat = g²\`, so the update is \`lr * g / (|g| + eps) ≈ lr * sign(g)\`. Both parameters move by about \`lr = 0.001\`, regardless of an eight-orders-of-magnitude difference in gradient. Adam is nearly **invariant to the scale of the gradient**: the learning rate is, roughly, the size of the step in parameter units. This is why \`lr = 1e-3\` or \`3e-4\` is a reasonable default across very different models, and why Adam tolerates badly scaled layers that would stall SGD. It also explains a subtle failure: a parameter whose gradient is pure noise still moves by about \`lr\` per step.
:::

:::code id=adam title="Implement Adam"
Write \`adam(grad_fn, w0, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8)\` with the update rule above. Return the trajectory, shape \`(steps + 1, len(w0))\`, like \`sgd_momentum\`. The step counter \`t\` used in the bias correction starts at 1.
--- starter
import numpy as np
import lab

def adam(grad_fn, w0, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    ...


grad = lambda w: np.array([w[0], 50 * w[1]])
loss = lambda w: 0.5 * (w[0] ** 2 + 50 * w[1] ** 2)
path = adam(grad, np.array([10.0, 1.0]), lr=0.3, steps=100)
lab.plot([loss(w) for w in path], logy=True, title="Adam on the valley: loss", xlabel="step")
lab.plot((path[:, 0], path[:, 1]), title="path", xlabel="w0", ylabel="w1")
print("first step moved each coordinate by:", np.abs(path[1] - path[0]))
--- tests
import numpy as np
_g = lambda w: np.array([w[0], 50 * w[1]])
_w0 = np.array([10.0, 1.0])
_p = adam(_g, _w0, 0.1, 30)
assert _p is not None, "return the trajectory"
_p = np.asarray(_p)
assert _p.shape == (31, 2), f"trajectory should have shape (31, 2), got {_p.shape}"
assert np.allclose(np.abs(_p[1] - _p[0]), 0.1, atol=1e-6), f"the first Adam step should move every coordinate by almost exactly lr = 0.1 (see the prediction card), but yours moved by {np.abs(_p[1] - _p[0])}. Check the bias correction: m_hat = m / (1 - beta1**t) with t starting at 1."
_w, _m, _v, _ref = _w0.copy(), np.zeros(2), np.zeros(2), [_w0.copy()]
for _t in range(1, 31):
    _gr = _g(_w)
    _m = 0.9 * _m + 0.1 * _gr; _v = 0.999 * _v + 0.001 * _gr**2
    _w = _w - 0.1 * (_m / (1 - 0.9**_t)) / (np.sqrt(_v / (1 - 0.999**_t)) + 1e-8)
    _ref.append(_w.copy())
_bad = next((i for i in range(31) if not np.allclose(_p[i], _ref[i], atol=1e-9)), None)
assert _bad is None, f"trajectory matches the reference until step {_bad - 1 if _bad else 0}, then differs. Common causes: t not incremented every step; sqrt applied to v instead of v_hat; eps inside the square root; the bias-corrected values written back into m and v."
_big = np.asarray(adam(lambda w: 1e6 * _g(w), _w0, 0.1, 30))
assert np.allclose(_big, _p, atol=1e-6), "multiplying the gradient by a million should leave Adam's trajectory essentially unchanged"
--- solution
import numpy as np

def adam(grad_fn, w0, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    w = np.array(w0, dtype=float)
    m, v = np.zeros_like(w), np.zeros_like(w)
    path = [w.copy()]
    for t in range(1, steps + 1):
        g = grad_fn(w)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(w.copy())
    return np.array(path)
--- hint
Loop \`for t in range(1, steps + 1):\` so \`t\` starts at 1. Keep \`m\` and \`v\` as the raw running averages.
--- hint
Compute the corrected versions into **new** variables each step: \`m_hat = m / (1 - beta1**t)\`, \`v_hat = v / (1 - beta2**t)\`. Do not overwrite \`m\` and \`v\` with them.
--- hint
\`w = w - lr * m_hat / (np.sqrt(v_hat) + eps)\`: \`eps\` is added outside the square root.
--- debrief
The last test is the essence of Adam: scale the gradient by a million and nothing changes. The path shows the other side of that property. Both coordinates move at the same speed regardless of curvature, so the steep direction no longer dictates the pace of the gentle one. But since Adam's step size does not shrink as the gradient shrinks, it overshoots and jitters around the minimum at a scale set by \`lr\`. That is why Adam is almost always paired with a learning-rate schedule that decays toward the end.
:::

## AdamW: weight decay done right

**Weight decay** shrinks every weight slightly toward zero at each step. As you saw in chapter 4, it is the neural version of smoothing: it discourages large weights and with them overconfident, overfitted functions.

With plain SGD, weight decay is identical to adding an L2 penalty \`0.5 * wd * w²\` to the loss: the penalty's gradient, \`wd * w\`, is exactly the shrinkage. With Adam the two are **not** the same. If you add the penalty to the loss, its gradient passes through Adam's normalization and gets divided by \`sqrt(v)\`: parameters with large gradients get almost no decay, parameters with small gradients get a lot. **AdamW** (Loshchilov and Hutter, 2017) fixes this by *decoupling* the decay, applying it directly to the weights, outside the adaptive step:

\`\`\`
w ← w - lr * wd * w                              # decay: the same proportional shrink for everyone
w ← w - lr * m_hat / (sqrt(v_hat) + eps)         # the usual Adam step
\`\`\`

Two conventions worth knowing: weight decay is applied to weight matrices and embeddings, but **not to biases or normalization gains** (shrinking those toward zero makes no sense); and typical values are 0.01 to 0.1. AdamW is the default optimizer for transformers. \`nanograd.AdamW\` is this algorithm; its source is 15 lines, read it.

:::code id=compare title="SGD versus Adam on a real model"
Two five-layer tanh networks on the names data: one carefully initialized (Kaiming), one with weights of scale 1 as in chapter 6. Each is trained with SGD at \`lr = 0.1\` (found by a range test) and with AdamW at its default-ish \`lr = 0.001\`. Predict which combination suffers most, then run it (about ten seconds).
--- setup
#use: base
--- starter
import lab

L, H, E = 5, 100, 10

def make(scale):
    np.random.seed(0)
    p, fan_in = {"C": randn(27, E)}, 3 * E
    for i in range(L):
        p[f"W{i}"], p[f"b{i}"] = randn(fan_in, H, scale=scale(fan_in)), zeros(H)
        fan_in = H
    p["Wout"], p["bout"] = randn(H, 27, scale=0.01), zeros(27)
    return p

def forward(p, X):
    x = p["C"][X].reshape(-1, 3 * E)
    for i in range(L):
        x = (x @ p[f"W{i}"] + p[f"b{i}"]).tanh()
    return x @ p["Wout"] + p["bout"]

def run(p, opt, steps=1000):
    rng = np.random.RandomState(0)
    losses = []
    for _ in range(steps):
        ix = rng.randint(0, len(Xtr), 32)
        loss = cross_entropy(forward(p, Xtr[ix]), Ytr[ix])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return np.array(losses).reshape(-1, 50).mean(axis=1)

inits = {"Kaiming": lambda f: (5 / 3) / f**0.5, "scale 1": lambda f: 1.0}
opts = {"SGD lr=0.1": lambda ps: SGD(ps, lr=0.1), "AdamW lr=0.001": lambda ps: AdamW(ps, lr=0.001)}
curves, labels = [], []
for iname, scale in inits.items():
    for oname, mk in opts.items():
        p = make(scale)
        c = run(p, mk(list(p.values())))
        curves.append(c); labels.append(f"{iname}, {oname}")
        print(f"{labels[-1]:>28}: final loss {c[-1]:.3f}")
lab.plot(*curves, labels=labels, title="training loss (averaged over 50 steps)", xlabel="step / 50")
:::

On the well-initialized network the two optimizers tie: a tuned SGD is a strong optimizer, and that remains true at scale (it is still widely used for convolutional networks). On the badly scaled network, SGD suffers much more than Adam, whose per-parameter normalization absorbs part of the scale problem. That is the practical case for Adam: not that it reaches a better optimum, but that it is **forgiving**, which matters most when the model is new and nothing is tuned yet.

## Schedules

The right learning rate is not constant over training.

- **At the start**, the network is in a wild region: gradients are large and erratic, and Adam's estimates \`v\` are based on only a few samples. Big steps here can do damage that is hard to undo. So you **warm up**: increase the learning rate linearly from near zero over the first few hundred or thousand steps.
- **At the end**, you want to settle into a minimum rather than bounce around it (recall the drop in your loss when you decayed the rate in chapter 5). So you **decay**: the standard choice is half a cosine wave from the peak rate down to a small minimum.

Linear warmup followed by cosine decay is the schedule behind most modern language models.

:::code id=schedule title="Warmup and cosine decay"
Write \`lr_at(step, max_lr, warmup, total, min_lr=0.0)\` for 0-indexed \`step\`:

- **Warmup**, for \`step < warmup\`: linear, \`max_lr * (step + 1) / warmup\` (so the last warmup step reaches \`max_lr\`, and step 0 is not zero).
- **Cosine decay**, for \`warmup <= step < total\`: with \`progress = (step - warmup) / (total - warmup)\` going from 0 to 1, the rate is \`min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))\`.
- **After the end**, for \`step >= total\`: \`min_lr\`.
--- starter
import math
import lab

def lr_at(step, max_lr, warmup, total, min_lr=0.0):
    ...


lab.plot([lr_at(s, 6e-4, 100, 1000, 6e-5) for s in range(1100)], title="learning rate schedule", xlabel="step", ylabel="lr")
--- tests
import math
_f = lambda s: lr_at(s, 1.0, 10, 110, 0.1)
assert _f(0) is not None, "return the learning rate"
assert abs(_f(0) - 0.1) < 1e-12, f"step 0 of a 10-step warmup to 1.0 should be 0.1, got {_f(0)}"
assert abs(_f(4) - 0.5) < 1e-12, f"step 4 of the warmup should be 0.5, got {_f(4)}"
assert abs(_f(9) - 1.0) < 1e-12, f"the last warmup step (9) should reach max_lr = 1.0, got {_f(9)}"
assert abs(_f(10) - 1.0) < 1e-12, f"the first decay step (10) has progress 0, so the rate is still max_lr; got {_f(10)}"
assert abs(_f(60) - 0.55) < 1e-12, f"halfway through the decay (step 60) the rate should be halfway between max and min: 0.55; got {_f(60)}"
assert abs(_f(35) - (0.1 + 0.45 * (1 + math.cos(math.pi * 0.25)))) < 1e-12, "wrong value a quarter of the way through the decay: check the cosine formula"
assert abs(_f(110) - 0.1) < 1e-12 and abs(_f(5000) - 0.1) < 1e-12, "at and after \`total\`, return min_lr"
assert all(_f(s) > _f(s + 1) for s in range(10, 109)), "the rate should decrease monotonically during the decay phase"
--- solution
import math

def lr_at(step, max_lr, warmup, total, min_lr=0.0):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
--- hint
Three cases, checked in order: \`step < warmup\`, then \`step >= total\`, then the cosine in between.
--- hint
\`0.5 * (1 + cos(pi * progress))\` goes smoothly from 1 (at progress 0) to 0 (at progress 1). Scale it by \`(max_lr - min_lr)\` and add \`min_lr\`.
--- debrief
In a training loop this is one line: set the optimizer's learning rate to \`lr_at(step, ...)\` before each step. The cosine shape is not magic; what matters is the structure: a short ramp up, a long time near the peak, a smooth approach to a small final rate.
:::

## Two more knobs you will meet everywhere

**Gradient clipping.** If the norm of the whole gradient exceeds a threshold (commonly 1.0), scale the gradient down to that norm. It leaves ordinary steps untouched and turns a rare, catastrophic step (a gradient spike) into a normal-sized one. Cheap insurance, standard for transformers and recurrent networks. Log the gradient norm even if you never clip: it is one of the most informative training curves.

**Batch size.** A minibatch gradient is the true gradient plus noise.

:::predict id=batch
You quadruple the batch size, from 32 to 128. By what factor does the standard deviation of the noise in the gradient estimate shrink?
- [ ] 4
- [x] 2
- [ ] 16
- [ ] It does not change
---
The gradient estimate is an average of independent per-example gradients, and the standard deviation of an average of \`B\` independent terms falls as \`1/√B\`. Four times the batch (four times the compute per step) buys only a factor of 2 less noise. That is why enormous batches give diminishing returns per unit of compute, and why the practical rule is: use the largest batch that fits your hardware efficiently, then tune the learning rate (bigger batches tolerate, and usually want, a larger learning rate).
:::

:::reflect id=warmup
Explain why warmup helps, particularly with Adam. What is unreliable in the first steps of training, and what could a full-size step do?
---
Three things are unreliable early on. (1) Adam's second-moment estimate \`v\` has seen only a few gradients, so the per-parameter step sizes it implies are noisy; a parameter whose first few gradients happened to be tiny gets a disproportionately large normalized step. (2) The network is at its random initialization, a region where gradients are large and point in directions that change quickly; the local linear approximation is trustworthy only over very short distances. (3) Early large updates can push units into saturation or grow some weights so much that the damage persists (dead units, a wrecked output layer), and the rest of training is spent recovering. Starting with a small learning rate and ramping up lets the statistics stabilize and lets the network move to a better-conditioned region before taking full-size steps.
:::

## What you now know

| Tool | The problem it addresses |
|---|---|
| Momentum | zigzagging across steep directions, crawling along flat ones |
| Adam | different parameters needing different step sizes; gradient scale |
| AdamW | weight decay that Adam's normalization would otherwise distort |
| Warmup | unreliable statistics and violent gradients at the start |
| Cosine decay | noise preventing the loss from settling at the end |
| Clipping | rare gradient spikes |

A sound default for a new transformer: AdamW, \`lr\` around \`3e-4\` to \`1e-3\`, betas \`(0.9, 0.95)\` or \`(0.9, 0.999)\`, weight decay 0.1 on matrices only, warmup then cosine decay, gradient clipping at 1.0. You now know what each of those words buys.
`,l=`# Attention and the Transformer
> Tokens that talk to each other. You will build self-attention from a single matrix trick, assemble a GPT around it, and train it here in the browser.

:::lib id=base
import numpy as np
from nanograd import Tensor, cross_entropy, randn, zeros, ones, AdamW

words = open("names.txt").read().splitlines()
stoi = {c: i + 1 for i, c in enumerate(sorted(set("".join(words))))}
stoi["."] = 0
itos = {i: c for c, i in stoi.items()}
data = np.array([stoi[c] for c in "." + ".".join(words) + "."])
_n = int(0.9 * len(data))
train_data, dev_data = data[:_n], data[_n:]

VOCAB, BLOCK, N_EMBD, N_HEAD, N_LAYER = 27, 16, 32, 4, 2

def get_batch(d, batch_size, rng):
    ix = rng.randint(0, len(d) - BLOCK - 1, batch_size)
    return np.stack([d[i:i + BLOCK] for i in ix]), np.stack([d[i + 1:i + BLOCK + 1] for i in ix])

def layer_norm(x, gain, bias, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) * (var + eps) ** -0.5 * gain + bias

def init_gpt(seed=0):
    np.random.seed(seed)
    C = N_EMBD
    p = {"wte": randn(VOCAB, C, scale=0.02), "wpe": randn(BLOCK, C, scale=0.02)}
    for l in range(N_LAYER):
        p[f"h{l}.ln1.g"], p[f"h{l}.ln1.b"] = ones(C), zeros(C)
        for k in "qkv":
            p[f"h{l}.W{k}"] = randn(C, C, scale=0.02)
        p[f"h{l}.Wo"], p[f"h{l}.bo"] = randn(C, C, scale=0.02 / (2 * N_LAYER) ** 0.5), zeros(C)
        p[f"h{l}.ln2.g"], p[f"h{l}.ln2.b"] = ones(C), zeros(C)
        p[f"h{l}.W1"], p[f"h{l}.b1"] = randn(C, 4 * C, scale=0.02), zeros(4 * C)
        p[f"h{l}.W2"], p[f"h{l}.b2"] = randn(4 * C, C, scale=0.02 / (2 * N_LAYER) ** 0.5), zeros(C)
    p["lnf.g"], p["lnf.b"] = ones(C), zeros(C)
    p["head"] = randn(C, VOCAB, scale=0.02)
    return p
:::

:::lib id=attn
#use: base
def attention(x, Wq, Wk, Wv, Wo, bo, n_head):
    B, T, C = x.shape
    hs = C // n_head
    split = lambda t: t.reshape(B, T, n_head, hs).transpose(1, 2)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    att = (q @ k.transpose(-1, -2)) * hs ** -0.5
    att = att.masked_fill(np.triu(np.ones((T, T), dtype=bool), 1), -1e9).softmax()
    out = (att @ v).transpose(1, 2).reshape(B, T, C)
    return out @ Wo + bo
:::

## What was missing

Your MLP language model concatenates the embeddings of three characters and pushes them through one hidden layer. To use a longer context you could concatenate more, but the design does not scale: every position gets its own block of weights, nothing learned about a pattern at position 2 transfers to position 7, and the context length is frozen into the architecture.

What we want is a way for each position in a sequence to **gather information from the earlier positions**, flexibly: this token wants to know what the subject of the sentence was; that one wants the most recent vowel. The mechanism that does this is **attention**, and the architecture built on it, the **Transformer** (Vaswani et al., 2017), is the basis of every modern language model.

One constraint shapes everything. A language model at position \`t\` predicts token \`t + 1\`, so it must only use tokens \`0..t\`. Information may flow from the past to the present, never from the future.

## The trick: aggregation is a matrix multiplication

Start with the crudest possible way for a token to "gather information from the past": **average** the vectors of all tokens up to and including itself.

With a loop that is trivial. The point of this section is to do it with one matrix multiplication, because that formulation is what turns into attention.

Take a \`(T, T)\` matrix \`wei\` and compute \`wei @ x\`, where \`x\` is \`(T, C)\`: one row vector per token. Row \`t\` of the result is \`Σ_s wei[t, s] * x[s]\`: a **weighted sum of all the token vectors, with weights given by row \`t\` of \`wei\`**. So \`wei[t, s]\` is "how much token \`t\` takes from token \`s\`". For a causal average, row \`t\` should have weight \`1/(t+1)\` on positions \`0..t\` and zero on the future: a lower-triangular matrix whose rows sum to 1.

:::code id=tril title="Averaging the past, without a loop"
Write \`causal_average(x)\` for \`x\` of shape \`(T, C)\`: return \`(out, wei)\` where \`wei\` is the \`(T, T)\` weight matrix described above and \`out = wei @ x\`, so that \`out[t]\` is the mean of \`x[0..t]\`. No Python loops. \`np.tril(np.ones((T, T)))\` gives a lower-triangular matrix of ones.
--- starter
import numpy as np
import lab

def causal_average(x):
    T = x.shape[0]
    ...
    return out, wei


x = np.arange(12.0).reshape(6, 2)
out, wei = causal_average(x)
print(out)
lab.imshow(wei, title="wei: row t = how much token t takes from each token")
--- tests
import numpy as np
_x = np.random.RandomState(0).randn(7, 3)
_res = causal_average(_x)
assert isinstance(_res, tuple) and len(_res) == 2, "return (out, wei)"
_out, _wei = _res
assert _wei.shape == (7, 7), f"wei should be (T, T) = (7, 7), got {_wei.shape}"
assert np.allclose(np.triu(_wei, 1), 0), "wei must be zero above the diagonal: a token may not take anything from the future"
assert np.allclose(_wei.sum(axis=1), 1), f"every ROW of wei must sum to 1 (it is an average). Your row sums: {_wei.sum(axis=1).round(3)}. Normalize with keepdims=True."
_ref = np.stack([_x[: t + 1].mean(axis=0) for t in range(7)])
assert np.allclose(_out, _ref), "out[t] should equal the mean of x[0], ..., x[t]"
--- solution
import numpy as np

def causal_average(x):
    T = x.shape[0]
    wei = np.tril(np.ones((T, T)))
    wei = wei / wei.sum(axis=1, keepdims=True)
    out = wei @ x
    return out, wei
--- hint
Start from \`wei = np.tril(np.ones((T, T)))\`. Row \`t\` has \`t + 1\` ones.
--- hint
Divide each row by its sum: \`wei = wei / wei.sum(axis=1, keepdims=True)\`. Then \`out = wei @ x\`.
--- debrief
Hold on to the picture of \`wei\`: a triangle, each row a probability distribution over the past. There is a second way to build the same matrix that seems needlessly roundabout: start with a matrix of **zeros**, set the entries above the diagonal to **-infinity**, and take a **softmax** along each row. \`exp(0) = 1\` for allowed positions, \`exp(-inf) = 0\` for the future, and normalizing gives the same uniform averages. The reason to prefer it: those zeros are *affinities* between tokens, and nothing says they must all be equal. Let the data decide them, and you have attention.
:::

## Self-attention

A uniform average treats every past token as equally relevant. Attention lets each token decide how much to take from each earlier token, **depending on the content of both**.

Every token emits three vectors, each a linear projection of its own representation \`x\`:

- a **query** \`q\`: "here is what I am looking for"
- a **key** \`k\`: "here is what I contain"
- a **value** \`v\`: "here is what I will hand over if you attend to me"

The affinity between token \`t\` (asking) and token \`s\` (answering) is the dot product of \`t\`'s query with \`s\`'s key: large when they align. Those affinities replace the zeros in the matrix above. Then exactly as before: mask the future with \`-inf\`, softmax each row, and use the resulting weights to average the **values**.

\`\`\`python
q, k, v = x @ Wq, x @ Wk, x @ Wv            # each (T, head_size)
wei = q @ k.T / sqrt(head_size)             # (T, T) affinities
wei = masked so that the future is -inf
wei = softmax(wei, over each row)
out = wei @ v                               # (T, head_size)
\`\`\`

That is the whole mechanism. Two details in it deserve a prediction each.

:::predict id=scale
The affinities are divided by \`sqrt(head_size)\`. Suppose you forget, with \`head_size = 64\` and queries and keys whose entries have unit variance. What happens at initialization?
- [ ] Nothing: softmax is invariant to scaling its inputs
- [x] The affinities have a standard deviation of about 8, so the softmax is nearly one-hot: each token attends to one other token, and gradients through the softmax are tiny
- [ ] The attention weights become uniform
- [ ] The weights no longer sum to 1
---
A dot product of two 64-dimensional vectors with unit-variance entries is a sum of 64 terms and has variance 64, standard deviation 8 (the \`√fan_in\` argument from chapter 6). Softmax is *not* scale-invariant: multiply its inputs by 8 and it sharpens dramatically toward a one-hot vector. So at initialization every token would attend almost entirely to a single, random other token, and a saturated softmax passes almost no gradient (the same pathology as a saturated tanh). Dividing by \`√head_size\` brings the affinities back to unit variance, so attention starts out diffuse and can learn where to focus. It is an initialization fix, built into the architecture.
:::

:::predict id=order
Consider attention **without** the causal mask, and with no positional information added to the tokens. You swap two tokens in the input sequence. What happens to the output?
- [ ] It changes completely
- [x] The outputs for those two positions are swapped; nothing else changes
- [ ] Nothing changes at all
- [ ] It raises an error
---
Attention computes each output from a *set* of (key, value) pairs and a query. Nothing in the computation refers to where a token sits in the sequence. Reorder the inputs and the outputs are reordered the same way, with identical values. Attention by itself has **no notion of order**: "dog bites man" and "man bites dog" look the same to it. (The causal mask leaks a little order, but only "who is before me", not how far.) That is why transformers add a **positional embedding** to every token: a learned vector for "I am at position 3", added to the token embedding, so that position becomes part of the content that queries and keys can match on.
:::

:::code id=selfattn title="Single-head self-attention in NumPy"
Write \`self_attention(x, Wq, Wk, Wv)\`.

- \`x\`: \`(B, T, C)\`, a batch of sequences. \`Wq\`, \`Wk\`, \`Wv\`: \`(C, head_size)\`.
- Return \`(out, wei)\`: \`out\` of shape \`(B, T, head_size)\` and the attention weights \`wei\` of shape \`(B, T, T)\`.
- Causal: position \`t\` may attend only to positions \`<= t\`. Scale the affinities by \`1/sqrt(head_size)\` before the softmax.

Hints on mechanics: \`np.swapaxes(k, -1, -2)\` transposes the last two axes of a batched array; \`np.triu(np.ones((T, T), dtype=bool), 1)\` is \`True\` strictly above the diagonal; \`np.where(mask, -np.inf, a)\` replaces masked entries.
--- starter
import numpy as np
import lab

def self_attention(x, Wq, Wk, Wv):
    B, T, C = x.shape
    head_size = Wq.shape[1]
    ...
    return out, wei


rng = np.random.RandomState(0)
x = rng.randn(1, 8, 16)
out, wei = self_attention(x, rng.randn(16, 8), rng.randn(16, 8), rng.randn(16, 8))
print("out", out.shape, "| wei", wei.shape)
lab.imshow(wei[0], title="attention weights (random init): row = the token asking, column = the token attended to")
--- tests
import numpy as np
_r = np.random.RandomState(1)
_x, _Wq, _Wk, _Wv = _r.randn(2, 6, 8), _r.randn(8, 4), _r.randn(8, 4), _r.randn(8, 4)
_res = self_attention(_x, _Wq, _Wk, _Wv)
assert isinstance(_res, tuple) and len(_res) == 2, "return (out, wei)"
_out, _wei = _res
assert _out.shape == (2, 6, 4), f"out should be (B, T, head_size) = (2, 6, 4), got {_out.shape}"
assert _wei.shape == (2, 6, 6), f"wei should be (B, T, T) = (2, 6, 6), got {_wei.shape}"
assert np.all(np.isfinite(_wei)), "wei contains nan/inf. Subtract the row max before exponentiating (rows always contain at least one finite entry: the diagonal)."
assert np.allclose(_wei.sum(axis=-1), 1), "each row of wei must sum to 1: softmax over the LAST axis"
assert np.allclose(np.triu(_wei, 1), 0), "wei must be zero above the diagonal: the future has to be masked BEFORE the softmax"
_q, _k, _v = _x @ _Wq, _x @ _Wk, _x @ _Wv
_a = _q @ np.swapaxes(_k, -1, -2) / 2.0
_a = np.where(np.triu(np.ones((6, 6), dtype=bool), 1), -np.inf, _a)
_a = np.exp(_a - _a.max(-1, keepdims=True)); _a = _a / _a.sum(-1, keepdims=True)
assert np.allclose(_wei, _a), "wei values are wrong: wei = softmax(mask(q @ k^T / sqrt(head_size))). Row index = query, column index = key."
assert np.allclose(_out, _a @ _v), "out should be wei @ v"
_x2 = _x.copy(); _x2[:, 4:] += 5.0
_out2, _ = self_attention(_x2, _Wq, _Wk, _Wv)
assert np.allclose(_out2[:, :4], _out[:, :4]), "causality violated: changing tokens at positions 4 and 5 changed the output at earlier positions"
--- solution
import numpy as np

def self_attention(x, Wq, Wk, Wv):
    B, T, C = x.shape
    head_size = Wq.shape[1]
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    wei = q @ np.swapaxes(k, -1, -2) / np.sqrt(head_size)
    wei = np.where(np.triu(np.ones((T, T), dtype=bool), 1), -np.inf, wei)
    wei = np.exp(wei - wei.max(axis=-1, keepdims=True))
    wei = wei / wei.sum(axis=-1, keepdims=True)
    out = wei @ v
    return out, wei
--- hint
\`q, k, v = x @ Wq, x @ Wk, x @ Wv\`, each \`(B, T, head_size)\`. Affinities: \`q @ np.swapaxes(k, -1, -2) / np.sqrt(head_size)\`, shape \`(B, T, T)\`.
--- hint
Mask: \`wei = np.where(np.triu(np.ones((T, T), dtype=bool), 1), -np.inf, wei)\`. The \`(T, T)\` mask broadcasts over the batch.
--- hint
Stable softmax over the last axis: subtract \`wei.max(axis=-1, keepdims=True)\`, exponentiate, divide by the sum over \`axis=-1\` with \`keepdims=True\`. Then \`out = wei @ v\`.
--- debrief
Look at the heatmap: a lower triangle, each row a distribution over the past, no longer uniform. Notice also what the last test checked: the output at position \`t\` depends only on inputs up to \`t\`. This is why a transformer trains so efficiently. One forward pass over a sequence of length \`T\` produces \`T\` predictions, each using exactly the context it would have at generation time, all computed in parallel. The next card makes sure this has sunk in.
:::

:::predict id=parallel
During training you feed a GPT one sequence of 16 tokens. How many next-token predictions, each contributing to the loss, does that single forward pass yield?
- [ ] 1: the token after the 16th
- [ ] 15
- [x] 16: one at every position
- [ ] 256
---
Position 0 predicts token 1 from a context of one token; position 1 predicts token 2 from two; … position 15 predicts the token after the sequence from all sixteen. Because of the causal mask, none of these predictions can see its own answer, so all 16 are legitimate training examples and they share almost all of their computation. (Without the mask, every position could look ahead and copy the answer: the target leakage you were warned about in chapter 5.) It also means the model learns to work with every context length from 1 to 16, which is what lets you start generation from a single token.
:::

## From one head to a Transformer block

Four additions turn that function into the unit that GPTs are made of. None is complicated; each solves a specific problem.

**Multiple heads.** One attention pattern per token is limiting: a token may want to look at the previous vowel *and* at the start of the word. So run several attention "heads" in parallel, each with its own query/key/value projections and a smaller \`head_size = C / n_head\`, and concatenate their outputs. In code this is done without a loop, by reshaping \`(B, T, C)\` to \`(B, n_head, T, head_size)\` so that the heads become a batch dimension. A final linear layer (\`Wo\`) mixes the heads' outputs.

**The MLP.** Attention moves information *between* positions; it does very little computation on it. So after tokens have communicated, each position processes what it gathered, independently, with a small two-layer MLP (expanding to \`4C\` hidden units and back). A block is therefore: **communicate, then compute**.

**Residual connections.** Instead of \`x = f(x)\`, every sub-layer does \`x = x + f(x)\`. Recall from chapter 1 what an addition does in the backward pass: it passes the gradient through unchanged. So there is an uninterrupted path for gradients from the loss to every layer, however deep the network. It also changes how to think about the model: there is one **residual stream** \`x\` running from input to output, and each attention and MLP layer reads from it and adds a small edit to it.

**Layer normalization.** Each sub-layer's input is normalized to zero mean and unit variance across the \`C\` features of each token (not across the batch: no coupling between examples, identical behavior in training and evaluation). Modern GPTs apply it *before* each sub-layer ("pre-norm"), which keeps the residual stream itself a clean sum.

\`\`\`python
x = x + attention(layer_norm(x))       # communicate
x = x + mlp(layer_norm(x))             # compute
\`\`\`

:::code id=multihead title="Multi-head attention with nanograd"
Write \`attention(x, Wq, Wk, Wv, Wo, bo, n_head)\` using nanograd Tensors so that it can be trained.

- \`x\`: Tensor \`(B, T, C)\`. \`Wq, Wk, Wv, Wo\`: Tensors \`(C, C)\`. \`bo\`: Tensor \`(C,)\`. \`head_size = C // n_head\`.
- Project \`x\` to queries, keys and values \`(B, T, C)\`, then split each into heads: \`.reshape(B, T, n_head, head_size).transpose(1, 2)\` gives \`(B, n_head, T, head_size)\`.
- Scaled, causally masked, softmaxed affinities \`(B, n_head, T, T)\`; weighted values \`(B, n_head, T, head_size)\`.
- Merge the heads back: \`.transpose(1, 2).reshape(B, T, C)\`, then apply the output projection: \`out @ Wo + bo\`.

Tensor methods you need: \`@\`, \`*\`, \`.reshape\`, \`.transpose(a, b)\` (swaps two axes; negative indices work), \`.masked_fill(mask, value)\` (use \`-1e9\` rather than \`-inf\`), \`.softmax()\` (over the last axis).
--- setup
#use: base
--- starter
def attention(x, Wq, Wk, Wv, Wo, bo, n_head):
    B, T, C = x.shape
    head_size = C // n_head
    ...


np.random.seed(0)
x = randn(2, 5, 8)
out = attention(x, randn(8, 8), randn(8, 8), randn(8, 8), randn(8, 8), zeros(8), n_head=2)
print(out.shape)
--- tests
np.random.seed(3)
_x = randn(2, 6, 8)
_W = [randn(8, 8, scale=0.5) for _ in range(4)]
_bo = randn(8)
_out = attention(_x, *_W, _bo, 2)
assert isinstance(_out, Tensor), "return a nanograd Tensor"
assert _out.shape == (2, 6, 8), f"output should be (B, T, C) = (2, 6, 8), got {_out.shape}"
_split = lambda t: t.reshape(2, 6, 2, 4).transpose(0, 2, 1, 3)
_q, _k, _v = [_split(_x.data @ w.data) for w in _W[:3]]
_a = _q @ np.swapaxes(_k, -1, -2) / 2.0
_a = np.where(np.triu(np.ones((6, 6), dtype=bool), 1), -1e9, _a)
_a = np.exp(_a - _a.max(-1, keepdims=True)); _a = _a / _a.sum(-1, keepdims=True)
_ref = (_a @ _v).transpose(0, 2, 1, 3).reshape(2, 6, 8) @ _W[3].data + _bo.data
_x2 = Tensor(_x.data.copy()); _x2.data[:, 4:] += 3.0
_out2 = attention(_x2, *_W, _bo, 2)
assert np.allclose(_out2.data[:, :4], _out.data[:, :4]), "causality violated: changing later tokens changed earlier outputs. Is the mask applied before the softmax, and is it True strictly ABOVE the diagonal?"
assert np.allclose(_out.data, _ref), "output differs from the reference. Check: scale by head_size ** -0.5 (head_size, not C); split heads with reshape(B, T, n_head, head_size).transpose(1, 2); merge with transpose(1, 2).reshape(B, T, C); then @ Wo + bo."
_out.sum().backward()
assert all(abs(w.grad).sum() > 0 for w in _W), "some projection received no gradient: build everything from Tensor operations (no .data inside the function)"
--- solution
def attention(x, Wq, Wk, Wv, Wo, bo, n_head):
    B, T, C = x.shape
    head_size = C // n_head
    split = lambda t: t.reshape(B, T, n_head, head_size).transpose(1, 2)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    att = (q @ k.transpose(-1, -2)) * head_size ** -0.5
    mask = np.triu(np.ones((T, T), dtype=bool), 1)
    att = att.masked_fill(mask, -1e9).softmax()
    out = (att @ v).transpose(1, 2).reshape(B, T, C)
    return out @ Wo + bo
--- hint
\`q = (x @ Wq).reshape(B, T, n_head, head_size).transpose(1, 2)\`, and the same for \`k\` and \`v\`.
--- hint
\`att = (q @ k.transpose(-1, -2)) * head_size ** -0.5\`, then \`att = att.masked_fill(np.triu(np.ones((T, T), dtype=bool), 1), -1e9).softmax()\`.
--- hint
\`out = (att @ v).transpose(1, 2).reshape(B, T, C)\`, and return \`out @ Wo + bo\`.
--- debrief
The reshape-and-transpose dance is the one genuinely fiddly part of a transformer, and it is purely bookkeeping: it lets one batched matrix multiplication serve all heads at once. A real bug to know about here: \`reshape\` and \`transpose\` are not interchangeable. Going from \`(B, n_head, T, head_size)\` straight to \`.reshape(B, T, C)\` without transposing first produces the right *shape* with scrambled contents, mixing different tokens together. No error, a model that trains poorly. Shapes matching is necessary, never sufficient.
:::

## Assemble the GPT

The complete model, for a batch of token indices \`X\` of shape \`(B, T)\`:

\`\`\`
x = token_embedding[X] + position_embedding[0..T-1]          # (B, T, C)
for each block:
    x = x + attention(layer_norm(x))
    x = x + mlp(layer_norm(x))          # mlp(h) = relu(h @ W1 + b1) @ W2 + b2
x = layer_norm(x)
logits = x @ head                                             # (B, T, vocab)
\`\`\`

:::code id=gpt title="Build and train a GPT"
Preloaded: your \`attention\`, \`layer_norm(x, gain, bias)\`, \`init_gpt()\`, \`get_batch\`, the data (\`train_data\`, \`dev_data\`: all names joined into one long stream with \`.\` between them), and the constants \`VOCAB=27, BLOCK=16, N_EMBD=32, N_HEAD=4, N_LAYER=2\`.

\`init_gpt()\` returns a dict \`p\` of Tensors: \`wte (27, 32)\`, \`wpe (16, 32)\`, \`head (32, 27)\`, \`lnf.g\`, \`lnf.b\`, and for each layer \`l\` (as \`h0.…\`, \`h1.…\`): \`ln1.g\`, \`ln1.b\`, \`Wq\`, \`Wk\`, \`Wv\`, \`Wo\`, \`bo\`, \`ln2.g\`, \`ln2.b\`, \`W1 (32, 128)\`, \`b1\`, \`W2 (128, 32)\`, \`b2\`.

Write \`gpt_forward(p, X)\` returning the logits \`(B, T, 27)\`. It must work for any \`T <= BLOCK\`. The rest of the cell trains it (this takes around half a minute) and samples from it.
--- setup
#use: attn
--- starter
import lab

def gpt_forward(p, X):
    B, T = X.shape
    ...


# ---- training (given) ----
p = init_gpt()
print("parameters:", sum(t.data.size for t in p.values()))
opt = AdamW(list(p.values()), lr=3e-3, weight_decay=0.01)
rng = np.random.RandomState(0)
losses, steps = [], 1000
for step in range(steps):
    X, Y = get_batch(train_data, 32, rng)
    loss = cross_entropy(gpt_forward(p, X), Y)
    opt.zero_grad()
    loss.backward()
    opt.lr = 3e-3 * min(1.0, (step + 1) / 100) * (1.0 if step < 700 else 0.3)   # warmup, then one decay
    opt.step()
    losses.append(loss.item())
    if step % 100 == 0:
        print(f"step {step:4d}  loss {loss.item():.3f}")

Xd, Yd = get_batch(dev_data, 512, np.random.RandomState(5))
print(f"first loss {losses[0]:.3f} (log 27 = 3.296) | dev loss {cross_entropy(gpt_forward(p, Xd), Yd).item():.3f}")
lab.plot(np.array(losses).reshape(-1, 20).mean(axis=1), title="GPT training loss (averaged over 20 steps)", xlabel="step / 20")

# ---- sampling (given) ----
def sample(temperature, rng):
    tokens = [0]
    while True:
        logits = gpt_forward(p, np.array([tokens[-BLOCK:]])).data[0, -1] / temperature
        probs = np.exp(logits - logits.max()); probs /= probs.sum()
        nxt = rng.choice(VOCAB, p=probs)
        if nxt == 0 or len(tokens) > 20:
            return "".join(itos[t] for t in tokens[1:])
        tokens.append(nxt)

for temperature in (0.5, 1.0, 1.5):
    r = np.random.RandomState(0)
    print(f"temperature {temperature}:", ", ".join(sample(temperature, r) for _ in range(8)))
--- tests
_p = init_gpt(seed=1)
_r = np.random.RandomState(0)
for _t in _p.values():
    _t.data = _t.data + _r.randn(*_t.data.shape) * 0.1
_X = _r.randint(0, 27, (3, 11))
_out = gpt_forward(_p, _X)
assert isinstance(_out, Tensor) and _out.shape == (3, 11, 27), f"logits should be a Tensor of shape (B, T, 27) = (3, 11, 27), got {getattr(_out, 'shape', type(_out).__name__)}"
_x = _p["wte"][_X] + _p["wpe"][np.arange(11)]
for _l in range(N_LAYER):
    _g = lambda k: _p[f"h{_l}.{k}"]
    _x = _x + attention(layer_norm(_x, _g("ln1.g"), _g("ln1.b")), _g("Wq"), _g("Wk"), _g("Wv"), _g("Wo"), _g("bo"), N_HEAD)
    _x = _x + (layer_norm(_x, _g("ln2.g"), _g("ln2.b")) @ _g("W1") + _g("b1")).relu() @ _g("W2") + _g("b2")
_ref = layer_norm(_x, _p["lnf.g"], _p["lnf.b"]) @ _p["head"]
_X2 = _X.copy(); _X2[:, 7:] = (_X2[:, 7:] + 5) % 27
assert np.allclose(gpt_forward(_p, _X2).data[:, :7], _out.data[:, :7]), "causality violated: changing tokens at positions >= 7 changed the logits at earlier positions"
assert np.allclose(_out.data, _ref.data), "logits differ from the reference. Check the order inside a block: x = x + attention(layer_norm(x, ln1)); x = x + mlp(layer_norm(x, ln2)); the final layer_norm (lnf) before the head; position embeddings p['wpe'][np.arange(T)] added to the token embeddings."
--- solution
def gpt_forward(p, X):
    B, T = X.shape
    x = p["wte"][X] + p["wpe"][np.arange(T)]
    for l in range(N_LAYER):
        g = lambda k: p[f"h{l}.{k}"]
        h = layer_norm(x, g("ln1.g"), g("ln1.b"))
        x = x + attention(h, g("Wq"), g("Wk"), g("Wv"), g("Wo"), g("bo"), N_HEAD)
        h = layer_norm(x, g("ln2.g"), g("ln2.b"))
        x = x + (h @ g("W1") + g("b1")).relu() @ g("W2") + g("b2")
    x = layer_norm(x, p["lnf.g"], p["lnf.b"])
    return x @ p["head"]
--- hint
Embeddings: \`x = p["wte"][X] + p["wpe"][np.arange(T)]\`. The position embedding \`(T, C)\` broadcasts over the batch.
--- hint
Inside the loop over \`l\`, with \`g = lambda k: p[f"h{l}.{k}"]\`: \`x = x + attention(layer_norm(x, g("ln1.g"), g("ln1.b")), g("Wq"), g("Wk"), g("Wv"), g("Wo"), g("bo"), N_HEAD)\`.
--- hint
Then the MLP: \`h = layer_norm(x, g("ln2.g"), g("ln2.b"))\` and \`x = x + (h @ g("W1") + g("b1")).relu() @ g("W2") + g("b2")\`. After the loop: \`layer_norm(x, p["lnf.g"], p["lnf.b"]) @ p["head"]\`.
--- debrief
That is a GPT. Not a simplified cousin of one: the same architecture as GPT-2, at about 1/5000 of the size (GPT-2 small has 12 layers, 768 dimensions, a vocabulary of 50,257 and a context of 1,024 tokens; the forward pass you wrote would not change). Check the things you now know how to check: the first loss was \`log 27\`; the dev loss is around 2.1 after a thousand steps, already below the MLP's 2.23 (the two are measured on slightly different splits of the same data, so read it as an indication, not a benchmark). Then look at the samples: at **temperature** 0.5 (logits divided by 0.5, sharpening the distribution) the names are safe and common-looking; at 1.5 they are inventive and increasingly broken. Temperature trades quality against diversity, and it is applied only at sampling time.
:::

Three details of that code are worth a second look, because they are in every real GPT:

- **Initialization.** \`init_gpt\` uses a standard deviation of 0.02 everywhere, except the last layer of each residual branch (\`Wo\`, \`W2\`), scaled down by \`√(2 · n_layer)\`. Each of the \`2 · n_layer\` branches adds to the residual stream; shrinking them keeps the stream's variance from growing with depth. Chapter 6, applied to residual networks.
- **Weight decay** is applied to the matrices only (\`nanograd.AdamW\` skips 1-D parameters): chapter 8.
- **The loss at initialization** is \`log(vocab)\`: chapter 4. It always is, or something is wrong.

:::reflect id=residual
Explain what residual connections do for (a) the backward pass and (b) the way you should picture the forward computation of a transformer. Why can a 100-layer residual network train when a 100-layer plain network cannot?
---
(a) Backward: \`x_out = x_in + f(x_in)\`. The derivative of the sum with respect to \`x_in\` contains an identity term, so the gradient arriving at \`x_out\` is passed to \`x_in\` unchanged, *plus* whatever flows through \`f\`. Stacking layers therefore gives the gradient a direct path from the loss to every layer. In a plain network the gradient must pass *through* every layer's weights and nonlinearity, being multiplied by a Jacobian each time; over 100 layers that product vanishes or explodes unless every factor is balanced perfectly. With residuals, even if every \`f\` contributes almost nothing, the identity path still delivers gradient, so every layer gets a usable signal from the first step. (b) Forward: instead of a pipeline in which each layer transforms the representation into a new one, picture a single residual stream that is initialized with the token and position embeddings and to which every attention and MLP layer *adds* an update. Each layer reads the current stream and writes a small correction; at initialization (with the small-output init) the corrections are near zero and the network is close to the identity, which is a benign starting point that deep plain networks do not have.
:::

## What you now know

- Aggregating over a sequence is multiplication by a weight matrix; attention makes the weights depend on content (query · key), masked so the future is invisible.
- Why the \`1/√head_size\`, why positional embeddings, why one sequence yields \`T\` training examples.
- A Transformer block is communicate (attention) then compute (MLP), each wrapped in a residual connection with pre-layer-norm.
- You wrote a GPT and trained it. Everything that separates it from a production model is scale, data, and the tokenizer, which is next.
`,u=`# Tokenization
> A language model never sees text. It sees integers. How text becomes integers decides what the model finds easy, what it finds hard, and a surprising share of its strange failures.

:::lib id=helpers
def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(idx)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
:::

## Why not characters, why not words

So far your vocabulary has been 27 characters. That was fine for names. For real text there are three options, and two of them are bad.

**Characters (or bytes).** Tiny vocabulary, nothing is ever out-of-vocabulary. But sequences become very long: a page of text is thousands of characters, the model's context window is finite, and attention costs grow with the square of the sequence length. The model also has to spend capacity re-learning, from scratch, that \`t\`, \`h\`, \`e\` together mean something.

**Words.** Short sequences, meaningful units. But the vocabulary is unbounded: names, typos, numbers, code, other languages. Anything unseen becomes an "unknown" token and its information is destroyed.

**Subword units.** The compromise that won: frequent words are single tokens, rare words are split into a few frequent pieces, and in the worst case into individual bytes, so nothing is ever unknown. The standard algorithm for building such a vocabulary is **byte-pair encoding** (BPE), used by the GPT family. It is short, and you will write all of it.

## Text is bytes

Before tokens, there is the question of what text *is*. A Python string is a sequence of Unicode code points, of which there are about 150,000 in use. **UTF-8** encodes each code point as one to four bytes: ASCII characters take one byte, most accented Latin letters two, most CJK characters three, emoji four. BPE starts from these bytes, so its initial vocabulary is exactly the 256 possible byte values, and any string in any language can be represented.

:::predict id=utf8
What is \`len("héllo".encode("utf-8"))\`?
- [ ] 5
- [x] 6
- [ ] 10
- [ ] It raises an error, because \`é\` is not ASCII
---
\`h\`, \`l\`, \`l\`, \`o\` are ASCII: one byte each. \`é\` (U+00E9) is outside ASCII and takes two bytes in UTF-8 (\`0xC3 0xA9\`). So 6 bytes for 5 characters. Two practical consequences. The number of bytes, characters and tokens of a text are three different numbers; never assume one from another. And not every byte sequence is valid UTF-8: a lone \`0xA9\` is a "continuation byte" with nothing to continue, which matters when you decode tokens one at a time, as you will see.
:::

:::code id=bytes title="Look at the bytes"
Run it, then try your own strings: your name, an emoji, some Japanese. Watch the three lengths diverge.
--- starter
for s in ["hello", "héllo", "こんにちは", "👋", "naïve café"]:
    b = s.encode("utf-8")
    print(f"{s!r:>14}  characters: {len(s):2d}  bytes: {len(b):2d}  {list(b)}")

print(bytes([104, 195, 169]).decode("utf-8"))                      # valid
print(bytes([104, 169]).decode("utf-8", errors="replace"))         # invalid: a lone continuation byte
:::

## The algorithm

BPE is a compression scheme. Start with the text as a list of byte values (integers 0..255). Then repeat:

1. Count every pair of adjacent tokens.
2. Take the most frequent pair, and give it a **new token id** (256, then 257, ...).
3. Replace every occurrence of that pair in the sequence with the new token.

Each round the sequence gets shorter and the vocabulary grows by one. Stop when the vocabulary reaches the size you want. The classic example, \`aaabdaaabac\`:

\`\`\`
aaabdaaabac          most frequent pair: "aa"  -> Z
ZabdZabac            most frequent pair: "Za" (or "ab")  -> Y
YbdYbac              most frequent pair: "Yb"  -> X
XdXac
\`\`\`

Eleven tokens became five, with three new vocabulary entries. Notice that the new tokens can themselves be merged: \`X\` stands for \`aaab\`. Frequent long strings get built up step by step.

:::code id=primitives title="The two primitives"
Write:

- \`get_stats(ids)\`: a dict mapping each adjacent pair \`(a, b)\` in the list \`ids\` to the number of times it occurs.
- \`merge(ids, pair, idx)\`: a **new** list in which every occurrence of \`pair\` is replaced by the single token \`idx\`. Scan left to right; occurrences do not overlap (in \`[1, 1, 1]\`, merging \`(1, 1)\` gives \`[idx, 1]\`).
--- starter
def get_stats(ids):
    ...

def merge(ids, pair, idx):
    ...


ids = list("aaabdaaabac".encode("utf-8"))
stats = get_stats(ids)
print(max(stats, key=stats.get), "is the most frequent pair, occurring", max(stats.values()), "times")
print(merge(ids, (97, 97), 256))
--- tests
assert get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}, f"get_stats([1, 2, 3, 1, 2]) should be {{(1, 2): 2, (2, 3): 1, (3, 1): 1}}, got {get_stats([1, 2, 3, 1, 2])}"
assert get_stats([7]) == {} and get_stats([]) == {}, "a sequence with fewer than two tokens has no pairs"
assert get_stats([1, 1, 1]) == {(1, 1): 2}, "in [1, 1, 1] the pair (1, 1) occurs twice (positions 0-1 and 1-2)"
_ids = [5, 6, 6, 7, 9, 1]
assert merge(_ids, (6, 7), 99) == [5, 6, 99, 9, 1], f"merge([5, 6, 6, 7, 9, 1], (6, 7), 99) should be [5, 6, 99, 9, 1], got {merge(_ids, (6, 7), 99)}"
assert _ids == [5, 6, 6, 7, 9, 1], "merge must return a new list and leave its input unchanged"
assert merge([1, 1, 1], (1, 1), 9) == [9, 1], f"merge([1, 1, 1], (1, 1), 9) should be [9, 1]: after consuming a pair, continue AFTER it. Got {merge([1, 1, 1], (1, 1), 9)}"
assert merge([1, 2, 1, 2, 1], (1, 2), 9) == [9, 9, 1], "every occurrence should be replaced, and a trailing unpaired token kept"
assert merge([3], (3, 3), 9) == [3] and merge([], (3, 3), 9) == [], "handle very short sequences"
--- solution
def get_stats(ids):
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(idx)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
--- hint
\`get_stats\`: iterate over \`zip(ids, ids[1:])\` and count with \`counts[pair] = counts.get(pair, 0) + 1\`.
--- hint
\`merge\`: walk with an index \`i\` and a \`while\` loop. If the tokens at \`i\` and \`i + 1\` match the pair, append \`idx\` and advance by 2; otherwise append \`ids[i]\` and advance by 1. Guard \`i + 1\` against running off the end.
--- debrief
Those two functions are the whole machinery. Everything else in a tokenizer is deciding *which* pair to merge (training) and *in what order* to apply the merges (encoding).
:::

:::code id=bpe title="Train, encode, decode"
\`get_stats\` and \`merge\` are preloaded. Write the tokenizer:

- \`train_bpe(text, vocab_size)\`: start from the UTF-8 bytes of \`text\`; perform \`vocab_size - 256\` merges, each time merging the most frequent pair (if several pairs tie, any of them is fine). Return \`(merges, vocab)\`: \`merges\` maps a pair to its new token id (256, 257, ... in order of creation); \`vocab\` maps every token id to the \`bytes\` it stands for (ids 0..255 map to the single bytes \`bytes([i])\`; a merged token's bytes are the concatenation of its two parts). Stop early if there are no pairs left.
- \`encode(text, merges)\`: bytes of \`text\`, then apply merges **in the order they were learned**: repeatedly find, among the pairs currently present, the one with the lowest merge id, and merge it; stop when no present pair is in \`merges\`.
- \`decode(ids, vocab)\`: concatenate the bytes of each token and decode as UTF-8 with \`errors="replace"\`.
--- setup
#use: helpers
--- starter
def train_bpe(text, vocab_size):
    ids = list(text.encode("utf-8"))
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}
    ...
    return merges, vocab

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    ...
    return ids

def decode(ids, vocab):
    ...


words = open("names.txt").read().splitlines()
text = " ".join(words[:5000])
merges, vocab = train_bpe(text, 320)
print("the first 30 learned tokens:", [vocab[i].decode("utf-8", errors="replace") for i in range(256, 286)])
ids = encode("marianna and christopher", merges)
print(len("marianna and christopher"), "characters ->", len(ids), "tokens:", [vocab[i].decode("utf-8", errors="replace") for i in ids])
print(decode(ids, vocab))
--- tests
_m, _v = train_bpe("aaabdaaabac", 259)
assert isinstance(_m, dict) and len(_m) == 3, f"vocab_size=259 means 3 merges, got {len(_m) if isinstance(_m, dict) else _m}"
assert _m.get((97, 97)) == 256, f"the first merge must be the most frequent pair, (97, 97) = 'aa', given id 256; your merges: {_m}"
assert sorted(_m.values()) == [256, 257, 258], "new token ids must be 256, 257, 258, in order of creation"
assert len(_v) == 259 and _v[97] == b"a" and _v[256] == b"aa", "vocab must map every id to its bytes: vocab[97] == b'a', vocab[256] == b'aa'"
assert _v[258] == b"aaab", f"the third token should stand for b'aaab' (merges build on earlier merges), got {_v[258]}"
_ids = encode("aaabdaaabac", _m)
assert len(_ids) == 5, f"'aaabdaaabac' should encode to 5 tokens with these merges, got {len(_ids)}: {_ids}"
assert decode(_ids, _v) == "aaabdaaabac", "decode(encode(text)) must return the original text"
assert encode("", _m) == [] and encode("a", _m) == [97], "encode must handle empty and single-character strings"
assert encode("xaax", _m) == [120, 256, 120], f"encode('xaax') should be [120, 256, 120], got {encode('xaax', _m)}"
_m2, _v2 = train_bpe("ab", 300)
assert len(_m2) == 1, "training must stop early when no pairs are left (the text 'ab' allows exactly one merge)"
_words = open("names.txt").read().splitlines()
_text = " ".join(_words[:1500])
_m3, _v3 = train_bpe(_text, 300)
_enc = encode(_text, _m3)
assert decode(_enc, _v3) == _text, "round trip failed on the training text"
assert len(_enc) < 0.75 * len(_text), f"44 merges should compress the names text to under 75% of its byte length, got {len(_enc) / len(_text):.0%}. Are you merging the MOST frequent pair each round?"
_s = "héllo wörld 👋 こんにちは unseen"
assert decode(encode(_s, _m3), _v3) == _s, "round trip must work for ANY text, including characters never seen in training (they fall back to raw bytes)"
assert encode("anna", _m3) == encode("anna", dict(reversed(list(_m3.items())))), "encode must apply merges by merge id (lowest first), not by the dict's iteration order"
assert decode([169], _v3) == "�", "a lone continuation byte is not valid UTF-8: decode with errors='replace' so it becomes the replacement character instead of raising"
--- solution
def train_bpe(text, vocab_size):
    ids = list(text.encode("utf-8"))
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}
    for idx in range(256, vocab_size):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        ids = merge(ids, pair, idx)
        merges[pair] = idx
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
--- hint
Training loop: \`for idx in range(256, vocab_size):\` compute \`stats = get_stats(ids)\`; stop if empty; \`pair = max(stats, key=stats.get)\`; \`ids = merge(ids, pair, idx)\`; record \`merges[pair] = idx\` and \`vocab[idx] = vocab[pair[0]] + vocab[pair[1]]\`.
--- hint
Encoding: loop while \`len(ids) >= 2\`. Among the pairs present (\`get_stats(ids)\`), pick the one learned earliest: \`min(stats, key=lambda p: merges.get(p, float("inf")))\`. If that pair is not in \`merges\`, nothing more can be merged: break. Otherwise merge it and repeat.
--- hint
Decoding: \`b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")\`.
--- debrief
Look at the tokens it learned from names: pieces like \`an\`, \`el\`, \`ar\`, \`li\`, and name endings such as \`a \`, \`na \` and \`ah \` with the trailing space included, because *where a name ends* is a regularity too. Nobody told it about syllables; frequent pieces simply compress well. GPT-2's tokenizer is this algorithm run to 50,000 merges on web text (plus a rule that prevents merges across word boundaries and a few special tokens). Why must encoding apply merges in the order they were learned? Because later merges are defined in terms of earlier tokens: \`aaab\` can only form after \`aa\` and \`aaa\` exist.
:::

## What the model actually sees

Everything upstream of the embedding table is now clear: text → bytes → BPE tokens → integers → rows of the embedding matrix. The model's entire experience of language is sequences of those integers. That has consequences that look like mysteries until you remember it.

:::predict id=perword
English text of 1,000 words. Roughly how many tokens is it for a GPT-style tokenizer?
- [ ] About 250
- [ ] About 1,000
- [x] About 1,300
- [ ] About 5,000
---
Common short words are single tokens (usually including the leading space: \`" the"\` is one token), while longer or rarer words split into two or more pieces. Averaged over ordinary English, that comes to roughly 1.3 tokens per word, or about 4 characters per token. This is the conversion to keep in your head, because everything about a language model is denominated in tokens: context length, cost, speed, training-set size. It varies a lot by content: code, numbers, and languages under-represented in the tokenizer's training data cost far more tokens per character, which means such text is both more expensive and effectively given a shorter context.
:::

:::predict id=spelling
Language models have been notoriously bad at tasks like "how many times does the letter r appear in strawberry?" or reversing a word. What is the most direct explanation?
- [ ] They cannot count
- [x] They see tokens, not letters: the word arrives as one or a few opaque integers, and its spelling is not directly visible
- [ ] Their training data contains no spelling information
- [ ] The attention mechanism cannot attend to single characters
---
If \`strawberry\` arrives as, say, the tokens \`str\`, \`aw\`, \`berry\`, the model receives three integers. Nothing in the input says that the third one contains two r's; the model can only know that if it has memorized the spelling of each token from indirect evidence in training. Character-level tasks therefore require recalling facts about tokens rather than reading the input. The same mechanism explains weak arithmetic on long numbers (digits are chunked inconsistently: \`1234\` might be one token and \`12345\` two), sensitivity to leading spaces and capitalization (\`"hello"\`, \`" hello"\` and \`"Hello"\` are unrelated integers until the model learns otherwise), and odd behavior on rare strings. When a model fails strangely, look at the tokens.
:::

:::reflect id=vocab
The vocabulary size is a design choice: GPT-2 used about 50,000, some recent models 100,000 or more. Describe what you gain and what you pay as you make the vocabulary larger.
---
A larger vocabulary means more merges, so text compresses into **fewer tokens**: more content fits in a fixed context window, and processing a document costs fewer steps (with attention's quadratic cost in sequence length, that matters). Each token also carries more meaning, so the model spends less capacity assembling words from fragments. The costs: the embedding table and the output layer each grow linearly with the vocabulary (for GPT-2 small the embedding is already about 30% of all parameters); the final softmax runs over more classes; and, most importantly, each individual token is seen **less often** in training, so rare tokens have poorly trained embeddings. Larger tokens also hide more of the character-level structure from the model. At the other extreme, a byte-level vocabulary of 256 needs no training and can never be surprised, but makes sequences several times longer. BPE lets you choose a point on this curve by choosing when to stop merging.
:::

## What you now know

- Text is bytes; UTF-8 uses one to four per character; BPE starts from the 256 byte values so nothing is ever out-of-vocabulary.
- BPE training: repeatedly merge the most frequent adjacent pair. Encoding: replay the merges in order. Decoding: concatenate bytes.
- About 1.3 tokens per English word, 4 characters per token.
- Many "weird" model failures (spelling, arithmetic, whitespace sensitivity) are tokenization seen from the inside.
`,d=`# The debugging gym
> Neural networks fail silently. The code runs, the loss moves, and the result is wrong. Here are five training scripts that "work". Each hides one bug. Find it by diagnosis, not by luck.

:::lib id=base
import numpy as np
from nanograd import Tensor, cross_entropy, randn, zeros, SGD

def make_blobs(seed=0, n=600):
    """Three well-separated 2-D clusters: a problem a linear classifier solves at ~99%."""
    rng = np.random.RandomState(seed)
    centers = np.array([[0.0, 3.0], [-3.0, -2.0], [3.0, -2.0]])
    y = rng.randint(0, 3, n)
    return centers[y] + rng.randn(n, 2), y
:::

## Why this is a separate skill

In ordinary software, a bug usually announces itself: an exception, a failed test, a wrong number you can trace. In machine learning most bugs do not. A network with a mistake in its data pipeline, its loss, or its gradient flow will often still train: the loss goes down, just less than it should, or toward the wrong thing. The model compensates for your mistake as best it can, and hands you a mediocre result with no error message.

So you cannot wait for failures to appear. You have to go looking, with a routine. The following one is adapted from Andrej Karpathy's "A Recipe for Training Neural Networks", which you should read in full after this chapter. Its spirit: **build from simple to complex, and at every step form a concrete expectation and verify it.** A wave of unverified complexity is how bugs hide.

## The routine

**1. Look at the data.** Print raw examples with their labels. Check shapes, ranges, class balance, duplicates. Check that inputs and labels are still aligned *after* every transformation (shuffling, batching, augmentation).

**2. Establish what "good" looks like.** Know the loss of a model that knows nothing (\`log(classes)\`) and the score of a dumb baseline (predict the majority class; a bigram table; a linear model). Without these you cannot tell a bug from a hard problem.

**3. Verify the loss at initialization.** One batch, before any training. It should be near \`log(classes)\`.

**4. Overfit a tiny batch.** Take 8 or 16 examples and train on only those. A correct model with enough capacity must drive the loss to nearly zero. This is the single most valuable test in deep learning: it exercises the data path, the model, the loss, the gradients and the optimizer together, in seconds. If you cannot overfit 16 examples, there is a bug, and there is no point in training on a million.

**5. Check that every parameter is learning.** After one backward pass, every parameter should have a nonzero gradient. After a few steps, every parameter should have changed.

**6. Train for real, and watch.** Loss curves for train and dev, the gradient norm, update-to-data ratios, and above all the model's actual predictions on real examples.

**7. Be suspicious of good news.** A result that beats your expectations by a wide margin is, most of the time, a leak: the model has access to the answer.

The table to keep next to your keyboard:

| Symptom | First suspects |
|---|---|
| Loss stuck at exactly \`log(classes)\` | Inputs carry no information about labels: misaligned or shuffled labels, inputs zeroed, wrong tensor fed in |
| Loss plateaus at the variance of the targets (regression) | Model is predicting the mean: shape/broadcast bug in the loss, or inputs disconnected |
| Initial loss far from \`log(classes)\` | Bad initialization, wrong loss function, wrong axis in softmax, mis-scaled inputs |
| Cannot overfit a tiny batch | Gradient not reaching some parameters (cut graph), learning rate far off, model bug |
| Loss far *better* than any baseline, too quickly | Target leakage; evaluating on training data |
| Loss becomes \`nan\` | Learning rate too high, \`log(0)\`, \`exp\` overflow, division by zero, unnormalized inputs |
| Train loss great, dev loss poor | Overfitting, or train/dev preprocessing mismatch |
| Good metrics, bad-looking outputs | Metric bug, or the wrong thing is being measured |

Now use it. In each exercise below, the tests check the *outcome* (the model trains properly) so you can only pass by actually fixing the bug. Resist reading the code for typos first. Run it, state the symptom, look it up in the table, and add a \`print\` that confirms your hypothesis. That habit is what you are here to build.

## Bug 1

:::code id=bug1 title="The loss that will not move"
A linear classifier on three well-separated clusters. This should reach about 99% accuracy almost immediately. Run it, name the symptom, and fix the bug. (\`make_blobs\`, \`Tensor\`, \`cross_entropy\`, \`randn\`, \`zeros\`, \`SGD\` are preloaded.)
--- setup
#use: base
--- starter
import lab

def train(steps=300):
    X, y = make_blobs()
    rng = np.random.RandomState(1)
    np.random.seed(0)
    W, b = randn(2, 3, scale=0.01), zeros(3)
    opt = SGD([W, b], lr=0.1)
    losses = []
    for step in range(steps):
        if step % 10 == 0:                       # new epoch: reshuffle the data
            X = X[rng.permutation(len(X))]
            y = y[rng.permutation(len(y))]
        i = (step % 10) * 60                     # 10 batches of 60 per epoch
        xb, yb = X[i:i + 60], y[i:i + 60]
        loss = cross_entropy(Tensor(xb) @ W + b, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    X_test, y_test = make_blobs(seed=1)
    accuracy = ((X_test @ W.data + b.data).argmax(axis=1) == y_test).mean()
    return losses, accuracy


losses, accuracy = train()
print(f"first loss {losses[0]:.3f} | last loss {losses[-1]:.3f} | log(3) = {np.log(3):.3f} | test accuracy {accuracy:.3f}")
lab.plot(losses, title="training loss", xlabel="step")
--- tests
_l, _a = train()
assert _a > 0.95, f"test accuracy is {_a:.2f}; this problem is solvable at ~0.99. The loss sits at log(3): the model finds NO relationship between inputs and labels. What could destroy that relationship before the model ever sees the data?"
assert np.mean(_l[-20:]) < 0.2, f"final training loss is {np.mean(_l[-20:]):.3f}; it should be well under 0.2"
--- solution
def train(steps=300):
    X, y = make_blobs()
    rng = np.random.RandomState(1)
    np.random.seed(0)
    W, b = randn(2, 3, scale=0.01), zeros(3)
    opt = SGD([W, b], lr=0.1)
    losses = []
    for step in range(steps):
        if step % 10 == 0:
            perm = rng.permutation(len(X))       # ONE permutation, applied to both
            X, y = X[perm], y[perm]
        i = (step % 10) * 60
        xb, yb = X[i:i + 60], y[i:i + 60]
        loss = cross_entropy(Tensor(xb) @ W + b, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    X_test, y_test = make_blobs(seed=1)
    accuracy = ((X_test @ W.data + b.data).argmax(axis=1) == y_test).mean()
    return losses, accuracy
--- hint
The symptom is "stuck at exactly \`log(classes)\`". The table says: the inputs carry no information about the labels. The model and optimizer are probably fine; look at what happens to the data.
--- hint
Step 1 of the routine: check that inputs and labels are still aligned after every transformation. Which transformation is applied here?
--- hint
\`rng.permutation\` is called twice, producing two *different* permutations: \`X\` and \`y\` are shuffled independently. Draw one permutation and index both arrays with it.
--- debrief
A loss pinned at exactly \`log(classes)\` is one of the most informative symptoms there is: the best the model can do is predict the class frequencies, which means that, from the model's point of view, the labels are random. Thirty-second diagnosis: after the shuffle, plot or print a few \`(x, y)\` pairs and see whether they still make sense. In real projects this bug appears as shuffling images and labels with different seeds, sorting one file list but not the other, or a \`zip\` over two data loaders.
:::

## Bug 2

:::code id=bug2 title="The regression that learns nothing"
Linear regression on data generated by a known linear function plus a little noise (standard deviation 0.1, so a perfect model has a loss of about 0.01). Run it, name the symptom, fix it.
--- setup
#use: base
--- starter
import lab

def train(steps=500):
    rng = np.random.RandomState(0)
    X = rng.randn(200, 3)
    y = X @ np.array([2.0, -1.0, 0.5]) + 0.3 + 0.1 * rng.randn(200)
    np.random.seed(0)
    W, b = randn(3, 1, scale=0.1), zeros(1)
    opt = SGD([W, b], lr=0.1)
    losses = []
    for step in range(steps):
        pred = Tensor(X) @ W + b
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, W.data.ravel(), y


losses, weights, y = train()
print(f"first loss {losses[0]:.3f} | last loss {losses[-1]:.4f} | variance of the targets {y.var():.3f}")
print("learned weights:", weights.round(3), "| true weights: [2, -1, 0.5]")
lab.plot(losses, title="training loss", xlabel="step")
--- tests
_l, _w, _y = train()
assert _l[-1] < 0.05, f"final loss is {_l[-1]:.3f}, and the variance of the targets is {_y.var():.3f}. A loss equal to the target variance means the model predicts the MEAN for every input. Print the shapes of \`pred\`, \`y\` and \`pred - y\`."
assert np.allclose(_w, [2.0, -1.0, 0.5], atol=0.05), f"the learned weights should be close to [2, -1, 0.5], got {_w.round(3)}"
--- solution
def train(steps=500):
    rng = np.random.RandomState(0)
    X = rng.randn(200, 3)
    y = X @ np.array([2.0, -1.0, 0.5]) + 0.3 + 0.1 * rng.randn(200)
    np.random.seed(0)
    W, b = randn(3, 1, scale=0.1), zeros(1)
    opt = SGD([W, b], lr=0.1)
    losses = []
    for step in range(steps):
        pred = Tensor(X) @ W + b
        loss = ((pred - y[:, None]) ** 2).mean()   # y as a column, matching pred's shape (200, 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, W.data.ravel(), y
--- hint
The loss converges, smoothly, to a suspicious value. Compare it with the variance of the targets that the cell prints.
--- hint
A model whose loss equals the target variance is outputting the mean of \`y\` regardless of the input. Look at the learned weights: they went to zero. The inputs are being ignored. Now check shapes: what is the shape of \`pred\`? Of \`y\`? Of \`pred - y\`?
--- hint
\`pred\` is \`(200, 1)\` and \`y\` is \`(200,)\`. Their difference broadcasts to \`(200, 200)\`: every prediction is compared with *every* target. Make the shapes match: \`y[:, None]\`.
--- debrief
You predicted this bug in chapter 0. \`(N, 1) - (N,)\` gives an \`(N, N)\` matrix: each prediction is penalized for its distance to all the targets, and the best single answer to "be close to every target" is their mean. The loss decreases, the curve looks healthy, and the weights are driven to zero. The tell is the plateau value: exactly the variance of \`y\`. Thirty-second diagnosis: assert shapes at the loss, always. \`assert pred.shape == y.shape\` on the line before a loss is among the highest-value lines of code you can write.
:::

## Bug 3

:::code id=bug3 title="The result that is too good"
The MLP language model from chapter 5, trained on 5,000 names for 1,500 steps. Recall the numbers you know: a model that knows nothing scores 3.30, a bigram table 2.45, and your fully trained MLP reached about 2.2. Run it, look at the loss, and decide whether to celebrate.
--- setup
#use: base
--- starter
import lab

words = open("names.txt").read().splitlines()[:5000]
stoi = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
stoi["."] = 0

def build_dataset(words, block_size=3):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            context = context[1:] + [ix]
            X.append(context)
            Y.append(ix)
    return np.array(X), np.array(Y)

def train(steps=1500):
    X, Y = build_dataset(words)
    np.random.seed(0)
    C, W1, b1 = randn(27, 10), randn(30, 100, scale=0.3), zeros(100)
    W2, b2 = randn(100, 27, scale=0.01), zeros(27)
    opt = SGD([C, W1, b1, W2, b2], lr=0.1)
    losses = []
    for step in range(steps):
        ix = np.random.randint(0, len(X), 32)
        logits = (C[X[ix]].reshape(-1, 30) @ W1 + b1).tanh() @ W2 + b2
        loss = cross_entropy(logits, Y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


losses = train()
print(f"first loss {losses[0]:.3f} | mean of last 100 losses {np.mean(losses[-100:]):.3f} | bigram baseline 2.45")
lab.plot(losses, title="training loss", xlabel="step")
--- tests
_X, _Y = build_dataset(["emma"])
_ctx = ["".join(".abcdefghijklmnopqrstuvwxyz"[i] for i in r) for r in _X]
assert _Y.tolist() == [5, 13, 13, 1, 0], "the targets for 'emma' should still be e, m, m, a, ."
assert _ctx == ["...", "..e", ".em", "emm", "mma"], f"for 'emma' the contexts should be ['...', '..e', '.em', 'emm', 'mma'], but they are {_ctx}. Compare each context with its target: the answer is sitting inside the input."
_final = np.mean(train()[-100:])
assert 1.9 < _final < 2.8, f"after the fix, the loss after 1500 steps should be in a plausible range (roughly 2.3 to 2.5), got {_final:.3f}"
--- solution
words = open("names.txt").read().splitlines()[:5000]
stoi = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
stoi["."] = 0

def build_dataset(words, block_size=3):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)                 # record the example first...
            Y.append(ix)
            context = context[1:] + [ix]      # ...then slide the window
    return np.array(X), np.array(Y)

def train(steps=1500):
    X, Y = build_dataset(words)
    np.random.seed(0)
    C, W1, b1 = randn(27, 10), randn(30, 100, scale=0.3), zeros(100)
    W2, b2 = randn(100, 27, scale=0.01), zeros(27)
    opt = SGD([C, W1, b1, W2, b2], lr=0.1)
    losses = []
    for step in range(steps):
        ix = np.random.randint(0, len(X), 32)
        logits = (C[X[ix]].reshape(-1, 30) @ W1 + b1).tanh() @ W2 + b2
        loss = cross_entropy(logits, Y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
--- hint
A loss far below what a much stronger, fully trained model achieves is not a triumph. Step 7: be suspicious of good news. The usual cause is that the model can see the answer.
--- hint
Step 1: look at the data. Print the first few rows of \`X\` next to \`Y\` for a single name, decoded back to characters.
--- hint
In \`build_dataset\`, the context is updated with the current character *before* the example is recorded, so the last character of every context **is** the target. Record \`(context, ix)\` first, then slide the window.
--- debrief
The model reached a loss near zero by learning to copy the last character of its input: the target had leaked into the features. **Leakage** is the most consequential bug in applied machine learning, because it produces excellent metrics. Real forms of it: features computed using information from the future; the same example (or a near-duplicate) in both train and test; normalization statistics computed over the whole dataset including the test split; a preprocessing step that encodes the label. The defense is the reflex you just used: know your baselines, and when a number beats them by an implausible margin, assume a leak until you have proven otherwise.
:::

## Bug 4

:::code id=bug4 title="High accuracy, wrong loss"
The same three-cluster classifier, this time with a hand-written loss function. It trains to perfect test accuracy. So is everything fine? Apply step 3 of the routine, then fix what you find.
--- setup
#use: base
--- starter
import lab

def nll(logits, y):
    exp = logits.exp()
    probs = exp / exp.sum(axis=0, keepdims=True)
    return -probs[np.arange(len(y)), y].log().mean()

def train(steps=300):
    X, y = make_blobs()
    rng = np.random.RandomState(1)
    np.random.seed(0)
    W, b = randn(2, 3, scale=0.01), zeros(3)
    opt = SGD([W, b], lr=0.1)
    losses = []
    for step in range(steps):
        ix = rng.randint(0, len(X), 64)
        loss = nll(Tensor(X[ix]) @ W + b, y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    X_test, y_test = make_blobs(seed=1)
    accuracy = ((X_test @ W.data + b.data).argmax(axis=1) == y_test).mean()
    return losses, accuracy


losses, accuracy = train()
print(f"first loss {losses[0]:.3f} | last loss {losses[-1]:.3f} | log(3) = {np.log(3):.3f} | test accuracy {accuracy:.3f}")
lab.plot(losses, title="training loss", xlabel="step")
--- tests
_l, _a = train()
assert abs(_l[0] - np.log(3)) < 0.1, f"the loss at initialization is {_l[0]:.3f}, but with 3 classes and near-zero initial weights it must be close to log(3) = 1.099. (Is {_l[0]:.2f} the log of some other number in this script?)"
assert np.mean(_l[-20:]) < 0.1, f"final loss should be below 0.1 on this easy problem, got {np.mean(_l[-20:]):.3f}"
assert _a > 0.95, f"accuracy dropped to {_a:.2f}"
--- solution
def nll(logits, y):
    exp = logits.exp()
    probs = exp / exp.sum(axis=1, keepdims=True)     # normalize over CLASSES (axis 1), not over the batch
    return -probs[np.arange(len(y)), y].log().mean()

def train(steps=300):
    X, y = make_blobs()
    rng = np.random.RandomState(1)
    np.random.seed(0)
    W, b = randn(2, 3, scale=0.01), zeros(3)
    opt = SGD([W, b], lr=0.1)
    losses = []
    for step in range(steps):
        ix = rng.randint(0, len(X), 64)
        loss = nll(Tensor(X[ix]) @ W + b, y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    X_test, y_test = make_blobs(seed=1)
    accuracy = ((X_test @ W.data + b.data).argmax(axis=1) == y_test).mean()
    return losses, accuracy
--- hint
Step 3: the loss at initialization should be \`log(3) = 1.099\`. What is it here?
--- hint
It is about 4.16, which is \`log(64)\`, and 64 is the batch size. The loss thinks there are 64 classes. Which operation in \`nll\` decides what the probabilities are normalized over?
--- hint
\`exp.sum(axis=0, ...)\` sums over the batch dimension, so each *column* sums to 1: a distribution over examples, for each class. Softmax must normalize over classes: \`axis=1\`.
--- debrief
The accuracy was perfect, and the model was still wrong: its "probabilities" were normalized over the batch rather than over the classes, so they were meaningless as probabilities, the loss value was meaningless, and anything downstream that relied on them (calibration, sampling, comparing losses between runs) would have been garbage. Accuracy only checks which logit is largest, and this broken objective happened to push the right one up. Two lessons. A good headline metric does not certify the pipeline. And the loss at initialization caught the bug instantly: \`log(64)\` instead of \`log(3)\` even told you *which* axis was wrong. In practice, do not hand-write this function at all: use the fused, numerically stable \`cross_entropy\`.
:::

## Bug 5

:::code id=bug5 title="The model that cannot memorize 16 examples"
Step 4 of the routine: overfit a tiny batch. Here are 16 random inputs with random labels and a small MLP. There is nothing to generalize, but a network should be able to *memorize* 16 examples and drive the loss to nearly zero. This one cannot. Find out why. (Step 5 will help.)
--- setup
#use: base
--- starter
import lab

def train(steps=1000):
    rng = np.random.RandomState(0)
    X, y = rng.randn(16, 10), rng.randint(0, 5, 16)
    np.random.seed(0)
    p = {"W1": randn(10, 4, scale=0.3), "b1": zeros(4), "W2": randn(4, 5, scale=0.1), "b2": zeros(5)}
    opt = SGD(list(p.values()), lr=0.5)
    losses = []
    for step in range(steps):
        h = (Tensor(X) @ p["W1"] + p["b1"]).tanh()
        h = Tensor(np.clip(h.data, -0.999, 0.999))       # keep activations away from exactly +-1, for numerical safety
        loss = cross_entropy(h @ p["W2"] + p["b2"], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, p


losses, p = train()
print(f"first loss {losses[0]:.3f} | last loss {losses[-1]:.4f}")
for name, t in p.items():
    print(f"   {name}: mean |gradient| = {np.abs(t.grad).mean():.2e}")
lab.plot(losses, title="overfitting 16 examples", xlabel="step", logy=True)
--- tests
_l, _p = train()
assert np.abs(_p["W1"].grad).sum() > 0, "W1 still receives exactly zero gradient: it is not connected to the loss. The first layer never learns, so the model is a linear classifier on 4 frozen random features. Where is the graph being cut?"
assert _l[-1] < 0.05, f"the model should memorize 16 examples: final loss below 0.05, got {_l[-1]:.3f}"
--- solution
def train(steps=1000):
    rng = np.random.RandomState(0)
    X, y = rng.randn(16, 10), rng.randint(0, 5, 16)
    np.random.seed(0)
    p = {"W1": randn(10, 4, scale=0.3), "b1": zeros(4), "W2": randn(4, 5, scale=0.1), "b2": zeros(5)}
    opt = SGD(list(p.values()), lr=0.5)
    losses = []
    for step in range(steps):
        h = (Tensor(X) @ p["W1"] + p["b1"]).tanh()      # no detour through .data: the graph stays connected
        loss = cross_entropy(h @ p["W2"] + p["b2"], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, p
--- hint
The cell already prints step 5 for you: the mean absolute gradient of each parameter. Read those four numbers.
--- hint
\`W1\` and \`b1\` have a gradient of exactly zero. Not small: zero. The loss does not depend on them as far as autograd can tell. Somewhere between the first layer and the loss, the computation graph is cut.
--- hint
\`Tensor(np.clip(h.data, ...))\` takes the raw array out of the graph and wraps it in a *brand-new* Tensor with no history. Everything before that line is invisible to \`backward()\`. Remove the line (tanh never needs this "safety"), or express the operation with Tensor methods.
--- debrief
Reaching into \`.data\` (in PyTorch: \`.detach()\`, \`.item()\`, \`.numpy()\`, or rebuilding a tensor with \`torch.tensor(x)\`) and then continuing the computation **cuts the graph**. Nothing fails; the layers upstream simply stop learning and the model trains as a weaker version of itself. On a real task you would have seen only "trains, but worse than expected", which is nearly impossible to diagnose from the loss curve. The tiny-batch test turned that vague underperformance into a hard failure, and the per-parameter gradient check located it in one print. Make both permanent habits: **overfit a small batch before every real run, and check that no parameter has a zero or missing gradient.**
:::

## What you practiced

Five bugs, and each one was caught by a cheap, generic check rather than by staring at code:

| Bug | Symptom | The check that catches it |
|---|---|---|
| Inputs and labels shuffled separately | loss stuck at \`log(classes)\` | look at \`(x, y)\` pairs after the pipeline |
| \`(N, 1)\` vs \`(N,)\` broadcast | loss plateaus at the target variance | assert shapes at the loss |
| Target inside the context | loss implausibly low | compare with baselines; look at the data |
| Softmax over the wrong axis | initial loss is \`log(batch size)\` | loss at initialization |
| Graph cut by \`.data\` | cannot overfit 16 examples | tiny-batch overfit; per-parameter gradients |

:::reflect id=routine
You are handed a training script for a new model. It runs, and the dev accuracy is "a bit disappointing". Before changing any hyperparameter, what do you do, in order, and what would each step rule out?
---
A good answer follows the routine and says what each step eliminates. (1) **Look at the data** as the model receives it, after all preprocessing: decoded inputs next to labels. Rules out misalignment, corrupted inputs, wrong labels, leakage visible to the eye. (2) **Compute the reference numbers**: the loss of a uniform prediction, and a trivial baseline's score. Without them "disappointing" has no meaning; with them you may discover the model is barely above (or suspiciously far above) the baseline. (3) **Check the loss at initialization** against \`log(classes)\`: rules out a broken loss, wrong axis, bad output scaling, mis-scaled inputs. (4) **Overfit a tiny batch** to near-zero loss: rules out a cut graph, a model that cannot represent the mapping, a broken optimizer step, a learning rate that is wildly off. (5) **Check per-parameter gradients and updates**: locates dead or disconnected parts. (6) Only then **read the curves**: train versus dev tells you whether the problem is underfitting (scale up, train longer) or overfitting (regularize, more data), and **look at the errors** the model actually makes. Hyperparameter tuning comes last because every earlier step can reveal a bug that no hyperparameter would fix, and tuning a buggy pipeline wastes compute and hides the bug further.
:::
`,f=`# From here to research
> You can build the thing. What remains is judgment: sizing models on a napkin, running experiments that actually mean something, and choosing what to build next.

:::lib id=base
import numpy as np, random
from nanograd import Tensor, cross_entropy, randn, zeros, SGD
words = open("names.txt").read().splitlines()
stoi = {c: i + 1 for i, c in enumerate(sorted(set("".join(words))))}
stoi["."] = 0

def build_dataset(words, block_size=3):
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            X.append(context); Y.append(stoi[ch]); context = context[1:] + [stoi[ch]]
    return np.array(X), np.array(Y)

random.seed(42)
_w = list(words)
random.shuffle(_w)
_n1, _n2 = int(0.8 * len(_w)), int(0.9 * len(_w))
Xtr, Ytr = build_dataset(_w[:_n1])
Xdev, Ydev = build_dataset(_w[_n1:_n2])
:::

## Where you are

You have built, from an empty file each time: an autograd engine, an MLP, the backward pass of batch norm, Adam, a BPE tokenizer and a GPT. You know what the loss should be before training starts, what healthy activations look like, and how five kinds of silent bugs present themselves.

That is the mechanical foundation, and it is the part most people skip. What distinguishes strong engineers and researchers from there on is less about knowing more architectures and more about three habits of mind, which this chapter is about:

1. **Estimating before computing.** Knowing roughly how big, how slow and how expensive something is, before running it.
2. **Experimental discipline.** Knowing whether a result is real.
3. **Taste.** Choosing problems and reading the literature actively.

## Napkin math

Experienced people carry a handful of formulas that let them sanity-check almost any claim about a model in their head. Start with the most basic: where do a transformer's parameters live?

A GPT-2-style model with embedding size \`C\`, \`L\` layers, vocabulary \`V\` and context length \`T\` has:

| Component | Parameters |
|---|---|
| Token embedding | \`V * C\` (shared with the output layer: **weight tying**, so it is counted once) |
| Position embedding | \`T * C\` |
| Each block: two layer norms | \`2 * 2C\` (a gain and a bias each) |
| Each block: attention | \`3C * C + 3C\` (query, key, value projections with biases) \`+ C * C + C\` (output projection) |
| Each block: MLP | \`C * 4C + 4C\` (expand) \`+ 4C * C + C\` (project back) |
| Final layer norm | \`2C\` |

:::predict id=where
In one transformer block of that design, which part holds the most parameters?
- [ ] The attention projections
- [x] The MLP
- [ ] The layer norms
- [ ] They are about equal
---
Attention has four \`C × C\` matrices: about \`4C²\`. The MLP has a \`C × 4C\` and a \`4C × C\` matrix: about \`8C²\`. So roughly **two thirds of each block's parameters are in the MLP**, and one third in attention; layer norms and biases are negligible. Attention gets the fame, but most of the weights, and plausibly much of the stored knowledge, sit in the MLPs. Per block the total is about \`12C²\`, which gives the quick formula for the whole network: **parameters ≈ 12 · L · C²**, plus embeddings.
:::

:::code id=params title="Count the parameters of GPT-2"
Write \`gpt_params(vocab, block, n_layer, n_embd)\` returning the exact parameter count of the model described in the table above (with weight tying, and biases as listed). Then check it against the well-known sizes: GPT-2 small is \`(50257, 1024, 12, 768)\`.
--- starter
def gpt_params(vocab, block, n_layer, n_embd):
    ...


n = gpt_params(50257, 1024, 12, 768)
print(f"GPT-2 small: {n:,} parameters")
print(f"quick formula 12 * L * C^2 = {12 * 12 * 768**2:,} (blocks only)")
--- tests
_n = gpt_params(50257, 1024, 12, 768)
assert isinstance(_n, int), f"return an int, got {type(_n).__name__}"
_C = 768
_block = 2 * 2 * _C + (3 * _C * _C + 3 * _C) + (_C * _C + _C) + (_C * 4 * _C + 4 * _C) + (4 * _C * _C + _C)
assert _n != 50257 * _C * 2 + 1024 * _C + 12 * _block + 2 * _C, "you counted the token embedding twice: the output layer shares its weights (weight tying)"
assert _n == 124439808, f"GPT-2 small has 124,439,808 parameters; you got {_n:,} (off by {_n - 124439808:,}). Per block it should be {_block:,}."
assert gpt_params(50257, 1024, 24, 1024) == 354823168, f"GPT-2 medium (24 layers, 1024 dims) has 354,823,168 parameters; you got {gpt_params(50257, 1024, 24, 1024):,}"
--- solution
def gpt_params(vocab, block, n_layer, n_embd):
    C = n_embd
    embeddings = vocab * C + block * C
    attention = (3 * C * C + 3 * C) + (C * C + C)
    mlp = (C * 4 * C + 4 * C) + (4 * C * C + C)
    per_block = 2 * (2 * C) + attention + mlp
    return embeddings + n_layer * per_block + 2 * C
--- hint
Translate the table row by row. Embeddings: \`vocab * C + block * C\`.
--- hint
One block: \`2 * (2 * C)\` for the layer norms, \`(3 * C * C + 3 * C) + (C * C + C)\` for attention, \`(C * 4 * C + 4 * C) + (4 * C * C + C)\` for the MLP.
--- hint
Total: embeddings + \`n_layer\` × block + \`2 * C\` for the final layer norm. Do not add a separate output layer: it is tied to the token embedding.
--- debrief
124,439,808: the "124M" in GPT-2's name, reproduced from a table. Notice that the token embedding alone is 38.6M, 31% of the model: at small scale the vocabulary dominates; at large scale the \`12·L·C²\` term does. When a paper says "a 7B model", you can now work backwards to plausible values of \`L\` and \`C\`, and when someone's parameter count is off by a factor of two, you will know before they do.
:::

A few more estimates worth having ready. Each is one line of arithmetic.

**Memory for weights.** Parameters × bytes per parameter: 4 bytes in float32, 2 in float16/bfloat16, 1 with 8-bit quantization.

:::predict id=memory
How much memory do the weights of a 7-billion-parameter model take in 16-bit precision?
- [ ] About 3.5 GB
- [ ] About 7 GB
- [x] About 14 GB
- [ ] About 56 GB
---
7 × 10⁹ parameters × 2 bytes = 14 × 10⁹ bytes ≈ 14 GB. In float32 it would be 28 GB; quantized to 4 bits, about 3.5 GB, which is why quantized 7B models run on laptops. For **training**, budget several times the weight memory: gradients (1×), Adam's two moment estimates (2×), and the activations saved for the backward pass, which scale with batch size × sequence length × layers and usually dominate.
:::

**Compute for training.** A forward pass costs about 2 floating-point operations per parameter per token (one multiply and one add for each weight); the backward pass about twice that. So training costs roughly **6 × parameters × tokens** FLOPs. Doubling the model *and* the dataset quadruples the bill.

**Attention scales with the square of context.** Every token attends to every earlier token: \`T²\` affinities per head per layer. Doubling the context length quadruples the attention cost and memory. This is why context length is a scarce resource and why tokenization efficiency (chapter 10) matters.

**The loss you should see first.** \`log(vocab)\`. For GPT-2: \`log(50257) ≈ 10.82\`. If the first logged loss of a fresh model is 11.5 or 7.0, stop and find out why.

## Is the result real?

The second habit is the one that most separates trustworthy work from the rest. Training is a noisy process: the random initialization and the random order of minibatches change the final number. So a single run of A and a single run of B tell you very little about whether A is better than B.

:::code id=seeds title="How big is the noise?"
Two versions of the chapter 5 model, one with 100 hidden units and one with 120, each trained from 5 different random seeds. Everything else is identical. Before you run it, guess: how much will the dev loss vary between seeds of the *same* configuration? Then run it (about ten seconds) and compare that spread with the difference between the two configurations.
--- setup
#use: base
--- starter
def run(hidden, seed, steps=1500):
    np.random.seed(seed)
    p = {"C": randn(27, 10), "W1": randn(30, hidden, scale=(5 / 3) / 30**0.5), "b1": zeros(hidden),
         "W2": randn(hidden, 27, scale=0.01), "b2": zeros(27)}
    forward = lambda X: (p["C"][X].reshape(-1, 30) @ p["W1"] + p["b1"]).tanh() @ p["W2"] + p["b2"]
    opt = SGD(list(p.values()), lr=0.1)
    for _ in range(steps):
        ix = np.random.randint(0, len(Xtr), 32)
        loss = cross_entropy(forward(Xtr[ix]), Ytr[ix])
        opt.zero_grad(); loss.backward(); opt.step()
    return cross_entropy(forward(Xdev[:5000]), Ydev[:5000]).item()

for hidden in (100, 120):
    results = [run(hidden, seed) for seed in range(5)]
    print(f"hidden={hidden}: " + "  ".join(f"{r:.4f}" for r in results) + f"   mean {np.mean(results):.4f} ± {np.std(results, ddof=1):.4f}")
:::

:::predict id=significant
Suppose you had run each configuration **once** and happened to get \`2.3956\` for 100 hidden units and \`2.3702\` for 120. A colleague concludes: "The bigger model improves the loss by 0.025." Looking at the full table you just produced, what is the right response?
- [ ] Agree: 0.025 is a clear improvement
- [x] The difference is within the seed-to-seed noise; with these runs we cannot say that either is better
- [ ] The smaller model is actually better
- [ ] Rerun with a larger learning rate
---
The spread between seeds of the *same* configuration is about ±0.01, and individual runs range over roughly 0.03: as large as the claimed improvement. The two means differ by only a few thousandths, far less than the noise. Pick a different pair of seeds and you could "show" the opposite. The honest statement is "no detectable difference at this budget". This is the most common way to fool yourself in empirical work, and it scales: many published improvements of a fraction of a percent are smaller than the seed variance that the paper never measured. Before believing a difference, ask: **how many seeds, and how large is the gap compared with the spread?**
:::

The rest of experimental discipline follows the same logic of not fooling yourself:

- **Change one thing at a time.** If you change the architecture, the learning rate and the data in one run and the result improves, you have learned nothing about why.
- **Tune the baseline as hard as your method.** The classic way a new method "wins" is against a baseline run with default settings. An honest comparison gives both the same tuning budget and the same compute.
- **Write down the expectation first.** Before every run, note what you think will happen and why. A run that confirms the prediction teaches you a little; a run that contradicts it teaches you a lot, but only if you committed to the prediction. (This course was built around that mechanism.)
- **Keep a log.** For every run: the exact code version, the configuration, the seed, the result, and one line of interpretation. Memory is not a lab notebook, and you *will* want to know, in three weeks, what the difference between run 14 and run 17 was.
- **Look at outputs, not just metrics.** Read samples. Look at the examples the model gets most wrong. A metric is a summary, and the bugs of chapter 11 all hid behind acceptable summaries.
- **Ablate.** When something complex works, remove pieces one at a time to find out which ones matter. Often it is fewer than you thought.

:::reflect id=design
A blog post claims: "Our new activation function improves language-model quality." They report one training run with the new activation (dev loss 3.21) against one run with the standard one (3.26). List the questions you would ask, or the additional experiments you would require, before believing the claim.
---
The essentials: (1) **Noise**: how many seeds? What is the run-to-run standard deviation? A 0.05 gap means nothing without it. (2) **Baseline tuning**: was the learning rate (and warmup, weight decay, initialization) tuned separately for each activation, with the same budget? A new activation often changes the optimal learning rate, and comparing both at the baseline's default, or both at the new method's tuned setting, biases the result. (3) **Equal budget**: same parameter count, same compute per step, same number of steps and tokens? If the new function is slower, compare at equal wall-clock time too. (4) **Where the number comes from**: is 3.21 a dev loss at the end of training, or the best checkpoint chosen by looking at that same dev set? Is there a held-out test set? (5) **Generality**: does it hold at another model size, another dataset, longer training? Many effects appear early in training and vanish at convergence, or hold only at small scale. (6) **Mechanism and ablation**: is there evidence for *why* it helps (activation statistics, gradient flow), and does the improvement survive when the rest of the setup is changed? Requiring these is not cynicism; it is the minimum needed to tell a real effect from the noise and the flexibility of the experimenter.
:::

## Reading papers actively

Reading a paper front to back, nodding, is the reading equivalent of watching someone else code. Use the loop you have been practicing:

1. **Read the abstract and the first figure, then stop and predict.** What is the method, given only that? How would *you* have solved the stated problem? Which result table will carry the claim?
2. **Read for the delta.** Most papers are one idea plus scaffolding. Find the one idea, and state it in a sentence.
3. **Interrogate the evidence** with the questions from the card above: baselines, seeds, budgets, ablations.
4. **Reimplement the core.** Not the whole system: the smallest version of the key idea, on a problem you can train in minutes. Nothing reveals what a paper left out like trying to reproduce its central claim.

A good starting list, in an order that follows this course. For each one, you already own the prerequisites:

| Paper | Why |
|---|---|
| Bengio et al. 2003, *A Neural Probabilistic Language Model* | the chapter 5 model; where embeddings come from |
| Glorot & Bengio 2010; He et al. 2015 | initialization, the chapter 6 arguments in full |
| Ioffe & Szegedy 2015, *Batch Normalization* | chapters 6 and 7 |
| He et al. 2015, *Deep Residual Learning* | residual connections |
| Kingma & Ba 2014, *Adam*; Loshchilov & Hutter 2017, *AdamW* | chapter 8 |
| Vaswani et al. 2017, *Attention Is All You Need* | chapter 9; note what GPT later dropped (the encoder) and changed (pre-norm) |
| Radford et al. 2019, *GPT-2* | the model whose parameters you just counted |
| Kaplan et al. 2020 and Hoffmann et al. 2022 | scaling laws: how loss depends on parameters, data and compute |
| Sutton 2019, *The Bitter Lesson* (essay) | the most important one-page argument about where progress comes from |
| Karpathy 2019, *A Recipe for Training Neural Networks* (essay) | chapter 11, from its source |

And watch Andrej Karpathy's *Neural Networks: Zero to Hero* lecture series. This course follows a path he laid out there; seeing him work through the same ideas live, including his mistakes and how he catches them, is worth more than any summary.

## Capstones

The browser was a good gym. Real work needs a GPU and PyTorch. These projects are ordered by difficulty; each is a few days to a few weeks, and each is the kind of thing you can show to someone who is hiring.

**1. Port your GPT to PyTorch.** Rewrite chapter 9 with \`torch.nn\` and train it on the "tiny Shakespeare" dataset (1 MB of text, character level). Target: a validation loss around 1.5 with a model of about 10M parameters. Before the first run, write down the loss you expect at step 0. Run the chapter 11 routine on your own code.

**2. Reproduce GPT-2 small.** Implement the exact architecture, load OpenAI's released weights into *your* module, and verify that you produce identical logits. This forces every detail (weight tying, pre-norm, the GELU variant, the attention bias) to be exactly right, and it is a bug hunt against a ground truth.

**3. An ablation study.** Take project 1 and answer one question properly: does pre-norm beat post-norm? How much do residual-scaled initializations matter at depth 12? Does warmup matter at this scale? Three seeds per configuration, one variable at a time, a plot with error bars, a paragraph of interpretation. This is a miniature research paper, and doing one teaches more about research than reading fifty.

**4. Implement a paper from scratch.** Pick one with a small core idea: LoRA (low-rank fine-tuning), rotary position embeddings, a KV cache for fast sampling, or dropout and label smoothing as regularizers. Reproduce one figure or table at small scale.

**5. Fine-tune and evaluate.** Take a small pretrained model, fine-tune it on a task you care about, and, the hard part, build an evaluation you trust: a held-out set, a baseline, a metric whose failure modes you have looked at by hand.

For every project, the deliverable is not only code. It is a short write-up: what you expected, what happened, what surprised you, and what you would do next. Writing it is where the understanding consolidates, and it is what other people can actually evaluate.

## The loop, once more

Predict. Build. Break. Explain.

It worked on a derivative of \`a * b + c\`, and it works on a research question. The people whose understanding you admire are, for the most part, people who have gone around that loop many thousands of times on problems small enough to finish, and who never let a surprising number pass without finding out why.

You have the tools to do the same. Close this tab, open an empty file, and build something.
`;function p(){return{async:!1,breaks:!1,extensions:null,gfm:!0,hooks:null,pedantic:!1,renderer:null,silent:!1,tokenizer:null,walkTokens:null}}var m=p();function h(e){m=e}var g={exec:()=>null};function _(e){let t=[];return n=>{let r=Math.max(0,Math.min(3,n-1)),i=t[r];return i||(i=e(r),t[r]=i),i}}function v(e,t=``){let n=typeof e==`string`?e:e.source,r={replace:(e,t)=>{let i=typeof t==`string`?t:t.source;return i=i.replace(b.caret,`$1`),n=n.replace(e,i),r},getRegex:()=>new RegExp(n,t)};return r}var y=((e=``)=>{try{return!!RegExp(`(?<=1)(?<!1)`+e)}catch{return!1}})(),b={codeRemoveIndent:/^(?: {0,3}\t| {1,4})/gm,listInterruptsParagraph:/^ {0,3}(?:[*+-]|1[.)])[ \t]+[^ \t\n]/,outputLinkReplace:/\\([\[\]])/g,indentCodeCompensation:/^(\s+)(?:```)/,beginningSpace:/^\s+/,endingHash:/#$/,startingSpaceChar:/^ /,endingSpaceChar:/ $/,endingSpaceTabChar:/[ \t]$/,nonSpaceChar:/[^ ]/,newLineCharGlobal:/\n/g,tabCharGlobal:/\t/g,leadingSpaceTab:/^[ \t]+/,multipleSpaceGlobal:/\s+/g,blankLine:/^[ \t]*$/,doubleBlankLine:/\n[ \t]*\n[ \t]*$/,blockquoteStart:/^ {0,3}>/,blockquoteSetextReplace:/\n {0,3}((?:=+|-+)[ \t]*)(?=\n|$)/g,blockquoteSetextReplace2:/^ {0,3}>[ \t]?/gm,blockquoteMarkerWhitespace:/^( {0,3}>)([ \t]+)/gm,listReplaceNesting:/^ {1,4}(?=( {4})*[^ ])/g,listIsTask:/^\[[ xX]\][ \t]+\S/,listReplaceTask:/^\[[ xX]\][ \t]+/,listTaskCheckbox:/\[[ xX]\]/,anyLine:/\n.*\n/,hrefBrackets:/^<(.*)>$/,tableDelimiter:/[:|]/,tableAlignChars:/^\||\| *$/g,tableRowBlankLine:/\n[ \t]*$/,tableAlignRight:/^ *-+: *$/,tableAlignCenter:/^ *:-+: *$/,tableAlignLeft:/^ *:-+ *$/,startATag:/^<a /i,endATag:/^<\/a>/i,startPreScriptTag:/^<(pre|code|kbd|script)(\s|>)/i,endPreScriptTag:/^<\/(pre|code|kbd|script)(\s|>)/i,startAngleBracket:/^</,endAngleBracket:/>$/,pedanticHrefTitle:/^([^'"]*[^\s])\s+(['"])(.*)\2/,unicodeAlphaNumeric:/[\p{L}\p{N}]/u,numericCharacterReference:/&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));/,numericCharacterReferenceOrAmpersand:/&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/g,escapeTest:/[&<>"']/,escapeReplace:/[&<>"']/g,escapeTestNoEncode:/[<>"']|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/,escapeReplaceNoEncode:/[<>"']|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/g,caret:/(^|[^\[])\^/g,percentDecode:/%25/g,findPipe:/\|/g,splitPipe:/ \|/,slashPipe:/\\\|/g,carriageReturn:/\r\n|\r/g,spaceLine:/^ +$/gm,notSpaceStart:/^\S*/,endingNewline:/\n$/,listItemRegex:e=>RegExp(`^( {0,3}${e})((?:[	 ][^\\n]*)?(?:\\n|$))`),nextBulletRegex:_(e=>RegExp(`^ {0,${e}}(?:[*+-]|\\d{1,9}[.)])((?:[ 	][^\\n]*)?(?:\\n|$))`)),hrRegex:_(e=>RegExp(`^ {0,${e}}((?:-[ 	]*){3,}|(?:_[ 	]*){3,}|(?:\\*[ 	]*){3,})(?:\\n+|$)`)),fencesBeginRegex:_(e=>RegExp(`^ {0,${e}}(?:\`\`\`|~~~)`)),headingBeginRegex:_(e=>RegExp(`^ {0,${e}}#{1,6}(?:\\s|$)`)),pedanticHeadingBeginRegex:_(e=>RegExp(`^ {0,${e}}#`)),htmlBeginRegex:_(e=>RegExp(`^ {0,${e}}(?:</?(?:${fe})(?: +|$|/?>)|<(?:(?:script|pre|style|textarea)(?:[\\s>]|$)|!--)|<\\?|<![A-Za-z]|<!\\[CDATA\\[)`,`i`)),blockquoteBeginRegex:_(e=>RegExp(`^ {0,${e}}>`)),nestedContainerMarkers:/^(?: {0,3}(?:(?:[*+-]|\d{1,9}[.)])[ \t]+|>[ \t]?))+/},x=/^(?:[ \t]*(?:\n|$))+/,S=/^((?: {4}| {0,3}\t)[^\n]+(?:\n(?:[ \t]*(?:\n|$))*)?)+/,ee=/^ {0,3}(`{3,}(?=[^`\n]*(?:\n|$))|~{3,})([^\n]*)(?:\n|$)(?:|([\s\S]*?)(?:\n|$))(?: {0,3}(?:(?=`)\1`*|(?=~)\1~*) *(?=\n|$)|$)/,te=/^ {0,3}((?:-[\t ]*){3,}|(?:_[ \t]*){3,}|(?:\*[ \t]*){3,})(?:\n+|$)/,ne=/^ {0,3}(#{1,6})(?=\s|$)(.*)(?:\n+|$)/,re=/ {0,3}(?:[*+-]|\d{1,9}[.)])/,ie=/^(?!bull |blockCode|fences|blockquote|heading|html|table)((?:.|\n(?!\s*?\n|bull |fences|blockquote|heading|hr|html|table))+?)\n {0,3}(=+|-+)[ \t]*(?:\n+|$)/,ae=v(ie).replace(/bull/g,re).replace(/blockCode/g,/(?: {4}| {0,3}\t)/).replace(/fences/g,/ {0,3}(?:`{3,}|~{3,})/).replace(/blockquote/g,/ {0,3}>/).replace(/heading/g,/ {0,3}#{1,6}(?:\s|$)/).replace(/hr/g,/ {0,3}(?:(?:-[\t ]*){3,}|(?:_[ \t]*){3,}|(?:\*[ \t]*){3,})(?:\n+|$)/).replace(/html/g,/ {0,3}<[^\n>]+>\n/).replace(/\|table/g,``).getRegex(),oe=v(ie).replace(/bull/g,re).replace(/blockCode/g,/(?: {4}| {0,3}\t)/).replace(/fences/g,/ {0,3}(?:`{3,}|~{3,})/).replace(/blockquote/g,/ {0,3}>/).replace(/heading/g,/ {0,3}#{1,6}(?:\s|$)/).replace(/hr/g,/ {0,3}(?:(?:-[\t ]*){3,}|(?:_[ \t]*){3,}|(?:\*[ \t]*){3,})(?:\n+|$)/).replace(/html/g,/ {0,3}<[^\n>]+>\n/).replace(/table/g,/ {0,3}\|?(?:[:\- ]*\|)+[\:\- ]*\n/).getRegex(),se=/^([^\n]+(?:\n(?!hr|heading|lheading|blockquote|fences|list|html|table|[ \t]+\n)[^\n]+)*)/,ce=/^[^\n]+/,le=/(?!\s*\])(?:\\[\s\S]|[^\[\]\\\n]|\n(?![ \t]*\n))+/,ue=v(/^ {0,3}\[(label)\]: *(?:\n[ \t]*)?([^<\s][^\s]*|<.*?>)(?:(?: +(?:\n[ \t]*)?| *\n[ \t]*)(title))? *(?:\n+|$)/).replace(`label`,le).replace(`title`,/(?:"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\\n]|\n(?!\n))*'|\((?:\\[\s\S]|[^()\\])*\))/).getRegex(),de=v(/^(bull)([ \t][^\n]*?)?(?:\n|$)/).replace(/bull/g,re).getRegex(),fe=`address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|details|dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|header|hr|html|iframe|legend|li|link|main|menu|menuitem|meta|nav|noframes|ol|optgroup|option|p|param|search|section|summary|table|tbody|td|tfoot|th|thead|title|tr|track|ul`,pe=/<!--(?:-?>|[\s\S]*?(?:-->|$))/,me=v(`^ {0,3}(?:<(script|pre|style|textarea)[\\s>][\\s\\S]*?(?:</\\1>[^\\n]*\\n*|$)|comment[^\\n]*(\\n+|$)|<\\?[\\s\\S]*?(?:\\?>[^\\n]*\\n*|$)|<![A-Z][\\s\\S]*?(?:>[^\\n]*\\n*|$)|<!\\[CDATA\\[[\\s\\S]*?(?:\\]\\]>[^\\n]*\\n*|$)|</?(tag)(?:[ \\t]+|\\n|/?>|$)[\\s\\S]*?(?:(?:\\n[ 	]*)+\\n|$)|<(?!(?:script|pre|style|textarea)(?![a-z0-9-]))([a-z][a-z0-9-]*)(?:attribute)*? */?>(?=[ \\t]*(?:\\n|$))[\\s\\S]*?(?:(?:\\n[ 	]*)+\\n|$)|</[a-z][a-z0-9-]*\\s*>(?=[ \\t]*(?:\\n|$))[\\s\\S]*?(?:(?:\\n[ 	]*)+\\n|$))`,`i`).replace(`comment`,pe).replace(`tag`,fe).replace(`attribute`,/ +[a-zA-Z:_][\w.:-]*(?: *= *"[^"\n]*"| *= *'[^'\n]*'| *= *[^\s"'=<>`]+)?/).getRegex(),he=e=>v(se).replace(`hr`,te).replace(`heading`,` {0,3}#{1,6}(?:\\s|$)`).replace(`|lheading`,``).replace(`|table`,``).replace(`blockquote`,` {0,3}>`).replace(`fences`," {0,3}(?:`{3,}(?=[^`\\n]*(?:\\n|$))|~~~)[^\\n]*(?:\\n|$)").replace(`list`,e).replace(`html`,` {0,3}(?:</?(?:tag)(?: +|\\n|/?>)|<(?:(?:script|pre|style|textarea)(?:[\\s>]|$)|!--)|<\\?|<![A-Za-z]|<!\\[CDATA\\[)`).replace(`tag`,fe).getRegex(),ge=he(/ {0,3}(?:[*+-]|1[.)])[ \t]+[^ \t\n]/),_e=he(/ {0,3}(?:[*+-]|\d{1,9}[.)])(?:[ \t]|\n|$)/),ve={blockquote:v(/^( {0,3}> ?(?:(?![ \t]*(?:\n|$))(paragraph)|[^\n]*)(?:\n|$))+/).replace(`paragraph`,_e).getRegex(),code:S,def:ue,fences:ee,heading:ne,hr:te,html:me,lheading:ae,list:de,newline:x,paragraph:ge,table:g,text:ce},ye=v(`^ *([^\\n ].*)\\n {0,3}((?:\\| *)?:?-+:? *(?:\\| *:?-+:? *)*(?:\\| *)?)(?:\\n((?:(?! *\\n|hr|heading|blockquote|code|fences|list|html).*(?:\\n|$))*)\\n*|$)`).replace(`hr`,te).replace(`heading`,` {0,3}#{1,6}(?:\\s|$)`).replace(`blockquote`,` {0,3}>`).replace(`code`,`(?: {4}| {0,3}	)[^\\n]`).replace(`fences`," {0,3}(?:`{3,}(?=[^`\\n]*(?:\\n|$))|~~~)[^\\n]*(?:\\n|$)").replace(`list`,` {0,3}(?:[*+-]|1[.)])[ \\t]`).replace(`html`,` {0,3}(?:</?(?:tag)(?: +|\\n|/?>)|<(?:(?:script|pre|style|textarea)(?:[\\s>]|$)|!--)|<\\?|<![A-Za-z]|<!\\[CDATA\\[)`).replace(`tag`,fe).getRegex(),be={...ve,lheading:oe,table:ye,paragraph:v(se).replace(`hr`,te).replace(`heading`,` {0,3}#{1,6}(?:\\s|$)`).replace(`|lheading`,``).replace(`table`,ye).replace(`blockquote`,` {0,3}>`).replace(`fences`," {0,3}(?:`{3,}(?=[^`\\n]*(?:\\n|$))|~~~)[^\\n]*(?:\\n|$)").replace(`list`,` {0,3}(?:[*+-]|1[.)])[ \\t]+[^ \\t\\n]`).replace(`html`,` {0,3}(?:</?(?:tag)(?: +|\\n|/?>)|<(?:(?:script|pre|style|textarea)(?:[\\s>]|$)|!--)|<\\?|<![A-Za-z]|<!\\[CDATA\\[)`).replace(`tag`,fe).getRegex()},xe={...ve,html:v(`^ *(?:comment(?: *\\n|\\s*$)|<(tag)[\\s\\S]+?</\\1>(?: *\\n{2,}|\\s*$)|<tag(?:"[^"]*"|'[^']*'|\\s[^'"/>\\s]*)*?/?>(?: *\\n{2,}|\\s*$))`).replace(`comment`,pe).replace(/tag/g,`(?!(?:a|em|strong|small|s|cite|q|dfn|abbr|data|time|code|var|samp|kbd|sub|sup|i|b|u|mark|ruby|rt|rp|bdi|bdo|span|br|wbr|ins|del|img)\\b)\\w+(?!:|[^\\w\\s@]*@)\\b`).getRegex(),def:/^ *\[([^\]]+)\]: *<?([^\s>]+)>?(?: +(["(][^\n]+[")]))? *(?:\n+|$)/,heading:/^(#{1,6})(.*)(?:\n+|$)/,fences:g,lheading:/^(.+?)\n {0,3}(=+|-+) *(?:\n+|$)/,paragraph:v(se).replace(`hr`,te).replace(`heading`,` *#{1,6} *[^
]`).replace(`lheading`,ae).replace(`|table`,``).replace(`blockquote`,` {0,3}>`).replace(`|fences`,``).replace(`|list`,``).replace(`|html`,``).replace(`|tag`,``).getRegex()},Se=/^\\([!"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~])/,Ce=/^(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/,we=/^( {2,}|\\)\n(?!\s*$)[ \t]*/,Te=/^(`+|[^`])(?:(?= {2,}\n)|[\s\S]*?(?:(?=[\\<!\[`*_]|\b_|$)|[^ ](?= {2,}\n)))/,Ee=/[\p{P}\p{S}]/u,De=/[\s\p{P}\p{S}]/u,Oe=/[^\s\p{P}\p{S}]/u,ke=v(/^((?![*_])punctSpace)/,`u`).replace(/punctSpace/g,De).getRegex(),Ae=/[\p{Pi}\p{Ps}"']/u,je=/(?!~)[\p{P}\p{S}]/u,Me=/(?!~)[\s\p{P}\p{S}]/u,Ne=/(?:[^\s\p{P}\p{S}]|~)/u,Pe=v(/link|precode-code|html/,`g`).replace(`link`,/\[(?:[^\[\]`]|(?<a>`+)[^`]+\k<a>(?!`))*?\]\((?:\\[\s\S]|[^\\\(\)]|\((?:\\[\s\S]|[^\\\(\)])*\))*\)/).replace(`precode-`,y?"(?<!`)()":"(^^|[^`])").replace(`code`,/(?<b>`+)[^`]+\k<b>(?!`)/).replace(`html`,/<(?! )[^<>]*?>/).getRegex(),Fe=/^(?:\*+(?:((?!\*)punct)|([^\s*]))?)|^_+(?:((?!_)punct)|([^\s_]))?/,Ie=v(Fe,`u`).replace(/punct/g,Ee).getRegex(),Le=v(Fe,`u`).replace(/punct/g,je).getRegex(),Re=v(/^(?:\*+(?:((?!\*)(?!openQuote)punct)|([^\s*]))?)|^_+(?:((?!_)(?!openQuote)punct)|([^\s_]))?/,`u`).replace(/openQuote/g,Ae).replace(/punct/g,Ee).getRegex(),ze=`^[^_*]*?__[^_*]*?\\*[^_*]*?(?=__)|[^*]+(?=[^*])|(?!\\*)punct(\\*+)(?=[\\s]|$)|notPunctSpace(\\*+)(?!\\*)(?=punctSpace|$)|(?!\\*)punctSpace(\\*+)(?=notPunctSpace)|[\\s](\\*+)(?!\\*)(?=punct)|(?!\\*)punct(\\*+)(?!\\*)(?=punct)|notPunctSpace(\\*+)(?=notPunctSpace)`,Be=v(ze,`gu`).replace(/notPunctSpace/g,Oe).replace(/punctSpace/g,De).replace(/punct/g,Ee).getRegex(),Ve=v(ze,`gu`).replace(/notPunctSpace/g,Ne).replace(/punctSpace/g,Me).replace(/punct/g,je).getRegex(),He=v(`^[^_*]*?__[^_*]*?\\*[^_*]*?(?=__)|[^*]+(?=[^*])|(?!\\*)punct(\\*+)(?=[\\s]|$)|notPunctSpace(\\*+)(?!\\*)(?=punctSpace|$)|(?!\\*)[\\s](\\*+)(?=notPunctSpace)|[\\s](\\*+)(?!\\*)(?=punct)|(?!\\*)punct(\\*+)(?!\\*)(?=punct)|(?:(?!\\*)punct|notPunctSpace)(\\*+)(?!\\*)(?=notPunctSpace)`,`gu`).replace(/notPunctSpace/g,Oe).replace(/punctSpace/g,De).replace(/punct/g,Ee).getRegex(),Ue=v(`^[^_*]*?\\*\\*[^_*]*?_[^_*]*?(?=\\*\\*)|[^_]+(?=[^_])|(?!_)punct(_+)(?=[\\s]|$)|notPunctSpace(_+)(?!_)(?=punctSpace|$)|(?!_)punctSpace(_+)(?=notPunctSpace)|[\\s](_+)(?!_)(?=punct)|(?!_)punct(_+)(?!_)(?=punct)`,`gu`).replace(/notPunctSpace/g,Oe).replace(/punctSpace/g,De).replace(/punct/g,Ee).getRegex(),We=v(`^[^_*]*?\\*\\*[^_*]*?_[^_*]*?(?=\\*\\*)|[^_]+(?=[^_])|(?!_)punct(_+)(?=[\\s]|$)|notPunctSpace(_+)(?!_)(?=punctSpace|$)|(?!_)[\\s](_+)(?=notPunctSpace)|[\\s](_+)(?!_)(?=punct)|(?!_)punct(_+)(?!_)(?=punct)|(?:(?!_)punct|notPunctSpace)(_+)(?!_)(?=notPunctSpace)`,`gu`).replace(/notPunctSpace/g,Oe).replace(/punctSpace/g,De).replace(/punct/g,Ee).getRegex(),Ge=v(/^~~?(?:((?!~)punct)|[^\s~])/,`u`).replace(/punct/g,Ee).getRegex(),Ke=v(`^[^~]+(?=[^~])|(?!~)punct(~~?)(?=[\\s]|$)|notPunctSpace(~~?)(?!~)(?=punctSpace|$)|(?!~)punctSpace(~~?)(?=notPunctSpace)|[\\s](~~?)(?!~)(?=punct)|(?!~)punct(~~?)(?!~)(?=punct)|notPunctSpace(~~?)(?=notPunctSpace)`,`gu`).replace(/notPunctSpace/g,Oe).replace(/punctSpace/g,De).replace(/punct/g,Ee).getRegex(),qe=v(/\\(punct)/,`gu`).replace(/punct/g,Ee).getRegex(),Je=v(/(`+)(?:[^`]|[^`][\s\S]*?[^`])\1(?!`)|`+|\\(punct)/,`gu`).replace(/punct/g,Ee).getRegex(),Ye=v(/^<(scheme:[^\s\x00-\x1f<>]*|email)>/).replace(`scheme`,/[a-zA-Z][a-zA-Z0-9+.-]{1,31}/).replace(`email`,/[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+(@)[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+(?![-_])/).getRegex(),Xe=v(pe).replace(`(?:-->|$)`,`-->`).getRegex(),Ze=v(`^comment|^</[a-zA-Z][a-zA-Z0-9-]*\\s*>|^<[a-zA-Z][a-zA-Z0-9-]*(?:attribute)*?\\s*/?>|^<\\?[\\s\\S]*?\\?>|^<![a-zA-Z]+\\s[\\s\\S]*?>|^<!\\[CDATA\\[[\\s\\S]*?\\]\\]>`).replace(`comment`,Xe).replace(`attribute`,/\s+[a-zA-Z:_][\w.:-]*(?:\s*=\s*"[^"]*"|\s*=\s*'[^']*'|\s*=\s*[^\s"'=<>`]+)?/).getRegex(),Qe=/\[(?:\\[\s\S]|[^\[\]\\])*\]/,$e=v(/(?:\[(?:brackets|\\[\s\S]|[^\[\]\\])*\]|\\[\s\S]|`+(?!`)[^`]*?`+(?!`)|``+(?=\])|[^\[\]\\`])*?/).replace(`brackets`,Qe).getRegex(),et=v(/^!?\[(label)\]\([ \t\n]*(href)(?:(?:[ \t]+(?:\n[ \t]*)?|\n[ \t]*)(title))?[ \t\n]*\)/).replace(`label`,$e).replace(`href`,/<(?:\\.|[^\n<>\\])+>|[^ \t\n\x00-\x1f]+|(?=\))/).replace(`title`,/"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|\((?:\\[\s\S]|[^)\\])*\)/).getRegex(),tt=v(/^!?\[(label)\]\[(ref)\]/).replace(`label`,$e).replace(`ref`,le).getRegex(),nt=v(/^!?\[(ref)\](?:\[\])?/).replace(`ref`,le).getRegex(),rt=/(?!\s*\])(?:\\[\s\S]|[^\[\]\\]){1,999}/,it=v(/(?:[^\[\]\\`]*(?:\[(?:brackets|\\[\s\S]|[^\[\]\\])*\]|\\[\s\S]|`+(?!`)[^`]*?`+(?!`)|``+(?=\]))){0,999}?[^\[\]\\`]*?/).replace(`brackets`,Qe).getRegex(),at=v(`reflink|nolink(?!\\()`,`g`).replace(`reflink`,v(/^!?\[(label)\]\[(ref)\]/).replace(`label`,it).replace(`ref`,rt).getRegex()).replace(`nolink`,v(/^!?\[(ref)\](?:\[\])?/).replace(`ref`,rt).getRegex()).getRegex(),ot=/[hH][tT][tT][pP][sS]?|[fF][tT][pP]/,st=v(/(?:mailto:email|xmpp:email(?:\/[A-Za-z0-9@.]+)?)/).replace(/email/g,/[A-Za-z0-9._+-]+@[a-zA-Z0-9-_]+(?:\.[a-zA-Z0-9-_]*[a-zA-Z0-9])+(?![\w-])/).getRegex(),ct={_backpedal:g,anyPunctuation:qe,anyPunctuationOutsideCode:Je,autolink:Ye,blockSkip:Pe,br:we,code:Ce,del:g,delLDelim:g,delRDelim:g,emStrongLDelim:Ie,emStrongRDelimAst:Be,emStrongRDelimUnd:Ue,escape:Se,link:et,nolink:nt,punctuation:ke,reflink:tt,reflinkSearch:at,tag:Ze,text:Te,url:g},lt={...ct,emStrongLDelim:Re,emStrongRDelimAst:He,emStrongRDelimUnd:We,link:v(/^!?\[(label)\]\((.*?)\)/).replace(`label`,$e).getRegex(),reflink:v(/^!?\[(label)\]\s*\[([^\]]*)\]/).replace(`label`,$e).getRegex()},ut={...ct,emStrongRDelimAst:Ve,emStrongLDelim:Le,delLDelim:Ge,delRDelim:Ke,url:v(/^emailProtocol|^((?:protocol):\/\/|www\.)(?:[a-zA-Z0-9\-]+\.?)+[^\s<]*|^email/).replace(`emailProtocol`,st).replace(`protocol`,ot).replace(`email`,/[A-Za-z0-9._+-]+(@)[a-zA-Z0-9-_]+(?:\.[a-zA-Z0-9-_]*[a-zA-Z0-9])+(?![\w-])/).getRegex(),_backpedal:/(?:[^?!.,:;*_'"~()&]+|\([^)]*\)|&(?![a-zA-Z0-9]+;$)|[?!.,:;*_'"~)]+(?!$))+/,del:/^(~~?)(?=[^\s~])((?:\\[\s\S]|[^\\])*?(?:\\[\s\S]|[^\s~\\]))\1(?=[^~]|$)/,text:v(/^(?:[^a-zA-Z0-9](?=emailProtocol)|(`+|~+|[^`~])(?:(?=[`~])|(?= {2,}\n)|(?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@)|[\s\S]*?(?:(?=[\\<!\[`*~_]|\b_|protocol:\/\/|wwwStart|$)|[^ ](?= {2,}\n)|[^a-zA-Z0-9](?=emailProtocol)|[^a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-](?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@))))/).replace(`protocol`,ot).replace(/emailProtocol/g,/(?:mailto|xmpp):/).replace(`wwwStart`,y?`(?<![^\\s*_~(])www\\.`:`www\\.`).getRegex()},dt={...ut,br:v(we).replace(`{2,}`,`*`).getRegex(),text:v(ut.text).replace(`\\b_`,`\\b_| {2,}\\n`).replace(/\{2,\}/g,`*`).getRegex()},ft={normal:ve,gfm:be,pedantic:xe},pt={normal:ct,gfm:ut,breaks:dt,pedantic:lt},mt={"&":`&amp;`,"<":`&lt;`,">":`&gt;`,'"':`&quot;`,"'":`&#39;`},ht=e=>mt[e];function gt(e,t){if(t){if(b.escapeTest.test(e))return e.replace(b.escapeReplace,ht)}else if(b.escapeTestNoEncode.test(e))return e.replace(b.escapeReplaceNoEncode,ht);return e}function _t(e){return b.numericCharacterReference.test(e)?e.replace(b.numericCharacterReferenceOrAmpersand,(e,t,n)=>{if(t===void 0&&n===void 0)return`&amp;`;let r=t===void 0?Number.parseInt(n,16):Number.parseInt(t,10);return r===0||r>1114111||r>=55296&&r<=57343?`�`:r===38?`&amp;`:String.fromCodePoint(r)}):e}function vt(e){try{e=encodeURI(e).replace(b.percentDecode,`%`)}catch{return null}return e}function yt(e,t){let n=e.replace(b.findPipe,(e,t,n)=>{let r=!1,i=t;for(;--i>=0&&n[i]===`\\`;)r=!r;return r?`|`:` |`}).split(b.splitPipe),r=0;if(n[0].trim()||n.shift(),n.length>0&&!n.at(-1)?.trim()&&n.pop(),t){if(n.length>t)n.splice(t);else for(;n.length<t;)n.push(``)}for(;r<n.length;r++)n[r]=n[r].trim().replace(b.slashPipe,`|`);return n}function bt(e,t,n){let r=e.length;if(r===0)return``;let i=0;for(;i<r;){let a=e.charAt(r-i-1);if(a===t&&!n)i++;else if(a!==t&&n)i++;else break}return e.slice(0,r-i)}function xt(e){let t=e.split(`
`),n=t.length-1;for(;n>=0&&b.blankLine.test(t[n]);)n--;return t.length-n<=2?e:t.slice(0,n+1).join(`
`)}function St(e){return e.trim().replace(b.multipleSpaceGlobal,` `).toLowerCase().toUpperCase().toLowerCase()}function Ct(e,t){if(e.indexOf(t[0])===-1&&e.indexOf(t[1])===-1)return-1;let n=0;for(let r=0;r<e.length;r++)if(e[r]===`\\`)r++;else if(e[r]===t[0])n++;else if(e[r]===t[1]&&(n--,n<0))return r;return n>0?-2:-1}var wt=new WeakMap;function Tt(e){let t={"*":-1,_:-1},n=-1,r=e.length;for(let i=0;i<r;i++){let a=e[i];if(a!==`*`&&a!==`_`&&a!==`~`)continue;let o=i===0?`
`:e[i-1],s=i+1;for(;s<r&&e[s]===a;)s++;o!==` `&&o!==`	`&&o!==`
`&&o!==`\r`&&o!==`\f`&&(a===`~`?n=i:t[a]=i),i=s-1}return{maskedSrc:e,lastPossibleEmStrongCloserIndex:t,lastPossibleDelCloserIndex:n}}function Et(e,t){let n=Tt(t),r=wt.get(e);r?r.push(n):wt.set(e,[n])}function Dt(e){let t=wt.get(e);t&&(t.pop(),t.length===0&&wt.delete(e))}function Ot(e,t,n){let r=wt.get(e)?.at(-1);return r&&r.maskedSrc===t?r.lastPossibleEmStrongCloserIndex[n]:Tt(t).lastPossibleEmStrongCloserIndex[n]}function kt(e,t){let n=wt.get(e)?.at(-1);return n&&n.maskedSrc===t?n.lastPossibleDelCloserIndex:Tt(t).lastPossibleDelCloserIndex}function At(e,t=0){let n=t,r=``;for(let t of e)if(t===`	`){let e=4-n%4;r+=` `.repeat(e),n+=e}else r+=t,n++;return r}function jt(e,t,n,r,i){let a=t.href,o=t.title||null,s=e[1].replace(i.other.outputLinkReplace,`$1`),c=e[0].charAt(0)===`!`,l=r.state.inLink,u=r.state.linkEmitted,d=r.state.inRawBlock;r.state.inLink=!0,r.state.linkEmitted=!1;let f=r.inlineTokens(s),p=r.state.linkEmitted;if(r.state.linkEmitted=u,r.state.inLink=l,!c){if(p){r.state.inRawBlock=d;return}r.state.linkEmitted=!0}return{type:c?`image`:`link`,raw:n,href:a,title:o,text:s,tokens:f}}function Mt(e,t,n){let r=e.match(n.other.indentCodeCompensation);if(r===null)return t;let i=r[1];return t.split(`
`).map(e=>{let t=e.match(n.other.beginningSpace);if(t===null)return e;let[r]=t;return e.slice(Math.min(r.length,i.length))}).join(`
`)}function Nt(e,t,n,r){if(!t.includes(`<`))return!1;for(let i=0;i<t.length;i++){if(t[i]===`\\`){i++;continue}if(t[i]==="`"){let e=r.inline.code.exec(t.slice(i));if(e){i+=e[0].length-1;continue}}if(t[i]!==`<`)continue;let a=e.slice(n+i),o=r.inline.tag.exec(a)||r.inline.autolink.exec(a);if(o){if(o[0].length>t.length-i)return!0;i+=o[0].length-1}}return!1}var Pt=class{options;rules;lexer;constructor(e){this.options=e||m}space(e){let t=this.rules.block.newline.exec(e);if(t&&t[0].length>0)return{type:`space`,raw:t[0]}}code(e){let t=this.rules.block.code.exec(e);if(t){let e=this.options.pedantic?t[0]:xt(t[0]);return{type:`code`,raw:e,codeBlockStyle:`indented`,text:e.replace(this.rules.other.codeRemoveIndent,``)}}}fences(e){let t=this.rules.block.fences.exec(e);if(t){let e=t[0],n=Mt(e,t[3]||``,this.rules);return{type:`code`,raw:e,lang:t[2]?t[2].trim().replace(this.rules.inline.anyPunctuation,`$1`):t[2],text:n}}}heading(e){let t=this.rules.block.heading.exec(e);if(t){let e=t[2].trim();if(this.rules.other.endingHash.test(e)){let t=bt(e,`#`);(this.options.pedantic||!t||this.rules.other.endingSpaceTabChar.test(t))&&(e=t.trim())}return{type:`heading`,raw:bt(t[0],`
`),depth:t[1].length,text:e,tokens:this.lexer.inline(e)}}}hr(e){let t=this.rules.block.hr.exec(e);if(t)return{type:`hr`,raw:bt(t[0],`
`)}}blockquote(e){let t=this.rules.block.blockquote.exec(e);if(t){let e=bt(t[0],`
`).split(`
`),n=``,r=``,i=[];for(;e.length>0;){let t=!1,a=[],o=0;for(;o<e.length;o++)if(this.rules.other.blockquoteStart.test(e[o]))a.push(e[o]),t=!0;else if(!t)a.push(e[o]);else break;e=e.slice(o);let s=a.join(`
`),c=s.replace(this.rules.other.blockquoteMarkerWhitespace,(e,t,n)=>t+At(n,t.length)).replace(this.rules.other.blockquoteSetextReplace,`
    $1`).replace(this.rules.other.blockquoteSetextReplace2,``);n=n?`${n}
${s}`:s,r=r?`${r}
${c}`:c;let l=this.lexer.state.top;if(this.lexer.state.top=!0,this.lexer.blockTokens(c,i,!0),this.lexer.state.top=l,e.length===0)break;let u=i.at(-1);if(u?.type===`code`||u?.type===`heading`||u?.type===`hr`||u?.type===`html`||u?.type===`table`)break;if(u?.type===`blockquote`){let t=u,a=e.join(`
`),o=t.raw+`
`+a.replace(this.rules.other.blockquoteSetextReplace2,``),s=this.blockquote(o);i[i.length-1]=s;let c=o.substring(s.raw.length).replace(/^\n/,``),l=c?c.split(`
`).length:0,d=l?e.slice(0,-l):e;if(d.length>0&&(n=`${n}
${d.join(`
`)}`),r=r.substring(0,r.length-t.text.length)+s.text,e=e.slice(d.length),e.length>0&&this.rules.other.blockquoteStart.test(e[0]))continue;break}if(u?.type===`list`){let t=u,a=t.raw+`
`+e.join(`
`),o=this.list(a);i[i.length-1]=o;let s=o.raw.length>t.raw.length?a.slice(t.raw.length+1,o.raw.length).split(`
`).length:0;if(s>0){let t=e.slice(0,s).join(`
`);n=`${n}
${t}`,r=`${r}
${t}`}e=e.slice(s)}}return{type:`blockquote`,raw:n,tokens:i,text:r}}}list(e){let t=this.rules.block.list.exec(e);if(t){if(!this.options.pedantic&&this.lexer.state.lastToken?.type===`text`&&!this.rules.other.listInterruptsParagraph.test(e))return;let n=e,r=()=>n.length-e.length,i=t[1].trim(),a=i.length>1,o={type:`list`,raw:``,ordered:a,start:a?+i.slice(0,-1):``,loose:!1,items:[]};i=a?`\\d{1,9}\\${i.slice(-1)}`:`\\${i}`,this.options.pedantic&&(i=a?i:`[*+-]`);let s=this.rules.other.listItemRegex(i),c=!1;for(;e;){let i=!1,a=``;if(!(t=s.exec(e))||this.rules.block.hr.test(e))break;let l=r();e=e.substring(t[0].length);let u=t[2].split(`
`,1)[0],d=t[1].length,f=this.options.pedantic?At(u,d):u.replace(this.rules.other.leadingSpaceTab,e=>At(e,d)),p=e.split(`
`,1)[0],m=!f.trim(),h=0;if(this.options.pedantic?(h=2,a=f.trimStart()):m?h=d+1:(h=f.search(this.rules.other.nonSpaceChar),h=h>4?1:h,a=f.slice(h),h+=d),m&&this.rules.other.blankLine.test(p)&&(e=e.substring(p.length+1),i=!0),!i){let t=this.rules.other.nextBulletRegex(h),n=this.rules.other.hrRegex(h),r=this.rules.other.fencesBeginRegex(h),i=this.options.pedantic?this.rules.other.pedanticHeadingBeginRegex(h):this.rules.other.headingBeginRegex(h),o=this.rules.other.htmlBeginRegex(h),s=this.rules.other.blockquoteBeginRegex(h),c=!1;for(;e;){let l=e.split(`
`,1)[0],u;if(p=l,this.options.pedantic?(p=p.replace(this.rules.other.listReplaceNesting,`  `),u=p):u=p.replace(this.rules.other.leadingSpaceTab,e=>At(e)),r.test(p)||i.test(p)||o.test(p)||s.test(p)||t.test(p)||n.test(p))break;if(u.search(this.rules.other.nonSpaceChar)>=h||!p.trim())a+=`
`+u.slice(h),c=!1;else{if(m||f.replace(this.rules.other.tabCharGlobal,`    `).search(this.rules.other.nonSpaceChar)>=4||r.test(f)||i.test(f)||o.test(f)||n.test(f))break;if(!this.options.pedantic&&!c){let e=f.replace(this.rules.other.nestedContainerMarkers,``);if(this.rules.block.fences.test(e)||this.rules.block.heading.test(e)||this.rules.block.hr.test(e))break}let e=!this.options.pedantic&&/^ {0,3}(?:=+|-+) *$/.test(p)&&this.rules.block.lheading.test(`${f}
${p}`)?`    ${u.replace(/^ {0,3}/,``)}`:p;a+=`
`+e,c=!0}m=!p.trim(),e=e.substring(l.length+1),f=u.slice(h)}}let g=n.slice(l,r());o.loose||(c?o.loose=!0:this.rules.other.doubleBlankLine.test(g)&&(c=!0)),o.items.push({type:`list_item`,raw:g,task:!!this.options.gfm&&this.rules.other.listIsTask.test(a),loose:!1,text:a,tokens:[]})}let l=o.items.at(-1);if(l)l.raw=l.raw.trimEnd(),l.text=l.text.trimEnd();else return;o.raw=n.slice(0,r()).trimEnd();for(let e of o.items)if(this.lexer.state.top=!1,e.tokens=this.lexer.blockTokens(e.text,[]),!o.loose){let t=e.tokens.filter(e=>e.type===`space`);o.loose=t.length>0&&t.some(e=>this.rules.other.anyLine.test(e.raw))}for(let e of o.items){let t=e.tokens[0];if(e.task&&(t?.type===`text`||t?.type===`paragraph`)){e.text=e.text.replace(this.rules.other.listReplaceTask,``),t.raw=t.raw.replace(this.rules.other.listReplaceTask,``),t.text=t.text.replace(this.rules.other.listReplaceTask,``);for(let e=this.lexer.inlineQueue.length-1;e>=0;e--)if(this.rules.other.listIsTask.test(this.lexer.inlineQueue[e].src)){this.lexer.inlineQueue[e].src=this.lexer.inlineQueue[e].src.replace(this.rules.other.listReplaceTask,``);break}let n=this.rules.other.listTaskCheckbox.exec(e.raw);if(n){let t={type:`checkbox`,raw:n[0]+` `,checked:n[0]!==`[ ]`};e.checked=t.checked,o.loose?e.tokens[0]&&[`paragraph`,`text`].includes(e.tokens[0].type)&&`tokens`in e.tokens[0]&&e.tokens[0].tokens?(e.tokens[0].raw=t.raw+e.tokens[0].raw,e.tokens[0].text=t.raw+e.tokens[0].text,e.tokens[0].tokens.unshift(t)):e.tokens.unshift({type:`paragraph`,raw:t.raw,text:t.raw,tokens:[t]}):e.tokens.unshift(t)}}else e.task&&=!1}if(o.loose)for(let e of o.items){e.loose=!0;for(let t of e.tokens)t.type===`text`&&(t.type=`paragraph`)}return o}}html(e){let t=this.rules.block.html.exec(e);if(t){let e=xt(t[0]);return{type:`html`,block:!0,raw:e,pre:t[1]===`pre`||t[1]===`script`||t[1]===`style`,text:e}}}def(e){let t=this.rules.block.def.exec(e);if(t){if(!this.rules.other.startAngleBracket.test(t[2])&&Ct(t[2],`()`)!==-1)return;let e=St(t[1]),n=t[2]?t[2].replace(this.rules.other.hrefBrackets,`$1`).replace(this.rules.inline.anyPunctuation,`$1`):``,r=t[3]?t[3].substring(1,t[3].length-1).replace(this.rules.inline.anyPunctuation,`$1`):t[3];return{type:`def`,tag:e,raw:bt(t[0],`
`),href:n,title:r}}}table(e){let t=this.rules.block.table.exec(e);if(!t||!this.rules.other.tableDelimiter.test(t[2]))return;let n=yt(t[1]),r=t[2].replace(this.rules.other.tableAlignChars,``).split(`|`),i=t[3]?.trim()?t[3].replace(this.rules.other.tableRowBlankLine,``).split(`
`):[],a={type:`table`,raw:bt(t[0],`
`),header:[],align:[],rows:[]};if(n.length===r.length){for(let e of r)this.rules.other.tableAlignRight.test(e)?a.align.push(`right`):this.rules.other.tableAlignCenter.test(e)?a.align.push(`center`):this.rules.other.tableAlignLeft.test(e)?a.align.push(`left`):a.align.push(null);for(let e=0;e<n.length;e++)a.header.push({text:n[e],tokens:this.lexer.inline(n[e]),header:!0,align:a.align[e]});for(let e of i)a.rows.push(yt(e,a.header.length).map((e,t)=>({text:e,tokens:this.lexer.inline(e),header:!1,align:a.align[t]})));return a}}lheading(e){let t=this.rules.block.lheading.exec(e);if(t){let e=t[1].trim();return{type:`heading`,raw:bt(t[0],`
`),depth:t[2].charAt(0)===`=`?1:2,text:e,tokens:this.lexer.inline(e)}}}paragraph(e){let t=this.rules.block.paragraph.exec(e);if(t){let e=t[1].charAt(t[1].length-1)===`
`?t[1].slice(0,-1):t[1];return{type:`paragraph`,raw:t[0],text:e,tokens:this.lexer.inline(e)}}}text(e){let t=this.rules.block.text.exec(e);if(t)return{type:`text`,raw:t[0],text:t[0],tokens:this.lexer.inline(t[0])}}escape(e){let t=this.rules.inline.escape.exec(e);if(t)return{type:`escape`,raw:t[0],text:t[1]}}tag(e){let t=this.rules.inline.tag.exec(e);if(t)return!this.lexer.state.inLink&&this.rules.other.startATag.test(t[0])?this.lexer.state.inLink=!0:this.lexer.state.inLink&&this.rules.other.endATag.test(t[0])&&(this.lexer.state.inLink=!1),!this.lexer.state.inRawBlock&&this.rules.other.startPreScriptTag.test(t[0])?this.lexer.state.inRawBlock=!0:this.lexer.state.inRawBlock&&this.rules.other.endPreScriptTag.test(t[0])&&(this.lexer.state.inRawBlock=!1),{type:`html`,raw:t[0],inLink:this.lexer.state.inLink,inRawBlock:this.lexer.state.inRawBlock,block:!1,text:t[0]}}link(e){if(this.lexer.state.linkParenPossible===!1)return;let t=this.rules.inline.link.exec(e);if(t){let n=t[0].charAt(0)===`!`?2:1;if(!this.options.pedantic&&Nt(e,t[1],n,this.rules))return;let r=t[2].trim();if(!this.options.pedantic&&this.rules.other.startAngleBracket.test(r)){if(!this.rules.other.endAngleBracket.test(r))return;let e=bt(r.slice(0,-1),`\\`);if((r.length-e.length)%2==0)return}else{let e=Ct(t[2],`()`);if(e===-2)return;if(e>-1){let n=(t[0].indexOf(`!`)===0?5:4)+t[1].length+e;t[2]=t[2].substring(0,e),t[0]=t[0].substring(0,n).trim(),t[3]=``}}let i=bt(t[0].slice(0,-1),`\\`);if((t[0].length-i.length)%2==0)return;let a=t[2],o=``;if(this.options.pedantic){let e=this.rules.other.pedanticHrefTitle.exec(a);e&&(a=e[1],o=e[3])}else o=t[3]?t[3].slice(1,-1):``;return a=a.trim(),this.rules.other.startAngleBracket.test(a)&&(a=this.options.pedantic&&!this.rules.other.endAngleBracket.test(r)?a.slice(1):a.slice(1,-1)),jt(t,{href:a&&a.replace(this.rules.inline.anyPunctuation,`$1`),title:o&&o.replace(this.rules.inline.anyPunctuation,`$1`)},t[0],this.lexer,this.rules)}}reflink(e,t){let n;if((n=this.rules.inline.reflink.exec(e))||(n=this.rules.inline.nolink.exec(e))){let r=n[0].charAt(0)===`!`?2:1;if(!this.options.pedantic&&Nt(e,n[1],r,this.rules))return;let i=t[St(n[2]||n[1])];if(!i){let e=n[0].charAt(0);return{type:`text`,raw:e,text:e}}return jt(n,i,n[0],this.lexer,this.rules)}}emStrong(e,t,n=``){let r=this.rules.inline.emStrongLDelim.exec(e);if(!r||!r[1]&&!r[2]&&!r[3]&&!r[4])return;let i=r[0][0],a=n===i,o=t.length-e.length,s=o;for(;!this.options.pedantic&&s>0&&t[s-1]===i;)s--;let c=[...t.slice(Math.max(0,s-2),s)].at(-1)??``,l=c===`*`||c===`_`||!!this.rules.inline.punctuation.exec(c);s<o&&(n=c);let u=s<o?l:n===`*`||n===`_`||!!this.rules.inline.punctuation.exec(n);if(r[4]&&n.match(this.rules.other.unicodeAlphaNumeric))return;let d=r[1]||r[3]||``;if(!d||!n||u){let n=[...r[0]].length-1,u,f,p=n,m=0,h=o-s+n,g=!this.options.pedantic&&!!c.trim()&&(!!d||i===`*`&&!l);if(i!==`*`&&i!==`_`)return;let _=i===`*`?this.rules.inline.emStrongRDelimAst:this.rules.inline.emStrongRDelimUnd,v=Ot(this,t,i),y=t.length-e.length+n;if(v<y)return;t=t.slice(-1*e.length+n);let b=v-y;for(_.lastIndex=0;(r=_.exec(t))!==null&&!(r.index>b);){if(u=r[1]||r[2]||r[3]||r[4]||r[5]||r[6],!u)continue;if(f=[...u].length,r[3]||r[4]){p+=f;continue}if(r[5]||r[6]||g){if(a&&(r[5]||r[6]))break;if(h%3&&!((h+f)%3)){m+=f;continue}}if(p-=f,p>0)continue;f=Math.min(f,f+p+m);let t=[...r[0]][0].length,i=e.slice(0,n+r.index+t+f);if(Math.min(n,f)%2){let e=i.slice(1,-1);return{type:`em`,raw:i,text:e,tokens:this.lexer.inlineTokens(e)}}let o=i.slice(2,-2);return{type:`strong`,raw:i,text:o,tokens:this.lexer.inlineTokens(o)}}}}codespan(e){let t=this.rules.inline.code.exec(e);if(t){let e=t[2].replace(this.rules.other.newLineCharGlobal,` `),n=this.rules.other.nonSpaceChar.test(e),r=this.rules.other.startingSpaceChar.test(e)&&this.rules.other.endingSpaceChar.test(e);return n&&r&&(e=e.substring(1,e.length-1)),{type:`codespan`,raw:t[0],text:e}}}br(e){let t=this.rules.inline.br.exec(e);if(t)return{type:`br`,raw:t[0]}}del(e,t,n=``){let r=this.rules.inline.delLDelim.exec(e);if(r&&(!r[1]||!n||this.rules.inline.punctuation.exec(n))){let n=[...r[0]].length-1,i,a,o=n,s=this.rules.inline.delRDelim,c=kt(this,t),l=t.length-e.length+n;if(c<l)return;t=t.slice(-1*e.length+n);let u=c-l;for(s.lastIndex=0;(r=s.exec(t))!==null&&!(r.index>u);){if(i=r[1]||r[2]||r[3]||r[4]||r[5]||r[6],!i||(a=[...i].length,a!==n))continue;if(r[3]||r[4]){o+=a;continue}if(o-=a,o>0)continue;a=Math.min(a,a+o);let t=[...r[0]][0].length,s=e.slice(0,n+r.index+t+a),c=s.slice(n,-n);return{type:`del`,raw:s,text:c,tokens:this.lexer.inlineTokens(c)}}}}autolink(e){let t=this.rules.inline.autolink.exec(e);if(t){let e,n;return t[2]===`@`?(e=t[1],n=`mailto:`+e):(e=t[1],n=e),{type:`link`,raw:t[0],text:e,href:n,autolink:!0,tokens:[{type:`text`,raw:e,text:e}]}}}url(e){let t;if(t=this.rules.inline.url.exec(e)){let e,n;if(t[2]===`@`)e=t[0],n=`mailto:`+e;else{let r;do r=t[0],t[0]=this.rules.inline._backpedal.exec(t[0])?.[0]??``;while(r!==t[0]);e=t[0],n=t[1]===`www.`?`http://`+t[0]:t[0]}return{type:`link`,raw:t[0],text:e,href:n,autolink:!0,tokens:[{type:`text`,raw:e,text:e}]}}}inlineText(e){let t=this.rules.inline.text.exec(e);if(t){let e=this.lexer.state.inRawBlock;return{type:`text`,raw:t[0],text:e?t[0]:_t(t[0]),escaped:e}}}},Ft=class e{tokens;options;state;inlineQueue;tokenizer;constructor(e){this.tokens=[],this.tokens.links=Object.create(null),this.options=e||m,this.options.tokenizer=this.options.tokenizer||new Pt,this.tokenizer=this.options.tokenizer,this.tokenizer.options=this.options,this.tokenizer.lexer=this,this.inlineQueue=[],this.state={inLink:!1,inRawBlock:!1,linkEmitted:!1,linkParenPossible:!0,top:!0};let t={other:b,block:ft.normal,inline:pt.normal};this.options.pedantic?(t.block=ft.pedantic,t.inline=pt.pedantic):this.options.gfm&&(t.block=ft.gfm,t.inline=this.options.breaks?pt.breaks:pt.gfm),this.tokenizer.rules=t}static get rules(){return{block:ft,inline:pt}}static lex(t,n){return new e(n).lex(t)}static lexInline(t,n){return new e(n).inlineTokens(t)}lex(e){e=e.replace(b.carriageReturn,`
`),this.blockTokens(e,this.tokens);for(let e=0;e<this.inlineQueue.length;e++){let t=this.inlineQueue[e];this.state.inRawBlock=!1,this.inlineTokens(t.src,t.tokens)}return this.inlineQueue=[],this.tokens}blockTokens(e,t=[],n=!1){this.tokenizer.lexer=this;let r=this.state.lastToken;this.options.pedantic&&(e=e.replace(b.tabCharGlobal,`    `).replace(b.spaceLine,``));let i=1/0;for(;e;){if(e.length<i)i=e.length;else{this.infiniteLoopError(e.charCodeAt(0));break}this.state.lastToken=t.at(-1);let r;if(this.options.extensions?.block?.some(n=>(r=n.call({lexer:this},e,t))?(e=e.substring(r.raw.length),t.push(r),!0):!1))continue;if(r=this.tokenizer.space(e)){e=e.substring(r.raw.length);let n=t.at(-1);r.raw.length===1&&n!==void 0?n.raw+=`
`:t.push(r);continue}if(r=this.tokenizer.code(e)){e=e.substring(r.raw.length);let n=t.at(-1);n?.type===`paragraph`||n?.type===`text`?(n.raw+=(n.raw.endsWith(`
`)?``:`
`)+r.raw,n.text+=`
`+r.text,this.inlineQueue.at(-1).src=n.text):t.push(r);continue}if((r=this.tokenizer.fences(e))||(r=this.tokenizer.heading(e))||(r=this.tokenizer.hr(e))||(r=this.tokenizer.blockquote(e))||(r=this.tokenizer.list(e))||(r=this.tokenizer.html(e))){e=e.substring(r.raw.length),t.push(r);continue}if(r=this.tokenizer.def(e)){e=e.substring(r.raw.length);let n=t.at(-1);n?.type===`paragraph`||n?.type===`text`?(n.raw+=(n.raw.endsWith(`
`)?``:`
`)+r.raw,n.text+=`
`+r.raw,this.inlineQueue.at(-1).src=n.text):(this.tokens.links[r.tag]||(this.tokens.links[r.tag]={href:r.href,title:r.title}),t.push(r));continue}if((r=this.tokenizer.table(e))||(r=this.tokenizer.lheading(e))){e=e.substring(r.raw.length),t.push(r);continue}let a=e;if(this.options.extensions?.startBlock){let t=1/0,n=e.slice(1),r;this.options.extensions.startBlock.forEach(e=>{r=e.call({lexer:this},n),typeof r==`number`&&r>=0&&(t=Math.min(t,r))}),t<1/0&&t>=0&&(a=e.substring(0,t+1))}if(this.state.top&&(r=this.tokenizer.paragraph(a))){let i=t.at(-1);n&&i?.type===`paragraph`?(i.raw+=(i.raw.endsWith(`
`)?``:`
`)+r.raw,i.text+=`
`+r.text,this.inlineQueue.pop(),this.inlineQueue.at(-1).src=i.text):t.push(r),n=a.length!==e.length,e=e.substring(r.raw.length)}else if(r=this.tokenizer.text(e)){e=e.substring(r.raw.length);let n=t.at(-1);n?.type===`text`?(n.raw+=(n.raw.endsWith(`
`)?``:`
`)+r.raw,n.text+=`
`+r.text,this.inlineQueue.pop(),this.inlineQueue.at(-1).src=n.text):t.push(r)}else if(e){this.infiniteLoopError(e.charCodeAt(0));break}}return this.state.top=!0,this.state.lastToken=r,t}inline(e,t=[]){return this.inlineQueue.push({src:e,tokens:t}),t}linkInText(e){if(!e.includes(`[`))return!1;let t=this.tokenizer.rules.inline.link;for(let n of e.matchAll(this.tokenizer.rules.inline.blockSkip))if(t.test(n[0])&&e.charAt(n.index-1)!==`!`)return!0;for(let t of e.matchAll(this.tokenizer.rules.inline.reflinkSearch)){let e=t[0],n=e.lastIndexOf(`[`);if(e.charAt(0)!==`!`&&Object.hasOwn(this.tokens.links,St(e.slice(n+1,-1)))&&!(n>1&&this.linkInText(e.slice(1,n-1))))return!0}return!1}inlineTokens(e,t=[]){this.tokenizer.lexer=this;let n=this.state.linkParenPossible;this.state.linkParenPossible=n&&e.includes(`)`);try{return this.#e(e,t)}finally{this.state.linkParenPossible=n}}#e(e,t){let n=e.includes(`*`)||e.includes(`_`)||e.includes(`~`)||this.options.hooks?.emStrongMask||this.tokenizer.emStrong!==Pt.prototype.emStrong||this.tokenizer.del!==Pt.prototype.del?this.#r(e):e;Et(this.tokenizer,n);try{return this.#t(e,n,t)}finally{Dt(this.tokenizer)}}#t(e,t,n){let r=!1,i=``,a=1/0;for(;e;){if(e.length<a)a=e.length;else{this.infiniteLoopError(e.charCodeAt(0));break}r||(i=``),r=!1;let o;if(this.options.extensions?.inline?.some(t=>(o=t.call({lexer:this},e,n))?(e=e.substring(o.raw.length),n.push(o),!0):!1))continue;if((o=this.tokenizer.escape(e))||(o=this.tokenizer.tag(e))||(o=this.tokenizer.link(e))){e=e.substring(o.raw.length),n.push(o);continue}if(o=this.tokenizer.reflink(e,this.tokens.links)){e=e.substring(o.raw.length);let t=n.at(-1);o.type===`text`&&t?.type===`text`?(t.raw+=o.raw,t.text+=o.text):n.push(o);continue}if((o=this.tokenizer.emStrong(e,t,i))||(o=this.tokenizer.codespan(e))||(o=this.tokenizer.br(e))||(o=this.tokenizer.del(e,t,i))||(o=this.tokenizer.autolink(e))||!this.state.inLink&&(o=this.tokenizer.url(e))){e=e.substring(o.raw.length),n.push(o);continue}let s=e;if(this.options.extensions?.startInline){let t=1/0,n=e.slice(1),r;this.options.extensions.startInline.forEach(e=>{r=e.call({lexer:this},n),typeof r==`number`&&r>=0&&(t=Math.min(t,r))}),t<1/0&&t>=0&&(s=e.substring(0,t+1))}if(o=this.tokenizer.inlineText(s)){e=e.substring(o.raw.length),o.raw.slice(-1)!==`_`&&(i=o.raw.slice(-1)),r=!0;let t=n.at(-1);t?.type===`text`?(t.raw+=o.raw,t.text+=o.text):n.push(o)}else if(e){this.infiniteLoopError(e.charCodeAt(0));break}}return n}#n(e){let{blockSkip:t,tag:n,autolink:r}=this.tokenizer.rules.inline,i=``,a=0,o;for(t.lastIndex=0;o=t.exec(e);){let s=o.index+(o[2]?o[2].length:0),c=o.index+o[0].length;if(e.charAt(s)===`<`){let i=e.slice(s),a=n.exec(i)||r.exec(i);if(!a){t.lastIndex=s+1;continue}c=s+a[0].length,t.lastIndex=c}i+=e.slice(a,s)+`[`+`a`.repeat(c-s-2)+`]`,a=c}return i+e.slice(a)}#r(e){let t=e;if(this.tokens.links&&e.includes(`[`)){let e=this.tokenizer.rules.inline.reflinkSearch,n=t=>{let r=t.lastIndexOf(`[`);if(!Object.hasOwn(this.tokens.links,St(t.slice(r+1,-1))))return t;if(r>1&&t.charAt(0)!==`!`){let i=t.slice(1,r-1);if(this.linkInText(i))return`[`+i.replace(e,n)+`][`+`a`.repeat(t.length-r-2)+`]`}return`[`+`a`.repeat(t.length-2)+`]`};t=t.replace(e,n)}return t=t.replace(this.tokenizer.rules.inline.anyPunctuationOutsideCode,(e,t,n)=>n?`+`.repeat(e.length):t?t+e.slice(t.length,-t.length).replace(/`/g,`+`)+t:e),t=this.#n(t),t=this.options.hooks?.emStrongMask?.call({lexer:this},t)??t,t}infiniteLoopError(e){let t=`Infinite loop on byte: `+e;if(this.options.silent)console.error(t);else throw Error(t)}},It=class{options;parser;constructor(e){this.options=e||m}space(e){return``}code({text:e,lang:t,escaped:n}){let r=(t||``).match(b.notSpaceStart)?.[0],i=e?e.replace(b.endingNewline,``)+`
`:``;return r?`<pre><code class="language-`+gt(r)+`">`+(n?i:gt(i,!0))+`</code></pre>
`:`<pre><code>`+(n?i:gt(i,!0))+`</code></pre>
`}blockquote({tokens:e}){return`<blockquote>
${this.parser.parse(e)}</blockquote>
`}html({text:e}){return e}def(e){return``}heading({tokens:e,depth:t}){return`<h${t}>${this.parser.parseInline(e)}</h${t}>
`}hr(e){return`<hr>
`}list(e){let t=e.ordered,n=e.start,r=``;for(let t=0;t<e.items.length;t++){let n=e.items[t];r+=this.listitem(n)}let i=t?`ol`:`ul`,a=t&&n!==1?` start="`+n+`"`:``;return`<`+i+a+`>
`+r+`</`+i+`>
`}listitem(e){return`<li>${this.parser.parse(e.tokens)}</li>
`}checkbox({checked:e}){return`<input `+(e?`checked="" `:``)+`disabled="" type="checkbox"> `}paragraph({tokens:e}){return`<p>${this.parser.parseInline(e)}</p>
`}table(e){let t=``,n=``;for(let t=0;t<e.header.length;t++)n+=this.tablecell(e.header[t]);t+=this.tablerow({text:n});let r=``;for(let t=0;t<e.rows.length;t++){let i=e.rows[t];n=``;for(let e=0;e<i.length;e++)n+=this.tablecell(i[e]);r+=this.tablerow({text:n})}return r&&=`<tbody>${r}</tbody>`,`<table>
<thead>
`+t+`</thead>
`+r+`</table>
`}tablerow({text:e}){return`<tr>
${e}</tr>
`}tablecell(e){let t=this.parser.parseInline(e.tokens),n=e.header?`th`:`td`;return(e.align?`<${n} align="${e.align}">`:`<${n}>`)+t+`</${n}>
`}strong({tokens:e}){return`<strong>${this.parser.parseInline(e)}</strong>`}em({tokens:e}){return`<em>${this.parser.parseInline(e)}</em>`}codespan({text:e}){return`<code>${gt(e,!0)}</code>`}br(e){return`<br>`}del({tokens:e}){return`<del>${this.parser.parseInline(e)}</del>`}link({href:e,title:t,text:n,tokens:r,autolink:i}){let a=i?gt(n,!0):this.parser.parseInline(r),o=vt(e);if(o===null)return a;e=gt(o,i);let s=`<a href="`+e+`"`;return t&&(s+=` title="`+gt(t)+`"`),s+=`>`+a+`</a>`,s}image({href:e,title:t,text:n,tokens:r}){r&&(n=this.parser.parseInline(r,this.parser.textRenderer));let i=vt(e);if(i===null)return gt(n);e=i;let a=`<img src="${gt(e)}" alt="${gt(n)}"`;return t&&(a+=` title="${gt(t)}"`),a+=`>`,a}text(e){return`tokens`in e&&e.tokens?this.parser.parseInline(e.tokens):`escaped`in e&&e.escaped?e.text:gt(e.text)}},Lt=class{parser;strong({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}em({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}codespan({text:e}){return e}del({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}html({text:e}){return e}text({text:e}){return e}link({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}image({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}br(){return`
`}checkbox({raw:e}){return e}},Rt=class e{options;renderer;textRenderer;constructor(e){this.options=e||m,this.options.renderer=this.options.renderer||new It,this.renderer=this.options.renderer,this.renderer.options=this.options,this.renderer.parser=this,this.textRenderer=new Lt,this.textRenderer.parser=this}static parse(t,n){return new e(n).parse(t)}static parseInline(t,n){return new e(n).parseInline(t)}parse(e){this.renderer.parser=this;let t=``;for(let n=0;n<e.length;n++){let r=e[n];if(this.options.extensions?.renderers?.[r.type]){let e=r,n=this.options.extensions.renderers[e.type].call({parser:this},e);if(n!==!1||![`space`,`hr`,`heading`,`code`,`table`,`blockquote`,`list`,`checkbox`,`html`,`def`,`paragraph`,`text`].includes(e.type)){t+=n===!1?``:n??``;continue}}let i=r;switch(i.type){case`space`:t+=this.renderer.space(i);break;case`hr`:t+=this.renderer.hr(i);break;case`heading`:t+=this.renderer.heading(i);break;case`code`:t+=this.renderer.code(i);break;case`table`:t+=this.renderer.table(i);break;case`blockquote`:t+=this.renderer.blockquote(i);break;case`list`:t+=this.renderer.list(i);break;case`checkbox`:t+=this.renderer.checkbox(i);break;case`html`:t+=this.renderer.html(i);break;case`def`:t+=this.renderer.def(i);break;case`paragraph`:t+=this.renderer.paragraph(i);break;case`text`:t+=this.renderer.text(i);break;default:{let e=`Token with "`+i.type+`" type was not found.`;if(this.options.silent)return console.error(e),``;throw Error(e)}}}return t}parseInline(e,t=this.renderer){this.renderer.parser=this;let n=``;for(let r=0;r<e.length;r++){let i=e[r];if(this.options.extensions?.renderers?.[i.type]){let e=this.options.extensions.renderers[i.type].call({parser:this},i);if(e!==!1||![`escape`,`html`,`link`,`image`,`checkbox`,`strong`,`em`,`codespan`,`br`,`del`,`text`].includes(i.type)){n+=e===!1?``:e??``;continue}}let a=i;switch(a.type){case`escape`:n+=t.text(a);break;case`html`:n+=t.html(a);break;case`link`:n+=t.link(a);break;case`image`:n+=t.image(a);break;case`checkbox`:n+=t.checkbox(a);break;case`strong`:n+=t.strong(a);break;case`em`:n+=t.em(a);break;case`codespan`:n+=t.codespan(a);break;case`br`:n+=t.br(a);break;case`del`:n+=t.del(a);break;case`text`:n+=t.text(a);break;default:{let e=`Token with "`+a.type+`" type was not found.`;if(this.options.silent)return console.error(e),``;throw Error(e)}}}return n}},zt=class{options;block;constructor(e){this.options=e||m}static passThroughHooks=new Set([`preprocess`,`postprocess`,`processAllTokens`,`emStrongMask`]);static passThroughHooksRespectAsync=new Set([`preprocess`,`postprocess`,`processAllTokens`]);preprocess(e){return e}postprocess(e){return e}processAllTokens(e){return e}emStrongMask(e){return e}provideLexer(e=this.block){return e?Ft.lex:Ft.lexInline}provideParser(e=this.block){return e?Rt.parse:Rt.parseInline}};function Bt(e,t){if(Array.isArray(t))for(let n=0;n<t.length;n++)e.push(t[n]);else e.push(t)}var Vt=new class{defaults=p();options=this.setOptions;parse=this.parseMarkdown(!0);parseInline=this.parseMarkdown(!1);Parser=Rt;Renderer=It;TextRenderer=Lt;Lexer=Ft;Tokenizer=Pt;Hooks=zt;constructor(...e){this.use(...e)}walkTokens(e,t){let n=[];for(let r of e)switch(Bt(n,t.call(this,r)),r.type){case`table`:{let e=r;for(let r of e.header)Bt(n,this.walkTokens(r.tokens,t));for(let r of e.rows)for(let e of r)Bt(n,this.walkTokens(e.tokens,t));break}case`list`:{let e=r;Bt(n,this.walkTokens(e.items,t));break}default:{let e=r;this.defaults.extensions?.childTokens?.[e.type]?this.defaults.extensions.childTokens[e.type].forEach(r=>{let i=e[r].flat(1/0);Bt(n,this.walkTokens(i,t))}):e.tokens&&Bt(n,this.walkTokens(e.tokens,t))}}return n}use(...e){let t=this.defaults.extensions||{renderers:Object.create(null),childTokens:Object.create(null)};return e.forEach(e=>{let n={...e};if(n.async=this.defaults.async||n.async||!1,e.extensions&&(e.extensions.forEach(e=>{if(!e.name)throw Error(`extension name required`);if(`renderer`in e){let n=t.renderers[e.name];n?t.renderers[e.name]=function(...t){let r=e.renderer.apply(this,t);return r===!1&&(r=n.apply(this,t)),r}:t.renderers[e.name]=e.renderer}if(`tokenizer`in e){if(!e.level||e.level!==`block`&&e.level!==`inline`)throw Error(`extension level must be 'block' or 'inline'`);let n=t[e.level];n?n.unshift(e.tokenizer):t[e.level]=[e.tokenizer],e.start&&(e.level===`block`?t.startBlock?t.startBlock.push(e.start):t.startBlock=[e.start]:e.level===`inline`&&(t.startInline?t.startInline.push(e.start):t.startInline=[e.start]))}`childTokens`in e&&e.childTokens&&(t.childTokens[e.name]=e.childTokens)}),n.extensions=t),e.renderer){let t=this.defaults.renderer||new It(this.defaults);for(let n in e.renderer){if(!(n in t))throw Error(`renderer '${n}' does not exist`);if([`options`,`parser`].includes(n))continue;let r=n,i=e.renderer[r],a=t[r];t[r]=(...e)=>{let n=i.apply(t,e);return n===!1&&(n=a.apply(t,e)),n===!1?``:n??``}}n.renderer=t}if(e.tokenizer){let t=this.defaults.tokenizer||new Pt(this.defaults);for(let n in e.tokenizer){if(!(n in t))throw Error(`tokenizer '${n}' does not exist`);if([`options`,`rules`,`lexer`].includes(n))continue;let r=n,i=e.tokenizer[r],a=t[r];t[r]=(...e)=>{let n=i.apply(t,e);return n===!1&&(n=a.apply(t,e)),n}}n.tokenizer=t}if(e.hooks){let t=this.defaults.hooks||new zt;for(let n in e.hooks){if(!(n in t))throw Error(`hook '${n}' does not exist`);if([`options`,`block`].includes(n))continue;let r=n,i=e.hooks[r],a=t[r];t[r]=zt.passThroughHooks.has(n)?e=>{if(t.options.async&&zt.passThroughHooksRespectAsync.has(n))return(async()=>{let n=await i.call(t,e);return a.call(t,n)})();let r=i.call(t,e);return a.call(t,r)}:(...e)=>{if(t.options.async)return(async()=>{let n=await i.apply(t,e);return n===!1&&(n=await a.apply(t,e)),n})();let n=i.apply(t,e);return n===!1&&(n=a.apply(t,e)),n}}n.hooks=t}if(e.walkTokens){let t=this.defaults.walkTokens,r=e.walkTokens;n.walkTokens=function(e){let n=[];return Bt(n,r.call(this,e)),t&&Bt(n,t.call(this,e)),n}}this.defaults={...this.defaults,...n}}),this}setOptions(e){return this.defaults={...this.defaults,...e},this}lexer(e,t){return Ft.lex(e,t??this.defaults)}parser(e,t){return Rt.parse(e,t??this.defaults)}parseMarkdown(e){return(t,n)=>{let r={...n},i={...this.defaults,...r},a=this.onError(!!i.silent,!!i.async);if(this.defaults.async===!0&&r.async===!1)return a(Error(`marked(): The async option was set to true by an extension. Remove async: false from the parse options object to return a Promise.`));if(typeof t>`u`||t===null)return a(Error(`marked(): input parameter is undefined or null`));if(typeof t!=`string`)return a(Error(`marked(): input parameter is of type `+Object.prototype.toString.call(t)+`, string expected`));if(i.hooks&&(i.hooks.options=i,i.hooks.block=e),i.async)return(async()=>{let n=i.hooks?await i.hooks.preprocess(t):t,r=await(i.hooks?await i.hooks.provideLexer(e):e?Ft.lex:Ft.lexInline)(n,i),a=i.hooks?await i.hooks.processAllTokens(r):r;i.walkTokens&&await Promise.all(this.walkTokens(a,i.walkTokens));let o=await(i.hooks?await i.hooks.provideParser(e):e?Rt.parse:Rt.parseInline)(a,i);return i.hooks?await i.hooks.postprocess(o):o})().catch(a);try{i.hooks&&(t=i.hooks.preprocess(t));let n=(i.hooks?i.hooks.provideLexer(e):e?Ft.lex:Ft.lexInline)(t,i);i.hooks&&(n=i.hooks.processAllTokens(n)),i.walkTokens&&this.walkTokens(n,i.walkTokens);let r=(i.hooks?i.hooks.provideParser(e):e?Rt.parse:Rt.parseInline)(n,i);return i.hooks&&(r=i.hooks.postprocess(r)),r}catch(e){return a(e)}}}onError(e,t){return n=>{if(n.message+=`
Please report this to https://github.com/markedjs/marked.`,e){let e=`<p>An error occurred:</p><pre>`+gt(n.message+``,!0)+`</pre>`;return t?Promise.resolve(e):e}if(t)return Promise.reject(n);throw n}}};function C(e,t){return Vt.parse(e,t)}C.options=C.setOptions=function(e){return Vt.setOptions(e),C.defaults=Vt.defaults,h(C.defaults),C},C.getDefaults=p,C.defaults=m;function Ht(...e){return Vt.use(...e),C.defaults=Vt.defaults,h(C.defaults),C}C.use=Ht,C.walkTokens=function(e,t){return Vt.walkTokens(e,t)},C.parseInline=Vt.parseInline,C.Parser=Rt,C.parser=Rt.parse,C.Renderer=It,C.TextRenderer=Lt,C.Lexer=Ft,C.lexer=Ft.lex,C.Tokenizer=Pt,C.Hooks=zt,C.parse=C,C.options,C.setOptions,C.walkTokens,C.parseInline,Rt.parse,Ft.lex;var Ut=[],Wt=[];(()=>{let e=`lc,34,7n,7,7b,19,,,,2,,2,,,20,b,1c,l,g,,2t,7,2,6,2,2,,4,z,,u,r,2j,b,1m,9,9,,o,4,,9,,3,,5,17,3,1n,9,16,o,,x,1i,3,,i,,7,a,2,t,3,1k,,,7,2,2,2,3,9,,a,2,q,,2,3,1k,,,5,4,2,2,3,3,,u,2,3,,b,3,1k,,,8,,3,,3,k,2,m,6,,3,1k,,,7,2,2,2,3,7,3,a,2,u,,1n,5,3,3,,4,9,,14,5,1j,,,7,,3,,4,7,2,b,2,t,3,1k,,,7,,3,,4,7,2,b,2,f,,c,4,1j,2,,7,,3,,4,9,,a,2,t,3,1y,,4,6,,,,8,i,2,1p,,,8,c,8,2q,,,a,b,7,21,2,r,,,,,,4,2,1d,k,,2,5,b,,10,9,,2u,b,,6,n,4,4,3,g,4,d,,,3,6,,f,,jj,3,qa,4,s,3,t,2,u,2,1s,w,9,,19,3,,,39,2,y,,3a,c,4,c,63,5,1l,a,,,,,2,o,2,,1c,1a,2,c,k,5,1b,h,12,9,c,3,u,d,1k,e,1c,k,48,3,,l,4,,6,,2,3,5i,1s,ek,,5f,x,2da,3,3x,,2o,w,fe,6,2x,2,n9w,4,,a,w,2,28,2,7k,,3,,4,,n,5,4,,2b,2,1e,i,q,i,d,,12,8,p,d,18,4,1b,e,10,,1v,e,c,,8,2,1a,,1f,,,3,2,2,5,2,,,15,5,5,2,6k,8,,2,fn4,,kh,g,g,g,a6,2,gt,,6a,,45,5,1ae,3,,2,5,4,14,3,4,,4l,2,fx,4,1t,5,8t,2,25,6,1y,b,1d,4,3e,3,1h,f,15,,2,2,a,4,19,b,7,,1p,3,10,e,g,2,18,,c,3,1c,e,8,4,,2,2k,c,6,,2,,4d,c,l,4,1j,2,,7,2,2,2,3,9,,a,2,2,7,3,5,1v,9,,,2,,,4,,5,,,e,2,2a,i,n,,29,k,6j,7,2,9,r,2,2a,h,2y,d,2t,3,2,a,74,f,6t,6,,2,2,4,,,,2,3x,7,2,7,3,,s,a,14,7,,4,8,,9,b,1a,g,5i,8,5j,8,,8,2a,m,,e,3e,6,3,,,2,,7,,,1u,5,,2,,5,9n,4,9,2,,,1c,7,3,5,n,,44l,,6,f,8ug,i,1xc,5,1n,7,t4,,,1j,7,4,29,,b,2,f57,2,3mp,1a,2,n,f2,5,3,6,8,8,2,7,u,4,44,3,1iz,1j,4,1e,8,,e,,m,5,,f,11s,7,,h,2,7,,2,,5,2s,,4g,7,af,,1p,4,e4,4,72,2,6r,,2,,7,2,5,,d6,7,31,7,240,5`.split(`,`).map(e=>e?parseInt(e,36):1);for(let t=0,n=0;t<e.length;t++)(t%2?Wt:Ut).push(n+=e[t])})();function Gt(e){if(e<768)return!1;for(let t=0,n=Ut.length;;){let r=t+n>>1;if(e<Ut[r])n=r;else if(e>=Wt[r])t=r+1;else return!0;if(t==n)return!1}}function Kt(e){return e>=127462&&e<=127487}var qt=8205;function Jt(e,t,n=!0,r=!0){return(n?Yt:Xt)(e,t,r)}function Yt(e,t,n){if(t==e.length)return t;t&&Qt(e.charCodeAt(t))&&$t(e.charCodeAt(t-1))&&t--;let r=Zt(e,t);for(t+=en(r);t<e.length;){let i=Zt(e,t);if(r==qt||i==qt||n&&Gt(i))t+=en(i),r=i;else if(Kt(i)){let n=0,r=t-2;for(;r>=0&&Kt(Zt(e,r));)n++,r-=2;if(n%2==0)break;t+=2}else break}return t}function Xt(e,t,n){for(;t>1;){let r=Yt(e,t-2,n);if(r<t)return r;t--}return 0}function Zt(e,t){let n=e.charCodeAt(t);if(!$t(n)||t+1==e.length)return n;let r=e.charCodeAt(t+1);return Qt(r)?(n-55296<<10)+(r-56320)+65536:n}function Qt(e){return e>=56320&&e<57344}function $t(e){return e>=55296&&e<56320}function en(e){return e<65536?1:2}var w=class e{lineAt(e){if(e<0||e>this.length)throw RangeError(`Invalid position ${e} in document of length ${this.length}`);return this.lineInner(e,!1,1,0)}line(e){if(e<1||e>this.lines)throw RangeError(`Invalid line number ${e} in ${this.lines}-line document`);return this.lineInner(e,!0,1,0)}replace(e,t,n){[e,t]=dn(this,e,t);let r=[];return this.decompose(0,e,r,2),n.length&&n.decompose(0,n.length,r,3),this.decompose(t,this.length,r,1),nn.from(r,this.length-(t-e)+n.length)}append(e){return this.replace(this.length,this.length,e)}slice(e,t=this.length){[e,t]=dn(this,e,t);let n=[];return this.decompose(e,t,n,0),nn.from(n,t-e)}eq(e){if(e==this)return!0;if(e.length!=this.length||e.lines!=this.lines)return!1;let t=this.scanIdentical(e,1),n=this.length-this.scanIdentical(e,-1),r=new sn(this),i=new sn(e);for(let e=t,a=t;;){if(r.next(e),i.next(e),e=0,r.lineBreak!=i.lineBreak||r.done!=i.done||r.value!=i.value)return!1;if(a+=r.value.length,r.done||a>=n)return!0}}iter(e=1){return new sn(this,e)}iterRange(e,t=this.length){return new cn(this,e,t)}iterLines(e,t){let n;if(e==null)n=this.iter();else{t??=this.lines+1;let r=this.line(e).from;n=this.iterRange(r,Math.max(r,t==this.lines+1?this.length:t<=1?0:this.line(t-1).to))}return new ln(n)}toString(){return this.sliceString(0)}toJSON(){let e=[];return this.flatten(e),e}constructor(){}static of(t){if(t.length==0)throw RangeError(`A document must have at least one line`);return t.length==1&&!t[0]?e.empty:t.length<=32?new tn(t):nn.from(tn.split(t,[]))}},tn=class e extends w{constructor(e,t=rn(e)){super(),this.text=e,this.length=t}get lines(){return this.text.length}get children(){return null}lineInner(e,t,n,r){for(let i=0;;i++){let a=this.text[i],o=r+a.length;if((t?n:o)>=e)return new un(r,o,n,a);r=o+1,n++}}decompose(t,n,r,i){let a=t<=0&&n>=this.length?this:new e(on(this.text,t,n),Math.min(n,this.length)-Math.max(0,t));if(i&1){let t=r.pop(),n=an(a.text,t.text.slice(),0,a.length);if(n.length<=32)r.push(new e(n,t.length+a.length));else{let t=n.length>>1;r.push(new e(n.slice(0,t)),new e(n.slice(t)))}}else r.push(a)}replace(t,n,r){if(!(r instanceof e))return super.replace(t,n,r);[t,n]=dn(this,t,n);let i=an(this.text,an(r.text,on(this.text,0,t)),n),a=this.length+r.length-(n-t);return i.length<=32?new e(i,a):nn.from(e.split(i,[]),a)}sliceString(e,t=this.length,n=`
`){[e,t]=dn(this,e,t);let r=``;for(let i=0,a=0;i<=t&&a<this.text.length;a++){let o=this.text[a],s=i+o.length;i>e&&a&&(r+=n),e<s&&t>i&&(r+=o.slice(Math.max(0,e-i),t-i)),i=s+1}return r}flatten(e){for(let t of this.text)e.push(t)}scanIdentical(){return 0}static split(t,n){let r=[],i=-1;for(let a of t)r.push(a),i+=a.length+1,r.length==32&&(n.push(new e(r,i)),r=[],i=-1);return i>-1&&n.push(new e(r,i)),n}},nn=class e extends w{constructor(e,t){super(),this.children=e,this.length=t,this.lines=0;for(let t of e)this.lines+=t.lines}lineInner(e,t,n,r){for(let i=0;;i++){let a=this.children[i],o=r+a.length,s=n+a.lines-1;if((t?s:o)>=e)return a.lineInner(e,t,n,r);r=o+1,n=s+1}}decompose(e,t,n,r){for(let i=0,a=0;a<=t&&i<this.children.length;i++){let o=this.children[i],s=a+o.length;if(e<=s&&t>=a){let i=r&(a<=e|(s>=t?2:0));a>=e&&s<=t&&!i?n.push(o):o.decompose(e-a,t-a,n,i)}a=s+1}}replace(t,n,r){if([t,n]=dn(this,t,n),r.lines<this.lines)for(let i=0,a=0;i<this.children.length;i++){let o=this.children[i],s=a+o.length;if(t>=a&&n<=s){let c=o.replace(t-a,n-a,r),l=this.lines-o.lines+c.lines;if(c.lines<l>>4&&c.lines>l>>6){let a=this.children.slice();return a[i]=c,new e(a,this.length-(n-t)+r.length)}return super.replace(a,s,c)}a=s+1}return super.replace(t,n,r)}sliceString(e,t=this.length,n=`
`){[e,t]=dn(this,e,t);let r=``;for(let i=0,a=0;i<this.children.length&&a<=t;i++){let o=this.children[i],s=a+o.length;a>e&&i&&(r+=n),e<s&&t>a&&(r+=o.sliceString(e-a,t-a,n)),a=s+1}return r}flatten(e){for(let t of this.children)t.flatten(e)}scanIdentical(t,n){if(!(t instanceof e))return 0;let r=0,[i,a,o,s]=n>0?[0,0,this.children.length,t.children.length]:[this.children.length-1,t.children.length-1,-1,-1];for(;;i+=n,a+=n){if(i==o||a==s)return r;let e=this.children[i],c=t.children[a];if(e!=c)return r+e.scanIdentical(c,n);r+=e.length+1}}static from(t,n=t.reduce((e,t)=>e+t.length+1,-1)){let r=0;for(let e of t)r+=e.lines;if(r<32){let e=[];for(let n of t)n.flatten(e);return new tn(e,n)}let i=Math.max(32,r>>5),a=i<<1,o=i>>1,s=[],c=0,l=-1,u=[];function d(t){let n;if(t.lines>a&&t instanceof e)for(let e of t.children)d(e);else t.lines>o&&(c>o||!c)?(f(),s.push(t)):t instanceof tn&&c&&(n=u[u.length-1])instanceof tn&&t.lines+n.lines<=32?(c+=t.lines,l+=t.length+1,u[u.length-1]=new tn(n.text.concat(t.text),n.length+1+t.length)):(c+t.lines>i&&f(),c+=t.lines,l+=t.length+1,u.push(t))}function f(){c!=0&&(s.push(u.length==1?u[0]:e.from(u,l)),l=-1,c=u.length=0)}for(let e of t)d(e);return f(),s.length==1?s[0]:new e(s,n)}};w.empty=new tn([``],0);function rn(e){let t=-1;for(let n of e)t+=n.length+1;return t}function an(e,t,n=0,r=1e9){for(let i=0,a=0,o=!0;a<e.length&&i<=r;a++){let s=e[a],c=i+s.length;c>=n&&(c>r&&(s=s.slice(0,r-i)),i<n&&(s=s.slice(n-i)),o?(t[t.length-1]+=s,o=!1):t.push(s)),i=c+1}return t}function on(e,t,n){return an(e,[``],t,n)}var sn=class{constructor(e,t=1){this.dir=t,this.done=!1,this.lineBreak=!1,this.value=``,this.nodes=[e],this.offsets=[t>0?1:(e instanceof tn?e.text.length:e.children.length)<<1]}nextInner(e,t){for(this.done=this.lineBreak=!1;;){let n=this.nodes.length-1,r=this.nodes[n],i=this.offsets[n],a=i>>1,o=r instanceof tn?r.text.length:r.children.length;if(a==(t>0?o:0)){if(n==0)return this.done=!0,this.value=``,this;t>0&&this.offsets[n-1]++,this.nodes.pop(),this.offsets.pop()}else if((i&1)==(t>0?0:1)){if(this.offsets[n]+=t,e==0)return this.lineBreak=!0,this.value=`
`,this;e--}else if(r instanceof tn){let i=r.text[a+(t<0?-1:0)];if(this.offsets[n]+=t,i.length>Math.max(0,e))return this.value=e==0?i:t>0?i.slice(e):i.slice(0,i.length-e),this;e-=i.length}else{let i=r.children[a+(t<0?-1:0)];e>i.length?(e-=i.length,this.offsets[n]+=t):(t<0&&this.offsets[n]--,this.nodes.push(i),this.offsets.push(t>0?1:(i instanceof tn?i.text.length:i.children.length)<<1))}}}next(e=0){return e<0&&(this.nextInner(-e,-this.dir),e=this.value.length),this.nextInner(e,this.dir)}},cn=class{constructor(e,t,n){this.value=``,this.done=!1,this.cursor=new sn(e,t>n?-1:1),this.pos=t>n?e.length:0,this.from=Math.min(t,n),this.to=Math.max(t,n)}nextInner(e,t){if(t<0?this.pos<=this.from:this.pos>=this.to)return this.value=``,this.done=!0,this;e+=Math.max(0,t<0?this.pos-this.to:this.from-this.pos);let n=t<0?this.pos-this.from:this.to-this.pos;e>n&&(e=n),n-=e;let{value:r}=this.cursor.next(e);return this.pos+=(r.length+e)*t,this.value=r.length<=n?r:t<0?r.slice(r.length-n):r.slice(0,n),this.done=!this.value,this}next(e=0){return e<0?e=Math.max(e,this.from-this.pos):e>0&&(e=Math.min(e,this.to-this.pos)),this.nextInner(e,this.cursor.dir)}get lineBreak(){return this.cursor.lineBreak&&this.value!=``}},ln=class{constructor(e){this.inner=e,this.afterBreak=!0,this.value=``,this.done=!1}next(e=0){let{done:t,lineBreak:n,value:r}=this.inner.next(e);return t&&this.afterBreak?(this.value=``,this.afterBreak=!1):t?(this.done=!0,this.value=``):n?this.afterBreak?this.value=``:(this.afterBreak=!0,this.next()):(this.value=r,this.afterBreak=!1),this}get lineBreak(){return!1}};typeof Symbol<`u`&&(w.prototype[Symbol.iterator]=function(){return this.iter()},sn.prototype[Symbol.iterator]=cn.prototype[Symbol.iterator]=ln.prototype[Symbol.iterator]=function(){return this});var un=class{constructor(e,t,n,r){this.from=e,this.to=t,this.number=n,this.text=r}get length(){return this.to-this.from}};function dn(e,t,n){return t=Math.max(0,Math.min(e.length,t)),[t,Math.max(t,Math.min(e.length,n))]}function T(e,t,n=!0,r=!0){return Jt(e,t,n,r)}function fn(e){return e>=56320&&e<57344}function pn(e){return e>=55296&&e<56320}function mn(e,t){let n=e.charCodeAt(t);if(!pn(n)||t+1==e.length)return n;let r=e.charCodeAt(t+1);return fn(r)?(n-55296<<10)+(r-56320)+65536:n}function hn(e){return e<=65535?String.fromCharCode(e):(e-=65536,String.fromCharCode((e>>10)+55296,(e&1023)+56320))}function gn(e){return e<65536?1:2}var _n=/\r\n?|\n/,E=(function(e){return e[e.Simple=0]=`Simple`,e[e.TrackDel=1]=`TrackDel`,e[e.TrackBefore=2]=`TrackBefore`,e[e.TrackAfter=3]=`TrackAfter`,e})(E||={}),vn=class e{constructor(e){this.sections=e}get length(){let e=0;for(let t=0;t<this.sections.length;t+=2)e+=this.sections[t];return e}get newLength(){let e=0;for(let t=0;t<this.sections.length;t+=2){let n=this.sections[t+1];e+=n<0?this.sections[t]:n}return e}get empty(){return this.sections.length==0||this.sections.length==2&&this.sections[1]<0}iterGaps(e){for(let t=0,n=0,r=0;t<this.sections.length;){let i=this.sections[t++],a=this.sections[t++];a<0?(e(n,r,i),r+=i):r+=a,n+=i}}iterChangedRanges(e,t=!1){xn(this,e,t)}get invertedDesc(){let t=[];for(let e=0;e<this.sections.length;){let n=this.sections[e++],r=this.sections[e++];r<0?t.push(n,r):t.push(r,n)}return new e(t)}composeDesc(e){return this.empty?e:e.empty?this:Cn(this,e)}mapDesc(e,t=!1){return e.empty?this:Sn(this,e,t)}mapPos(e,t=-1,n=E.Simple){let r=0,i=0;for(let a=0;a<this.sections.length;){let o=this.sections[a++],s=this.sections[a++],c=r+o;if(s<0){if(c>e)return i+(e-r);i+=o}else{if(n!=E.Simple&&c>=e&&(n==E.TrackDel&&r<e&&c>e||n==E.TrackBefore&&r<e||n==E.TrackAfter&&c>e))return null;if(c>e||c==e&&t<0&&!o)return e==r||t<0?i:i+s;i+=s}r=c}if(e>r)throw RangeError(`Position ${e} is out of range for changeset of length ${r}`);return i}touchesRange(e,t=e){for(let n=0,r=0;n<this.sections.length&&r<=t;){let i=this.sections[n++],a=this.sections[n++],o=r+i;if(a>=0&&r<=t&&o>=e)return r<e&&o>t?`cover`:!0;r=o}return!1}toString(){let e=``;for(let t=0;t<this.sections.length;){let n=this.sections[t++],r=this.sections[t++];e+=(e?` `:``)+n+(r>=0?`:`+r:``)}return e}toJSON(){return this.sections}static fromJSON(t){if(!Array.isArray(t)||t.length%2||t.some(e=>typeof e!=`number`))throw RangeError(`Invalid JSON representation of ChangeDesc`);return new e(t)}static create(t){return new e(t)}},yn=class e extends vn{constructor(e,t){super(e),this.inserted=t}apply(e){if(this.length!=e.length)throw RangeError(`Applying change set to a document with the wrong length`);return xn(this,(t,n,r,i,a)=>e=e.replace(r,r+(n-t),a),!1),e}mapDesc(e,t=!1){return Sn(this,e,t,!0)}invert(t){let n=this.sections.slice(),r=[];for(let e=0,i=0;e<n.length;e+=2){let a=n[e],o=n[e+1];if(o>=0){n[e]=o,n[e+1]=a;let s=e>>1;for(;r.length<s;)r.push(w.empty);r.push(a?t.slice(i,i+a):w.empty)}i+=a}return new e(n,r)}compose(e){return this.empty?e:e.empty?this:Cn(this,e,!0)}map(e,t=!1){return e.empty?this:Sn(this,e,t,!0)}iterChanges(e,t=!1){xn(this,e,t)}get desc(){return vn.create(this.sections)}filter(t){let n=[],r=[],i=[],a=new wn(this);done:for(let e=0,o=0;;){let s=e==t.length?1e9:t[e++];for(;o<s||o==s&&a.len==0;){if(a.done)break done;let e=Math.min(a.len,s-o);D(i,e,-1);let t=a.ins==-1?-1:a.off==0?a.ins:0;D(n,e,t),t>0&&bn(r,n,a.text),a.forward(e),o+=e}let c=t[e++];for(;o<c;){if(a.done)break done;let e=Math.min(a.len,c-o);D(n,e,-1),D(i,e,a.ins==-1?-1:a.off==0?a.ins:0),a.forward(e),o+=e}}return{changes:new e(n,r),filtered:vn.create(i)}}toJSON(){let e=[];for(let t=0;t<this.sections.length;t+=2){let n=this.sections[t],r=this.sections[t+1];r<0?e.push(n):r==0?e.push([n]):e.push([n].concat(this.inserted[t>>1].toJSON()))}return e}static of(t,n,r){let i=[],a=[],o=0,s=null;function c(t=!1){if(!t&&!i.length)return;o<n&&D(i,n-o,-1);let r=new e(i,a);s=s?s.compose(r.map(s)):r,i=[],a=[],o=0}function l(t){if(Array.isArray(t))for(let e of t)l(e);else if(t instanceof e){if(t.length!=n)throw RangeError(`Mismatched change set length (got ${t.length}, expected ${n})`);c(),s=s?s.compose(t.map(s)):t}else{let{from:e,to:s=e,insert:l}=t;if(e>s||e<0||s>n)throw RangeError(`Invalid change range ${e} to ${s} (in doc of length ${n})`);let u=l?typeof l==`string`?w.of(l.split(r||_n)):l:w.empty,d=u.length;if(e==s&&d==0)return;e<o&&c(),e>o&&D(i,e-o,-1),D(i,s-e,d),bn(a,i,u),o=s}}return l(t),c(!s),s}static empty(t){return new e(t?[t,-1]:[],[])}static fromJSON(t){if(!Array.isArray(t))throw RangeError(`Invalid JSON representation of ChangeSet`);let n=[],r=[];for(let e=0;e<t.length;e++){let i=t[e];if(typeof i==`number`)n.push(i,-1);else if(!Array.isArray(i)||typeof i[0]!=`number`||i.some((e,t)=>t&&typeof e!=`string`))throw RangeError(`Invalid JSON representation of ChangeSet`);else if(i.length==1)n.push(i[0],0);else{for(;r.length<e;)r.push(w.empty);r[e]=w.of(i.slice(1)),n.push(i[0],r[e].length)}}return new e(n,r)}static createSet(t,n){return new e(t,n)}};function D(e,t,n,r=!1){if(t==0&&n<=0)return;let i=e.length-2;i>=0&&n<=0&&n==e[i+1]?e[i]+=t:i>=0&&t==0&&e[i]==0?e[i+1]+=n:r?(e[i]+=t,e[i+1]+=n):e.push(t,n)}function bn(e,t,n){if(n.length==0)return;let r=t.length-2>>1;if(r<e.length)e[e.length-1]=e[e.length-1].append(n);else{for(;e.length<r;)e.push(w.empty);e.push(n)}}function xn(e,t,n){let r=e.inserted;for(let i=0,a=0,o=0;o<e.sections.length;){let s=e.sections[o++],c=e.sections[o++];if(c<0)i+=s,a+=s;else{let l=i,u=a,d=w.empty;for(;l+=s,u+=c,c&&r&&(d=d.append(r[o-2>>1])),!(n||o==e.sections.length||e.sections[o+1]<0);)s=e.sections[o++],c=e.sections[o++];t(i,l,a,u,d),i=l,a=u}}}function Sn(e,t,n,r=!1){let i=[],a=r?[]:null,o=new wn(e),s=new wn(t);for(let e=-1;;)if(o.done&&s.len||s.done&&o.len)throw Error(`Mismatched change set lengths`);else if(o.ins==-1&&s.ins==-1){let e=Math.min(o.len,s.len);D(i,e,-1),o.forward(e),s.forward(e)}else if(s.ins>=0&&(o.ins<0||e==o.i||o.off==0&&(s.len<o.len||s.len==o.len&&!n))){let t=s.len;for(D(i,s.ins,-1);t;){let n=Math.min(o.len,t);o.ins>=0&&e<o.i&&o.len<=n&&(D(i,0,o.ins),a&&bn(a,i,o.text),e=o.i),o.forward(n),t-=n}s.next()}else if(o.ins>=0){let t=0,n=o.len;for(;n;)if(s.ins==-1){let e=Math.min(n,s.len);t+=e,n-=e,s.forward(e)}else if(s.ins==0&&s.len<n)n-=s.len,s.next();else break;D(i,t,e<o.i?o.ins:0),a&&e<o.i&&bn(a,i,o.text),e=o.i,o.forward(o.len-n)}else if(o.done&&s.done)return a?yn.createSet(i,a):vn.create(i);else throw Error(`Mismatched change set lengths`)}function Cn(e,t,n=!1){let r=[],i=n?[]:null,a=new wn(e),o=new wn(t);for(let e=!1;;)if(a.done&&o.done)return i?yn.createSet(r,i):vn.create(r);else if(a.ins==0)D(r,a.len,0,e),a.next();else if(o.len==0&&!o.done)D(r,0,o.ins,e),i&&bn(i,r,o.text),o.next();else if(a.done||o.done)throw Error(`Mismatched change set lengths`);else{let t=Math.min(a.len2,o.len),n=r.length;if(a.ins==-1){let n=o.ins==-1?-1:o.off?0:o.ins;D(r,t,n,e),i&&n&&bn(i,r,o.text)}else o.ins==-1?(D(r,a.off?0:a.len,t,e),i&&bn(i,r,a.textBit(t))):(D(r,a.off?0:a.len,o.off?0:o.ins,e),i&&!o.off&&bn(i,r,o.text));e=(a.ins>t||o.ins>=0&&o.len>t)&&(e||r.length>n),a.forward2(t),o.forward(t)}}var wn=class{constructor(e){this.set=e,this.i=0,this.next()}next(){let{sections:e}=this.set;this.i<e.length?(this.len=e[this.i++],this.ins=e[this.i++]):(this.len=0,this.ins=-2),this.off=0}get done(){return this.ins==-2}get len2(){return this.ins<0?this.len:this.ins}get text(){let{inserted:e}=this.set,t=this.i-2>>1;return t>=e.length?w.empty:e[t]}textBit(e){let{inserted:t}=this.set,n=this.i-2>>1;return n>=t.length&&!e?w.empty:t[n].slice(this.off,e==null?void 0:this.off+e)}forward(e){e==this.len?this.next():(this.len-=e,this.off+=e)}forward2(e){this.ins==-1?this.forward(e):e==this.ins?this.next():(this.ins-=e,this.off+=e)}},Tn=class e{constructor(e,t,n,r){this.from=e,this.to=t,this.flags=n,this.goalColumn=r}get anchor(){return this.flags&32?this.to:this.from}get head(){return this.flags&32?this.from:this.to}get empty(){return this.from==this.to}get assoc(){return this.flags&8?-1:this.flags&16?1:0}get undirectional(){return(this.flags&64)>0}get bidiLevel(){let e=this.flags&7;return e==7?null:e}map(t,n=-1){let r,i;return this.empty?r=i=t.mapPos(this.from,n):(r=t.mapPos(this.from,1),i=t.mapPos(this.to,-1)),r==this.from&&i==this.to?this:new e(r,i,this.flags,this.goalColumn)}extend(e,t=e,n=0){if(e<=this.anchor&&t>=this.anchor)return O.range(e,t,void 0,void 0,n);let r=Math.abs(e-this.anchor)>Math.abs(t-this.anchor)?e:t;return O.range(this.anchor,r,void 0,void 0,n)}eq(e,t=!1){return this.anchor==e.anchor&&this.head==e.head&&this.goalColumn==e.goalColumn&&(!t||!this.empty||this.assoc==e.assoc)}toJSON(){return{anchor:this.anchor,head:this.head}}static fromJSON(e){if(!e||typeof e.anchor!=`number`||typeof e.head!=`number`)throw RangeError(`Invalid JSON representation for SelectionRange`);return O.range(e.anchor,e.head)}static create(t,n,r,i){return new e(t,n,r,i)}},O=class e{constructor(e,t){this.ranges=e,this.mainIndex=t}map(t,n=-1){return t.empty?this:e.create(this.ranges.map(e=>e.map(t,n)),this.mainIndex)}eq(e,t=!1){if(this.ranges.length!=e.ranges.length||this.mainIndex!=e.mainIndex)return!1;for(let n=0;n<this.ranges.length;n++)if(!this.ranges[n].eq(e.ranges[n],t))return!1;return!0}get main(){return this.ranges[this.mainIndex]}asSingle(){return this.ranges.length==1?this:new e([this.main],0)}addRange(t,n=!0){return e.create([t].concat(this.ranges),n?0:this.mainIndex+1)}replaceRange(t,n=this.mainIndex){let r=this.ranges.slice();return r[n]=t,e.create(r,this.mainIndex)}toJSON(){return{ranges:this.ranges.map(e=>e.toJSON()),main:this.mainIndex}}static fromJSON(t){if(!t||!Array.isArray(t.ranges)||typeof t.main!=`number`||t.main>=t.ranges.length)throw RangeError(`Invalid JSON representation for EditorSelection`);return new e(t.ranges.map(e=>Tn.fromJSON(e)),t.main)}static single(t,n=t){return new e([e.range(t,n)],0)}static create(t,n=0){if(t.length==0)throw RangeError(`A selection needs at least one range`);for(let r=0,i=0;i<t.length;i++){let a=t[i];if(a.empty?a.from<=r:a.from<r)return e.normalized(t.slice(),n);r=a.to}return new e(t,n)}static cursor(e,t=0,n,r){return Tn.create(e,e,(t==0?0:t<0?8:16)|(n==null?7:Math.min(6,n)),r)}static range(e,t,n,r,i){let a=r==null?7:Math.min(6,r);return!i&&e!=t&&(i=t<e?1:-1),i&&(a|=i<0?8:16),t<e?Tn.create(t,e,a|32,n):Tn.create(e,t,a,n)}static undirectionalRange(e,t){return Tn.create(e,t,64,void 0)}static normalized(t,n=0){let r=t[n];t.sort((e,t)=>e.from-t.from),n=t.indexOf(r);for(let r=1;r<t.length;r++){let i=t[r],a=t[r-1];if(i.empty?i.from<=a.to:i.from<a.to){let o=a.from,s=Math.max(i.to,a.to);r<=n&&n--,t.splice(--r,2,i.anchor>i.head?e.range(s,o):e.range(o,s))}}return new e(t,n)}};function En(e,t){for(let n of e.ranges)if(n.to>t)throw RangeError(`Selection points outside of document`)}var Dn=0,k=class e{constructor(e,t,n,r,i){this.combine=e,this.compareInput=t,this.compare=n,this.isStatic=r,this.id=Dn++,this.default=e([]),this.extensions=typeof i==`function`?i(this):i}get reader(){return this}static define(t={}){return new e(t.combine||(e=>e),t.compareInput||((e,t)=>e===t),t.compare||(t.combine?(e,t)=>e===t:On),!!t.static,t.enables)}of(e){return new kn([],this,0,e)}compute(e,t){if(this.isStatic)throw Error(`Can't compute a static facet`);return new kn(e,this,1,t)}computeN(e,t){if(this.isStatic)throw Error(`Can't compute a static facet`);return new kn(e,this,2,t)}from(e,t){return t||=e=>e,this.compute([e],n=>t(n.field(e)))}};function On(e,t){return e==t||e.length==t.length&&e.every((e,n)=>e===t[n])}var kn=class{constructor(e,t,n,r){this.dependencies=e,this.facet=t,this.type=n,this.value=r,this.id=Dn++}dynamicSlot(e){let t=this.value,n=this.facet.compareInput,r=this.id,i=e[r]>>1,a=this.type==2,o=!1,s=!1,c=[];for(let t of this.dependencies)t==`doc`?o=!0:t==`selection`?s=!0:(e[t.id]??1)&1||c.push(e[t.id]);return{create(e){return e.values[i]=t(e),1},update(e,r){if(o&&r.docChanged||s&&(r.docChanged||r.selection)||jn(e,c)){let r=t(e);if(a?!An(r,e.values[i],n):!n(r,e.values[i]))return e.values[i]=r,1}return 0},reconfigure:(e,o)=>{let s,c=o.config.address[r];if(c!=null){let r=Wn(o,c);if(this.dependencies.every(t=>t instanceof k?o.facet(t)===e.facet(t):t instanceof Pn?o.field(t,!1)==e.field(t,!1):!0)||(a?An(s=t(e),r,n):n(s=t(e),r)))return e.values[i]=r,0}else s=t(e);return e.values[i]=s,1}}}get extension(){return this}};function An(e,t,n){if(e.length!=t.length)return!1;for(let r=0;r<e.length;r++)if(!n(e[r],t[r]))return!1;return!0}function jn(e,t){let n=!1;for(let r of t)Un(e,r)&1&&(n=!0);return n}function Mn(e,t,n){let r=n.map(t=>e[t.id]),i=n.map(e=>e.type),a=r.filter(e=>!(e&1)),o=e[t.id]>>1;function s(e){let n=[];for(let t=0;t<r.length;t++){let a=Wn(e,r[t]);if(i[t]==2)for(let e of a)n.push(e);else n.push(a)}return t.combine(n)}return{create(e){for(let t of r)Un(e,t);return e.values[o]=s(e),1},update(e,n){if(!jn(e,a))return 0;let r=s(e);return t.compare(r,e.values[o])?0:(e.values[o]=r,1)},reconfigure(e,i){let a=jn(e,r),c=i.config.facets[t.id],l=i.facet(t);if(c&&!a&&On(n,c))return e.values[o]=l,0;let u=s(e);return t.compare(u,l)?(e.values[o]=l,0):(e.values[o]=u,1)}}}var Nn=k.define({static:!0}),Pn=class e{constructor(e,t,n,r,i){this.id=e,this.createF=t,this.updateF=n,this.compareF=r,this.spec=i,this.provides=void 0}static define(t){let n=new e(Dn++,t.create,t.update,t.compare||((e,t)=>e===t),t);return t.provide&&(n.provides=t.provide(n)),n}create(e){return(e.facet(Nn).find(e=>e.field==this)?.create||this.createF)(e)}slot(e){let t=e[this.id]>>1;return{create:e=>(e.values[t]=this.create(e),1),update:(e,n)=>{let r=e.values[t],i=this.updateF(r,n);return this.compareF(r,i)?0:(e.values[t]=i,1)},reconfigure:(e,n)=>{let r=e.facet(Nn),i=n.facet(Nn),a;return(a=r.find(e=>e.field==this))&&a!=i.find(e=>e.field==this)?(e.values[t]=a.create(e),1):n.config.address[this.id]==null?(e.values[t]=this.create(e),1):(e.values[t]=n.field(this),0)}}}init(e){return[this,Nn.of({field:this,create:e})]}get extension(){return this}},Fn={lowest:4,low:3,default:2,high:1,highest:0};function In(e){return t=>new Rn(t,e)}var Ln={highest:In(Fn.highest),high:In(Fn.high),default:In(Fn.default),low:In(Fn.low),lowest:In(Fn.lowest)},Rn=class{constructor(e,t){this.inner=e,this.prec=t}get extension(){return this}},zn=class e{of(e){return new Bn(this,e)}reconfigure(t){return e.reconfigure.of({compartment:this,extension:t})}get(e){return e.config.compartments.get(this)}},Bn=class{constructor(e,t){this.compartment=e,this.inner=t}get extension(){return this}},Vn=class e{constructor(e,t,n,r,i,a){for(this.base=e,this.compartments=t,this.dynamicSlots=n,this.address=r,this.staticValues=i,this.facets=a,this.statusTemplate=[];this.statusTemplate.length<n.length;)this.statusTemplate.push(0)}staticFacet(e){let t=this.address[e.id];return t==null?e.default:this.staticValues[t>>1]}static resolve(t,n,r){let i=[],a=Object.create(null),o=new Map;for(let e of Hn(t,n,o))e instanceof Pn?i.push(e):(a[e.facet.id]||(a[e.facet.id]=[])).push(e);let s=Object.create(null),c=[],l=[];for(let e of i)s[e.id]=l.length<<1,l.push(t=>e.slot(t));let u=r?.config.facets;for(let e in a){let t=a[e],n=t[0].facet,i=u&&u[e]||[];if(t.every(e=>e.type==0)){if(s[n.id]=c.length<<1|1,On(i,t))c.push(r.facet(n));else{let e=n.combine(t.map(e=>e.value));c.push(r&&n.compare(e,r.facet(n))?r.facet(n):e)}}else{for(let e of t)e.type==0?(s[e.id]=c.length<<1|1,c.push(e.value)):(s[e.id]=l.length<<1,l.push(t=>e.dynamicSlot(t)));s[n.id]=l.length<<1,l.push(e=>Mn(e,n,t))}}let d=l.map(e=>e(s));return new e(t,o,d,s,c,a)}};function Hn(e,t,n){let r=[[],[],[],[],[]],i=new Map;function a(e,o){let s=i.get(e);if(s!=null){if(s<=o)return;let t=r[s].indexOf(e);t>-1&&r[s].splice(t,1),e instanceof Bn&&n.delete(e.compartment)}if(i.set(e,o),Array.isArray(e))for(let t of e)a(t,o);else if(e instanceof Bn){if(n.has(e.compartment))throw RangeError(`Duplicate use of compartment in extensions`);let r=t.get(e.compartment)||e.inner;n.set(e.compartment,r),a(r,o)}else if(e instanceof Rn)a(e.inner,e.prec);else if(e instanceof Pn)r[o].push(e),e.provides&&a(e.provides,o);else if(e instanceof kn)r[o].push(e),e.facet.extensions&&a(e.facet.extensions,Fn.default);else{let t=e.extension;if(!t)throw Error(`Unrecognized extension value in extension set (${e}).`);if(t==e)throw Error(`Unrecognized extension value in extension set (${e}). This sometimes happens because multiple instances of @codemirror/state are loaded, breaking instanceof checks.`);a(t,o)}}return a(e,Fn.default),r.reduce((e,t)=>e.concat(t))}function Un(e,t){if(t&1)return 2;let n=t>>1,r=e.status[n];if(r==4)throw Error(`Cyclic dependency between fields and/or facets`);if(r&2)return r;e.status[n]=4;let i=e.computeSlot(e,e.config.dynamicSlots[n]);return e.status[n]=2|i}function Wn(e,t){return t&1?e.config.staticValues[t>>1]:e.values[t>>1]}var Gn=k.define(),Kn=k.define({combine:e=>e.some(e=>e),static:!0}),qn=k.define({combine:e=>e.length?e[0]:void 0,static:!0}),Jn=k.define(),Yn=k.define(),Xn=k.define(),Zn=k.define({combine:e=>e.length?e[0]:!1}),Qn=class{constructor(e,t){this.type=e,this.value=t}static define(){return new $n}},$n=class{of(e){return new Qn(this,e)}},er=class{constructor(e){this.map=e}of(e){return new A(this,e)}},A=class e{constructor(e,t){this.type=e,this.value=t}map(t){let n=this.type.map(this.value,t);return n===void 0?void 0:n==this.value?this:new e(this.type,n)}is(e){return this.type==e}static define(e={}){return new er(e.map||(e=>e))}static mapEffects(e,t){if(!e.length)return e;let n=[];for(let r of e){let e=r.map(t);e&&n.push(e)}return n}};A.reconfigure=A.define(),A.appendConfig=A.define();var tr=class e{constructor(t,n,r,i,a,o){this.startState=t,this.changes=n,this.selection=r,this.effects=i,this.annotations=a,this.scrollIntoView=o,this._doc=null,this._state=null,r&&En(r,n.newLength),a.some(t=>t.type==e.time)||(this.annotations=a.concat(e.time.of(Date.now())))}static create(t,n,r,i,a,o){return new e(t,n,r,i,a,o)}get newDoc(){return this._doc||=this.changes.apply(this.startState.doc)}get newSelection(){return this.selection||this.startState.selection.map(this.changes)}get state(){return this._state||this.startState.applyTransaction(this),this._state}annotation(e){for(let t of this.annotations)if(t.type==e)return t.value}get docChanged(){return!this.changes.empty}get reconfigured(){return this.startState.config!=this.state.config}isUserEvent(t){let n=this.annotation(e.userEvent);return!!(n&&(n==t||n.length>t.length&&n.slice(0,t.length)==t&&n[t.length]==`.`))}};tr.time=Qn.define(),tr.userEvent=Qn.define(),tr.addToHistory=Qn.define(),tr.remote=Qn.define();function nr(e,t){let n=[];for(let r=0,i=0;;){let a,o;if(r<e.length&&(i==t.length||t[i]>=e[r]))a=e[r++],o=e[r++];else if(i<t.length)a=t[i++],o=t[i++];else return n;!n.length||n[n.length-1]<a?n.push(a,o):n[n.length-1]<o&&(n[n.length-1]=o)}}function rr(e,t,n){let r,i,a;return n?(r=t.changes,i=yn.empty(t.changes.length),a=e.changes.compose(t.changes)):(r=t.changes.map(e.changes),i=e.changes.mapDesc(t.changes,!0),a=e.changes.compose(r)),{changes:a,selection:t.selection?t.selection.map(i):e.selection?.map(r),effects:A.mapEffects(e.effects,r).concat(A.mapEffects(t.effects,i)),annotations:e.annotations.length?e.annotations.concat(t.annotations):t.annotations,scrollIntoView:e.scrollIntoView||t.scrollIntoView}}function ir(e,t,n){let r=t.selection,i=lr(t.annotations);return t.userEvent&&(i=i.concat(tr.userEvent.of(t.userEvent))),{changes:t.changes instanceof yn?t.changes:yn.of(t.changes||[],n,e.facet(qn)),selection:r&&(r instanceof O?r:O.single(r.anchor,r.head)),effects:lr(t.effects),annotations:i,scrollIntoView:!!t.scrollIntoView}}function ar(e,t,n){let r=ir(e,t.length?t[0]:{},e.doc.length);t.length&&t[0].filter===!1&&(n=!1);for(let i=1;i<t.length;i++){t[i].filter===!1&&(n=!1);let a=!!t[i].sequential;r=rr(r,ir(e,t[i],a?r.changes.newLength:e.doc.length),a)}let i=tr.create(e,r.changes,r.selection,r.effects,r.annotations,r.scrollIntoView);return sr(n?or(i):i)}function or(e){let t=e.startState,n=!0;for(let r of t.facet(Jn)){let t=r(e);if(t===!1){n=!1;break}Array.isArray(t)&&(n=n===!0?t:nr(n,t))}if(n!==!0){let r,i;if(n===!1)i=e.changes.invertedDesc,r=yn.empty(t.doc.length);else{let t=e.changes.filter(n);r=t.changes,i=t.filtered.mapDesc(t.changes).invertedDesc}e=tr.create(t,r,e.selection&&e.selection.map(i),A.mapEffects(e.effects,i),e.annotations,e.scrollIntoView)}let r=t.facet(Yn);for(let n=r.length-1;n>=0;n--){let i=r[n](e);e=i instanceof tr?i:Array.isArray(i)&&i.length==1&&i[0]instanceof tr?i[0]:ar(t,lr(i),!1)}return e}function sr(e){let t=e.startState,n=t.facet(Xn),r=e;for(let i=n.length-1;i>=0;i--){let a=n[i](e);a&&Object.keys(a).length&&(r=rr(r,ir(t,a,e.changes.newLength),!0))}return r==e?e:tr.create(t,e.changes,e.selection,r.effects,r.annotations,r.scrollIntoView)}var cr=[];function lr(e){return e==null?cr:Array.isArray(e)?e:[e]}var j=(function(e){return e[e.Word=0]=`Word`,e[e.Space=1]=`Space`,e[e.Other=2]=`Other`,e})(j||={}),ur=/[\u00df\u0587\u0590-\u05f4\u0600-\u06ff\u3040-\u309f\u30a0-\u30ff\u3400-\u4db5\u4e00-\u9fcc\uac00-\ud7af]/,dr;try{dr=RegExp(`[\\p{Alphabetic}\\p{Number}_]`,`u`)}catch{}function fr(e){if(dr)return dr.test(e);for(let t=0;t<e.length;t++){let n=e[t];if(/\w/.test(n)||n>``&&(n.toUpperCase()!=n.toLowerCase()||ur.test(n)))return!0}return!1}function pr(e){return t=>{if(!/\S/.test(t))return j.Space;if(fr(t))return j.Word;for(let n=0;n<e.length;n++)if(t.indexOf(e[n])>-1)return j.Word;return j.Other}}var M=class e{constructor(e,t,n,r,i,a){this.config=e,this.doc=t,this.selection=n,this.values=r,this.status=e.statusTemplate.slice(),this.computeSlot=i,a&&(a._state=this);for(let e=0;e<this.config.dynamicSlots.length;e++)Un(this,e<<1);this.computeSlot=null}field(e,t=!0){let n=this.config.address[e.id];if(n==null){if(t)throw RangeError(`Field is not present in this state`)}else return Un(this,n),Wn(this,n)}update(...e){return ar(this,e,!0)}applyTransaction(t){let n=this.config,{base:r,compartments:i}=n;for(let e of t.effects)e.is(zn.reconfigure)?(n&&=(i=new Map,n.compartments.forEach((e,t)=>i.set(t,e)),null),i.set(e.value.compartment,e.value.extension)):e.is(A.reconfigure)?(n=null,r=e.value):e.is(A.appendConfig)&&(n=null,r=lr(r).concat(e.value));let a;n?a=t.startState.values.slice():(n=Vn.resolve(r,i,this),a=new e(n,this.doc,this.selection,n.dynamicSlots.map(()=>null),(e,t)=>t.reconfigure(e,this),null).values);let o=t.startState.facet(Kn)?t.newSelection:t.newSelection.asSingle();new e(n,t.newDoc,o,a,(e,n)=>n.update(e,t),t)}replaceSelection(e){return typeof e==`string`&&(e=this.toText(e)),this.changeByRange(t=>({changes:{from:t.from,to:t.to,insert:e},range:O.cursor(t.from+e.length,-1)}))}changeByRange(e){let t=this.selection,n=e(t.ranges[0]),r=this.changes(n.changes),i=[n.range],a=lr(n.effects);for(let n=1;n<t.ranges.length;n++){let o=e(t.ranges[n]),s=this.changes(o.changes),c=s.map(r);for(let e=0;e<n;e++)i[e]=i[e].map(c);let l=r.mapDesc(s,!0);i.push(o.range.map(l)),r=r.compose(c),a=A.mapEffects(a,c).concat(A.mapEffects(lr(o.effects),l))}return{changes:r,selection:O.create(i,t.mainIndex),effects:a}}changes(t=[]){return t instanceof yn?t:yn.of(t,this.doc.length,this.facet(e.lineSeparator))}toText(t){return w.of(t.split(this.facet(e.lineSeparator)||_n))}sliceDoc(e=0,t=this.doc.length){return this.doc.sliceString(e,t,this.lineBreak)}facet(e){let t=this.config.address[e.id];return t==null?e.default:(Un(this,t),Wn(this,t))}toJSON(e){let t={doc:this.sliceDoc(),selection:this.selection.toJSON()};if(e)for(let n in e){let r=e[n];r instanceof Pn&&this.config.address[r.id]!=null&&(t[n]=r.spec.toJSON(this.field(e[n]),this))}return t}static fromJSON(t,n={},r){if(!t||typeof t.doc!=`string`)throw RangeError(`Invalid JSON representation for EditorState`);let i=[];if(r){for(let e in r)if(Object.prototype.hasOwnProperty.call(t,e)){let n=r[e],a=t[e];i.push(n.init(e=>n.spec.fromJSON(a,e)))}}return e.create({doc:t.doc,selection:O.fromJSON(t.selection),extensions:n.extensions?i.concat([n.extensions]):i})}static create(t={}){let n=Vn.resolve(t.extensions||[],new Map),r=t.doc instanceof w?t.doc:w.of((t.doc||``).split(n.staticFacet(e.lineSeparator)||_n)),i=t.selection?t.selection instanceof O?t.selection:O.single(t.selection.anchor,t.selection.head):O.single(0);return En(i,r.length),n.staticFacet(Kn)||(i=i.asSingle()),new e(n,r,i,n.dynamicSlots.map(()=>null),(e,t)=>t.create(e),null)}get tabSize(){return this.facet(e.tabSize)}get lineBreak(){return this.facet(e.lineSeparator)||`
`}get readOnly(){return this.facet(Zn)}phrase(t,...n){for(let n of this.facet(e.phrases))if(Object.prototype.hasOwnProperty.call(n,t)){t=n[t];break}return n.length&&(t=t.replace(/\$(\$|\d*)/g,(e,t)=>{if(t==`$`)return`$`;let r=+(t||1);return!r||r>n.length?e:n[r-1]})),t}languageDataAt(e,t,n=-1){let r=[];for(let i of this.facet(Gn))for(let a of i(this,t,n))Object.prototype.hasOwnProperty.call(a,e)&&r.push(a[e]);return r}charCategorizer(e){let t=this.languageDataAt(`wordChars`,e);return pr(t.length?t[0]:``)}wordAt(e){let{text:t,from:n,length:r}=this.doc.lineAt(e),i=this.charCategorizer(e),a=e-n,o=e-n;for(;a>0;){let e=T(t,a,!1);if(i(t.slice(e,a))!=j.Word)break;a=e}for(;o<r;){let e=T(t,o);if(i(t.slice(o,e))!=j.Word)break;o=e}return a==o?null:O.range(a+n,o+n)}};M.allowMultipleSelections=Kn,M.tabSize=k.define({combine:e=>e.length?e[0]:4}),M.lineSeparator=qn,M.readOnly=Zn,M.phrases=k.define({compare(e,t){let n=Object.keys(e),r=Object.keys(t);return n.length==r.length&&n.every(n=>e[n]==t[n])}}),M.languageData=Gn,M.changeFilter=Jn,M.transactionFilter=Yn,M.transactionExtender=Xn,zn.reconfigure=A.define();function mr(e,t,n={}){let r={};for(let t of e)for(let e of Object.keys(t)){let i=t[e],a=r[e];if(a===void 0)r[e]=i;else if(a!==i&&i!==void 0){if(Object.hasOwnProperty.call(n,e))r[e]=n[e](a,i);else throw Error(`Config merge conflict for field `+e)}}for(let e in t)r[e]===void 0&&(r[e]=t[e]);return r}var hr=class{eq(e){return this==e}range(e,t=e){return _r.create(e,t,this)}};hr.prototype.startSide=hr.prototype.endSide=0,hr.prototype.point=!1,hr.prototype.mapMode=E.TrackDel;function gr(e,t){return e==t||e.constructor==t.constructor&&e.eq(t)}var _r=class e{constructor(e,t,n){this.from=e,this.to=t,this.value=n}static create(t,n,r){return new e(t,n,r)}};function vr(e,t){return e.from-t.from||e.value.startSide-t.value.startSide}var yr=class e{constructor(e,t,n,r){this.from=e,this.to=t,this.value=n,this.maxPoint=r}get length(){return br(this.to)}findIndex(e,t,n,r=0){let i=n?this.to:this.from;for(let a=r,o=i.length;;){if(a==o)return a;let r=a+o>>1,s=i[r]-e||(n?this.value[r].endSide:this.value[r].startSide)-t;if(r==a)return s>=0?a:o;s>=0?o=r:a=r+1}}between(e,t,n,r){for(let i=this.findIndex(t,-1e9,!0),a=this.findIndex(n,1e9,!1,i);i<a;i++)if(r(this.from[i]+e,this.to[i]+e,this.value[i])===!1)return!1}map(t,n,r,i,a){let o=[],s=[],c=[],l=-1,u=-1;iter:for(let e=0;e<this.value.length;e++){let d=this.value[e],f=this.from[e]+t,p=this.to[e]+t,m,h;if(f==p){let e=n.mapPos(f,d.startSide,d.mapMode);if(e==null||(m=h=e,d.startSide!=d.endSide&&(h=n.mapPos(f,d.endSide),h<m)))continue}else if(m=n.mapPos(f,d.startSide),h=n.mapPos(p,d.endSide),m>h||m==h&&d.startSide>0&&d.endSide<=0)continue;if(!((h-m||d.endSide-d.startSide)<0)){if(l<0&&(l=m),d.point&&(u=Math.max(u,h-m)),(m-r||d.startSide-i)>=0)o.push(d),s.push(m-l),c.push(h-l),r=h,i=d.endSide;else{if(m==h)for(let e=o.length;e>0;e--){if((m-(c[e-1]+l)||d.startSide-o[e-1].endSide)>=0){o.splice(e,0,d),s.splice(e,0,m-l),c.splice(e,0,h-l);continue iter}if((m-(s[e-1]+l)||d.endSide-o[e-1].startSide)>0)break}a(m,h,d)}}}return{mapped:o.length?new e(s,c,o,u):null,pos:l}}},N=class e{constructor(e,t,n,r){this.chunkPos=e,this.chunk=t,this.nextLayer=n,this.maxPoint=r}static create(t,n,r,i){return new e(t,n,r,i)}get length(){let e=this.chunk.length-1;return e<0?0:Math.max(this.chunkEnd(e),this.nextLayer.length)}get size(){if(this.isEmpty)return 0;let e=this.nextLayer.size;for(let t of this.chunk)e+=t.value.length;return e}chunkEnd(e){return this.chunkPos[e]+this.chunk[e].length}update(t){let{add:n=[],sort:r=!1,filterFrom:i=0,filterTo:a=this.length}=t,o=t.filter;if(n.length==0&&!o)return this;if(r&&(n=n.slice().sort(vr)),this.isEmpty)return n.length?e.of(n):this;let s=new wr(this,null,-1).goto(0),c=0,l=[],u=new Sr;for(;s.value||c<n.length;)if(c<n.length&&(s.from-n[c].from||s.startSide-n[c].value.startSide)>=0){let e=n[c++];u.addInner(e.from,e.to,e.value,!1)||l.push(e)}else s.rangeIndex==1&&s.chunkIndex<this.chunk.length&&(c==n.length||this.chunkEnd(s.chunkIndex)<n[c].from)&&(!o||i>this.chunkEnd(s.chunkIndex)||a<this.chunkPos[s.chunkIndex])&&u.addChunk(this.chunkPos[s.chunkIndex],this.chunk[s.chunkIndex])?s.nextChunk():((!o||i>s.to||a<s.from||o(s.from,s.to,s.value))&&(u.addInner(s.from,s.to,s.value,!1)||l.push(_r.create(s.from,s.to,s.value))),s.next());return u.finishInner(this.nextLayer.isEmpty&&!l.length?e.empty:this.nextLayer.update({add:l,filter:o,filterFrom:i,filterTo:a}))}map(t){if(t.empty||this.isEmpty)return this;let n=[],r=[],i=-1,a,o=(e,t,n)=>{a||=new Sr,a.addRange(e,t,n,!1)};for(let e=0;e<this.chunk.length;e++){let a=this.chunkPos[e],s=this.chunk[e],c=t.touchesRange(a,a+s.length);if(c===!1)i=Math.max(i,s.maxPoint),n.push(s),r.push(t.mapPos(a));else if(c===!0){let[e,c]=n.length?[br(r)+br(n).length,br(br(n).value).endSide]:[-1,-1],{mapped:l,pos:u}=s.map(a,t,e,c,o);l&&(i=Math.max(i,l.maxPoint),n.push(l),r.push(u))}}let s=this.nextLayer.map(t);return a&&(s=a.finishInner(s)),n.length==0?s:new e(r,n,s||e.empty,i)}between(e,t,n){if(!this.isEmpty){for(let r=0;r<this.chunk.length;r++){let i=this.chunkPos[r],a=this.chunk[r];if(t>=i&&e<=i+a.length&&a.between(i,e-i,t-i,n)===!1)return}this.nextLayer.between(e,t,n)}}iter(e=0){return Tr.from([this]).goto(e)}get isEmpty(){return this.nextLayer==this}static iter(e,t=0){return Tr.from(e).goto(t)}static compare(e,t,n,r,i=-1){let a=e.filter(e=>e.maxPoint>0||!e.isEmpty&&e.maxPoint>=i),o=t.filter(e=>e.maxPoint>0||!e.isEmpty&&e.maxPoint>=i),s=Cr(a,o,n),c=new Dr(a,s,i),l=new Dr(o,s,i);n.iterGaps((e,t,n)=>Or(c,e,l,t,n,r)),n.empty&&n.length==0&&Or(c,0,l,0,0,r)}static eq(e,t,n=0,r){r??=1e9-1;let i=e.filter(e=>!e.isEmpty&&t.indexOf(e)<0),a=t.filter(t=>!t.isEmpty&&e.indexOf(t)<0);if(i.length!=a.length)return!1;if(!i.length)return!0;let o=Cr(i,a),s=new Dr(i,o,0).goto(n),c=new Dr(a,o,0).goto(n);for(;;){if(s.to!=c.to||!kr(s.active,c.active)||s.point&&(!c.point||!gr(s.point,c.point)))return!1;if(s.to>r)return!0;s.next(),c.next()}}static spans(e,t,n,r,i=-1){let a=new Dr(e,null,i).goto(t),o=t,s=a.openStart;for(;;){let e=Math.min(a.to,n);if(a.point){let n=a.activeForPoint(a.to),i=a.pointFrom<t?n.length+1:a.point.startSide<0?n.length:Math.min(n.length,s);r.point(o,e,a.point,n,i,a.pointRank),s=Math.min(a.openEnd(e),n.length)}else e>o&&(r.span(o,e,a.active,s),s=a.openEnd(e));if(a.to>n)return s+(a.point&&a.to>n?1:0);o=a.to,a.next()}}static of(e,t=!1){let n=new Sr;for(let r of e instanceof _r?[e]:t?xr(e):e)n.add(r.from,r.to,r.value);return n.finish()}static join(t){if(!t.length)return e.empty;let n=br(t);for(let r=t.length-2;r>=0;r--)for(let i=t[r];i!=e.empty;i=i.nextLayer)n=new e(i.chunkPos,i.chunk,n,Math.max(i.maxPoint,n.maxPoint));return n}};N.empty=new N([],[],null,-1);function br(e){return e[e.length-1]}function xr(e){if(e.length>1)for(let t=e[0],n=1;n<e.length;n++){let r=e[n];if(vr(t,r)>0)return e.slice().sort(vr);t=r}return e}N.empty.nextLayer=N.empty;var Sr=class e{finishChunk(e){this.chunks.push(new yr(this.from,this.to,this.value,this.maxPoint)),this.chunkPos.push(this.chunkStart),this.chunkStart=-1,this.setMaxPoint=Math.max(this.setMaxPoint,this.maxPoint),this.maxPoint=-1,e&&(this.from=[],this.to=[],this.value=[])}constructor(){this.chunks=[],this.chunkPos=[],this.chunkStart=-1,this.last=null,this.lastFrom=-1e9,this.lastTo=-1e9,this.from=[],this.to=[],this.value=[],this.maxPoint=-1,this.setMaxPoint=-1,this.nextLayer=null}add(e,t,n){this.addRange(e,t,n,!0)}addRange(t,n,r,i){this.addInner(t,n,r,i)||(this.nextLayer||=new e).addRange(t,n,r,i)}addInner(e,t,n,r){let i=e-this.lastTo||n.startSide-this.last.endSide;if(r&&i<=0&&(e-this.lastFrom||n.startSide-this.last.startSide)<0)throw Error("Ranges must be added sorted by `from` position and `startSide`");return i<0?!1:(this.from.length==250&&this.finishChunk(!0),this.chunkStart<0&&(this.chunkStart=e),this.from.push(e-this.chunkStart),this.to.push(t-this.chunkStart),this.last=n,this.lastFrom=e,this.lastTo=t,this.value.push(n),n.point&&(this.maxPoint=Math.max(this.maxPoint,t-e)),!0)}addChunk(e,t){if((e-this.lastTo||t.value[0].startSide-this.last.endSide)<0)return!1;this.from.length&&this.finishChunk(!0),this.setMaxPoint=Math.max(this.setMaxPoint,t.maxPoint),this.chunks.push(t),this.chunkPos.push(e);let n=t.value.length-1;return this.last=t.value[n],this.lastFrom=t.from[n]+e,this.lastTo=t.to[n]+e,!0}finish(){return this.finishInner(N.empty)}finishInner(e){if(this.from.length&&this.finishChunk(!1),this.chunks.length==0)return e;let t=N.create(this.chunkPos,this.chunks,this.nextLayer?this.nextLayer.finishInner(e):e,this.setMaxPoint);return this.from=null,t}};function Cr(e,t,n){let r=new Map;for(let t of e)for(let e=0;e<t.chunk.length;e++)t.chunk[e].maxPoint<=0&&r.set(t.chunk[e],t.chunkPos[e]);let i=new Set;for(let e of t)for(let t=0;t<e.chunk.length;t++){let a=r.get(e.chunk[t]);a!=null&&(n?n.mapPos(a):a)==e.chunkPos[t]&&!n?.touchesRange(a,a+e.chunk[t].length)&&i.add(e.chunk[t])}return i}var wr=class{constructor(e,t,n,r=0){this.layer=e,this.skip=t,this.minPoint=n,this.rank=r}get startSide(){return this.value?this.value.startSide:0}get endSide(){return this.value?this.value.endSide:0}goto(e,t=-1e9){return this.chunkIndex=this.rangeIndex=0,this.gotoInner(e,t,!1),this}gotoInner(e,t,n){for(;this.chunkIndex<this.layer.chunk.length;){let t=this.layer.chunk[this.chunkIndex];if(!(this.skip&&this.skip.has(t)||this.layer.chunkEnd(this.chunkIndex)<e||t.maxPoint<this.minPoint))break;this.chunkIndex++,n=!1}if(this.chunkIndex<this.layer.chunk.length){let r=this.layer.chunk[this.chunkIndex].findIndex(e-this.layer.chunkPos[this.chunkIndex],t,!0);(!n||this.rangeIndex<r)&&this.setRangeIndex(r)}this.next()}forward(e,t){(this.to-e||this.endSide-t)<0&&this.gotoInner(e,t,!0)}next(){for(;;)if(this.chunkIndex==this.layer.chunk.length){this.from=this.to=1e9,this.value=null;break}else{let e=this.layer.chunkPos[this.chunkIndex],t=this.layer.chunk[this.chunkIndex],n=e+t.from[this.rangeIndex];if(this.from=n,this.to=e+t.to[this.rangeIndex],this.value=t.value[this.rangeIndex],this.setRangeIndex(this.rangeIndex+1),this.minPoint<0||this.value.point&&this.to-this.from>=this.minPoint)break}}setRangeIndex(e){if(e==this.layer.chunk[this.chunkIndex].value.length){if(this.chunkIndex++,this.skip)for(;this.chunkIndex<this.layer.chunk.length&&this.skip.has(this.layer.chunk[this.chunkIndex]);)this.chunkIndex++;this.rangeIndex=0}else this.rangeIndex=e}nextChunk(){this.chunkIndex++,this.rangeIndex=0,this.next()}compare(e){return this.from-e.from||this.startSide-e.startSide||this.rank-e.rank||this.to-e.to||this.endSide-e.endSide}},Tr=class e{constructor(e){this.heap=e}static from(t,n=null,r=-1){let i=[];for(let e=0;e<t.length;e++)for(let a=t[e];!a.isEmpty;a=a.nextLayer)a.maxPoint>=r&&i.push(new wr(a,n,r,e));return i.length==1?i[0]:new e(i)}get startSide(){return this.value?this.value.startSide:0}goto(e,t=-1e9){for(let n of this.heap)n.goto(e,t);for(let e=this.heap.length>>1;e>=0;e--)Er(this.heap,e);return this.next(),this}forward(e,t){for(let n of this.heap)n.forward(e,t);for(let e=this.heap.length>>1;e>=0;e--)Er(this.heap,e);(this.to-e||this.value.endSide-t)<0&&this.next()}next(){if(this.heap.length==0)this.from=this.to=1e9,this.value=null,this.rank=-1;else{let e=this.heap[0];this.from=e.from,this.to=e.to,this.value=e.value,this.rank=e.rank,e.value&&e.next(),Er(this.heap,0)}}};function Er(e,t){for(let n=e[t];;){let r=(t<<1)+1;if(r>=e.length)break;let i=e[r];if(r+1<e.length&&i.compare(e[r+1])>=0&&(i=e[r+1],r++),n.compare(i)<0)break;e[r]=n,e[t]=i,t=r}}var Dr=class{constructor(e,t,n){this.minPoint=n,this.active=[],this.activeTo=[],this.activeRank=[],this.minActive=-1,this.point=null,this.pointFrom=0,this.pointRank=0,this.to=-1e9,this.endSide=0,this.openStart=-1,this.cursor=Tr.from(e,t,n)}goto(e,t=-1e9){return this.cursor.goto(e,t),this.active.length=this.activeTo.length=this.activeRank.length=0,this.minActive=-1,this.to=e,this.endSide=t,this.openStart=-1,this.next(),this}forward(e,t){for(;this.minActive>-1&&(this.activeTo[this.minActive]-e||this.active[this.minActive].endSide-t)<0;)this.removeActive(this.minActive);this.cursor.forward(e,t)}removeActive(e){Ar(this.active,e),Ar(this.activeTo,e),Ar(this.activeRank,e),this.minActive=Mr(this.active,this.activeTo)}addActive(e){let t=0,{value:n,to:r,rank:i}=this.cursor;for(;t<this.activeRank.length&&(i-this.activeRank[t]||r-this.activeTo[t])>0;)t++;jr(this.active,t,n),jr(this.activeTo,t,r),jr(this.activeRank,t,i),e&&jr(e,t,this.cursor.from),this.minActive=Mr(this.active,this.activeTo)}next(){let e=this.to,t=this.point;this.point=null;let n=this.openStart<0?[]:null;for(;;){let r=this.minActive;if(r>-1&&(this.activeTo[r]-this.cursor.from||this.active[r].endSide-this.cursor.startSide)<0){if(this.activeTo[r]>e){this.to=this.activeTo[r],this.endSide=this.active[r].endSide;break}this.removeActive(r),n&&Ar(n,r)}else if(!this.cursor.value){this.to=this.endSide=1e9;break}else if(this.cursor.from>e){this.to=this.cursor.from,this.endSide=this.cursor.startSide;break}else{let e=this.cursor.value;if(!e.point)this.addActive(n),this.cursor.next();else if(t&&this.cursor.to==this.to&&this.cursor.from<this.cursor.to)this.cursor.next();else{this.point=e,this.pointFrom=this.cursor.from,this.pointRank=this.cursor.rank,this.to=this.cursor.to,this.endSide=e.endSide,this.cursor.next(),this.forward(this.to,this.endSide);break}}}if(n){this.openStart=0;for(let t=n.length-1;t>=0&&n[t]<e;t--)this.openStart++}}activeForPoint(e){if(!this.active.length)return this.active;let t=[];for(let n=this.active.length-1;n>=0&&!(this.activeRank[n]<this.pointRank);n--)(this.activeTo[n]>e||this.activeTo[n]==e&&this.active[n].endSide>=this.point.endSide)&&t.push(this.active[n]);return t.reverse()}openEnd(e){let t=0;for(let n=this.activeTo.length-1;n>=0&&this.activeTo[n]>e;n--)t++;return t}};function Or(e,t,n,r,i,a){e.goto(t),n.goto(r);let o=r+i,s=r,c=r-t,l=!!a.boundChange;for(let t=!1;;){let r=e.to+c-n.to,i=r||e.endSide-n.endSide,u=i<0?e.to+c:n.to,d=Math.min(u,o);if(e.point||n.point?(e.point&&n.point&&gr(e.point,n.point)&&kr(e.activeForPoint(e.to),n.activeForPoint(n.to))||a.comparePoint(s,d,e.point,n.point),t=!1):(t&&=(a.boundChange(s),!1),d>s&&!kr(e.active,n.active)&&a.compareRange(s,d,e.active,n.active),l&&d<o&&(r||e.openEnd(u)!=n.openEnd(u))&&(t=!0)),u>o)break;s=u,i<=0&&e.next(),i>=0&&n.next()}}function kr(e,t){if(e.length!=t.length)return!1;for(let n=0;n<e.length;n++)if(e[n]!=t[n]&&!gr(e[n],t[n]))return!1;return!0}function Ar(e,t){for(let n=t,r=e.length-1;n<r;n++)e[n]=e[n+1];e.pop()}function jr(e,t,n){for(let n=e.length-1;n>=t;n--)e[n+1]=e[n];e[t]=n}function Mr(e,t){let n=-1,r=1e9;for(let i=0;i<t.length;i++)(t[i]-r||e[i].endSide-e[n].endSide)<0&&(n=i,r=t[i]);return n}function Nr(e,t,n=e.length){let r=0;for(let i=0;i<n&&i<e.length;)e.charCodeAt(i)==9?(r+=t-r%t,i++):(r++,i=T(e,i));return r}function Pr(e,t,n,r){for(let r=0,i=0;;){if(i>=t)return r;if(r==e.length)break;i+=e.charCodeAt(r)==9?n-i%n:1,r=T(e,r)}return r===!0?-1:e.length}for(var Fr=`ͼ`,Ir=typeof Symbol>`u`?`__ͼ`:Symbol.for(Fr),Lr=typeof Symbol>`u`?`__styleSet`+Math.floor(Math.random()*1e8):Symbol(`styleSet`),Rr=typeof globalThis<`u`?globalThis:typeof window<`u`?window:{},zr=class{constructor(e,t){this.rules=[];let{finish:n}=t||{};function r(e){return/^@/.test(e)?[e]:e.split(/,\s*/)}function i(e,t,a,o){let s=[],c=/^@(\w+)\b/.exec(e[0]),l=c&&c[1]==`keyframes`;if(c&&t==null)return a.push(e[0]+`;`);for(let n in t){let o=t[n];if(/&/.test(n))i(n.split(/,\s*/).map(t=>e.map(e=>t.replace(/&/,e))).reduce((e,t)=>e.concat(t)),o,a);else if(o&&typeof o==`object`){if(!c)throw RangeError(`The value of a property (`+n+`) should be a primitive value.`);i(r(n),o,s,l)}else o!=null&&s.push(n.replace(/_.*/,``).replace(/[A-Z]/g,e=>`-`+e.toLowerCase())+`: `+o+`;`)}(s.length||l)&&a.push((n&&!c&&!o?e.map(n):e).join(`, `)+` {`+s.join(` `)+`}`)}for(let t in e)i(r(t),e[t],this.rules)}getRules(){return this.rules.join(`
`)}static newName(){let e=Rr[Ir]||1;return Rr[Ir]=e+1,Fr+e.toString(36)}static mount(e,t,n){let r=e[Lr],i=n&&n.nonce;r?i&&r.setNonce(i):r=new Vr(e,i),r.mount(Array.isArray(t)?t:[t],e)}},Br=new Map,Vr=class{constructor(e,t){let n=e.ownerDocument||e,r=n.defaultView;if(!e.head&&e.adoptedStyleSheets&&r.CSSStyleSheet){let t=Br.get(n);if(t)return e[Lr]=t;this.sheet=new r.CSSStyleSheet,Br.set(n,this)}else this.styleTag=n.createElement(`style`),t&&this.styleTag.setAttribute(`nonce`,t);this.modules=[],e[Lr]=this}mount(e,t){let n=this.sheet,r=0,i=0,a=!1;for(let t=0;t<e.length;t++){let o=e[t],s=this.modules.indexOf(o);if(s<i&&s>-1&&(this.modules.splice(s,1),a=!0,i--,s=-1),s==-1){if(this.modules.splice(i++,0,o),a=!0,n)for(let e=0;e<o.rules.length;e++)n.insertRule(o.rules[e],r++)}else{for(;i<s;)r+=this.modules[i++].rules.length;r+=o.rules.length,i++}}if(n)t.adoptedStyleSheets.indexOf(this.sheet)<0&&(t.adoptedStyleSheets=[this.sheet,...t.adoptedStyleSheets]);else{if(a){let e=``;for(let t=0;t<this.modules.length;t++)e+=this.modules[t].getRules()+`
`;this.styleTag.textContent=e}let e=t.head||t;this.styleTag.parentNode!=e&&e.insertBefore(this.styleTag,e.firstChild)}}setNonce(e){this.styleTag&&this.styleTag.getAttribute(`nonce`)!=e&&this.styleTag.setAttribute(`nonce`,e)}},Hr={8:`Backspace`,9:`Tab`,10:`Enter`,12:`NumLock`,13:`Enter`,16:`Shift`,17:`Control`,18:`Alt`,20:`CapsLock`,27:`Escape`,32:` `,33:`PageUp`,34:`PageDown`,35:`End`,36:`Home`,37:`ArrowLeft`,38:`ArrowUp`,39:`ArrowRight`,40:`ArrowDown`,44:`PrintScreen`,45:`Insert`,46:`Delete`,59:`;`,61:`=`,91:`Meta`,92:`Meta`,106:`*`,107:`+`,108:`,`,109:`-`,110:`.`,111:`/`,144:`NumLock`,145:`ScrollLock`,160:`Shift`,161:`Shift`,162:`Control`,163:`Control`,164:`Alt`,165:`Alt`,173:`-`,186:`;`,187:`=`,188:`,`,189:`-`,190:`.`,191:`/`,192:"`",219:`[`,220:`\\`,221:`]`,222:`'`},Ur={48:`)`,49:`!`,50:`@`,51:`#`,52:`$`,53:`%`,54:`^`,55:`&`,56:`*`,57:`(`,59:`:`,61:`+`,173:`_`,186:`:`,187:`+`,188:`<`,189:`_`,190:`>`,191:`?`,192:`~`,219:`{`,220:`|`,221:`}`,222:`"`},Wr=typeof navigator<`u`&&/Mac/.test(navigator.platform),Gr=typeof navigator<`u`&&/MSIE \d|Trident\/(?:[7-9]|\d{2,})\..*rv:(\d+)/.exec(navigator.userAgent),Kr=0;Kr<10;Kr++)Hr[48+Kr]=Hr[96+Kr]=String(Kr);for(var Kr=1;Kr<=24;Kr++)Hr[Kr+111]=`F`+Kr;for(var Kr=65;Kr<=90;Kr++)Hr[Kr]=String.fromCharCode(Kr+32),Ur[Kr]=String.fromCharCode(Kr);for(var qr in Hr)Ur.hasOwnProperty(qr)||(Ur[qr]=Hr[qr]);function Jr(e){var t=!(Wr&&e.metaKey&&e.shiftKey&&!e.ctrlKey&&!e.altKey||Gr&&e.shiftKey&&e.key&&e.key.length==1||e.key==`Unidentified`)&&e.key||(e.shiftKey?Ur:Hr)[e.keyCode]||e.key||`Unidentified`;return t==`Esc`&&(t=`Escape`),t==`Del`&&(t=`Delete`),t==`Left`&&(t=`ArrowLeft`),t==`Up`&&(t=`ArrowUp`),t==`Right`&&(t=`ArrowRight`),t==`Down`&&(t=`ArrowDown`),t}function P(){var e=arguments[0];typeof e==`string`&&(e=document.createElement(e));var t=1,n=arguments[1];if(n&&typeof n==`object`&&n.nodeType==null&&!Array.isArray(n)){for(var r in n)if(Object.prototype.hasOwnProperty.call(n,r)){var i=n[r];typeof i==`string`?e.setAttribute(r,i):i!=null&&(e[r]=i)}t++}for(;t<arguments.length;t++)Yr(e,arguments[t]);return e}function Yr(e,t){if(typeof t==`string`)e.appendChild(document.createTextNode(t));else if(t!=null){if(t.nodeType!=null)e.appendChild(t);else if(Array.isArray(t))for(var n=0;n<t.length;n++)Yr(e,t[n]);else throw RangeError(`Unsupported child node: `+t)}}var Xr=typeof navigator<`u`?navigator:{userAgent:``,vendor:``,platform:``},Zr=typeof document<`u`?document:{documentElement:{style:{}}},Qr=/Edge\/(\d+)/.exec(Xr.userAgent),$r=/MSIE \d/.test(Xr.userAgent),ei=/Trident\/(?:[7-9]|\d{2,})\..*rv:(\d+)/.exec(Xr.userAgent),ti=!!($r||ei||Qr),ni=!ti&&/gecko\/(\d+)/i.test(Xr.userAgent),ri=!ti&&/Chrome\/(\d+)/.exec(Xr.userAgent),ii=`webkitFontSmoothing`in Zr.documentElement.style,ai=!ti&&/Apple Computer/.test(Xr.vendor),oi=ai&&(/Mobile\/\w+/.test(Xr.userAgent)||Xr.maxTouchPoints>2),F={mac:oi||/Mac/.test(Xr.platform),windows:/Win/.test(Xr.platform),linux:/Linux|X11/.test(Xr.platform),ie:ti,ie_version:$r?Zr.documentMode||6:ei?+ei[1]:Qr?+Qr[1]:0,gecko:ni,gecko_version:ni?+(/Firefox\/(\d+)/.exec(Xr.userAgent)||[0,0])[1]:0,chrome:!!ri,chrome_version:ri?+ri[1]:0,ios:oi,android:/Android\b/.test(Xr.userAgent),webkit:ii,webkit_version:ii?+(/\bAppleWebKit\/(\d+)/.exec(Xr.userAgent)||[0,0])[1]:0,safari:ai,safari_version:ai?+(/\bVersion\/(\d+(\.\d+)?)/.exec(Xr.userAgent)||[0,0])[1]:0,tabSize:Zr.documentElement.style.tabSize==null?`-moz-tab-size`:`tab-size`};function si(e,t){for(let n in e)n==`class`&&t.class?t.class+=` `+e.class:n==`style`&&t.style?t.style+=`;`+e.style:t[n]=e[n];return t}var ci=Object.create(null);function li(e,t,n){if(e==t)return!0;e||=ci,t||=ci;let r=Object.keys(e),i=Object.keys(t);if(r.length-0!=i.length-0)return!1;for(let a of r)if(a!=n&&(i.indexOf(a)==-1||e[a]!==t[a]))return!1;return!0}function ui(e,t){for(let n=e.attributes.length-1;n>=0;n--){let r=e.attributes[n].name;t[r]??e.removeAttribute(r)}for(let n in t){let r=t[n];n==`style`?e.style.cssText=r:e.getAttribute(n)!=r&&e.setAttribute(n,r)}}function di(e,t,n){let r=!1;if(t)for(let i in t)n&&i in n||(r=!0,i==`style`?e.style.cssText=``:e.removeAttribute(i));if(n)for(let i in n)t&&t[i]==n[i]||(r=!0,i==`style`?e.style.cssText=n[i]:e.setAttribute(i,n[i]));return r}function fi(e){let t=Object.create(null);for(let n=0;n<e.attributes.length;n++){let r=e.attributes[n];t[r.name]=r.value}return t}var pi=class{eq(e){return!1}updateDOM(e,t,n){return!1}compare(e){return this==e||this.constructor==e.constructor&&this.eq(e)}get estimatedHeight(){return-1}get lineBreaks(){return 0}ignoreEvent(e){return!0}coordsAt(e,t,n){return null}get isHidden(){return!1}get editable(){return!1}destroy(e){}},I=(function(e){return e[e.Text=0]=`Text`,e[e.WidgetBefore=1]=`WidgetBefore`,e[e.WidgetAfter=2]=`WidgetAfter`,e[e.WidgetRange=3]=`WidgetRange`,e})(I||={}),L=class extends hr{constructor(e,t,n,r){super(),this.startSide=e,this.endSide=t,this.widget=n,this.spec=r}get heightRelevant(){return!1}static mark(e){return new mi(e)}static widget(e){let t=Math.max(-1e4,Math.min(1e4,e.side||0)),n=!!e.block;return t+=n&&!e.inlineOrder?t>0?3e8:-4e8:t>0?1e8:-1e8,new gi(e,t,t,n,e.widget||null,!1)}static replace(e){let t=!!e.block,n,r;if(e.isBlockGap)n=-5e8,r=4e8;else{let{start:i,end:a}=_i(e,t);n=(i?t?-3e8:-1:5e8)-1,r=(a?t?2e8:1:-6e8)+1}return new gi(e,n,r,t,e.widget||null,!0)}static line(e){return new hi(e)}static set(e,t=!1){return N.of(e,t)}hasHeight(){return this.widget?this.widget.estimatedHeight>-1:!1}};L.none=N.empty;var mi=class e extends L{constructor(e){let{start:t,end:n}=_i(e);super(t?-1:5e8,n?1:-6e8,null,e),this.tagName=e.tagName||`span`,this.attrs=e.class&&e.attributes?si(e.attributes,{class:e.class}):e.class?{class:e.class}:e.attributes||ci}eq(t){return this==t||t instanceof e&&this.tagName==t.tagName&&li(this.attrs,t.attrs)}range(e,t=e){if(e>=t)throw RangeError(`Mark decorations may not be empty`);return super.range(e,t)}};mi.prototype.point=!1;var hi=class e extends L{constructor(e){super(-2e8,-2e8,null,e)}eq(t){return t instanceof e&&this.spec.class==t.spec.class&&li(this.spec.attributes,t.spec.attributes)}range(e,t=e){if(t!=e)throw RangeError(`Line decoration ranges must be zero-length`);return super.range(e,t)}};hi.prototype.mapMode=E.TrackBefore,hi.prototype.point=!0;var gi=class e extends L{constructor(e,t,n,r,i,a){super(t,n,i,e),this.block=r,this.isReplace=a,this.mapMode=r?t<=0?E.TrackBefore:E.TrackAfter:E.TrackDel}get type(){return this.startSide==this.endSide?this.startSide<=0?I.WidgetBefore:I.WidgetAfter:I.WidgetRange}get heightRelevant(){return this.block||!!this.widget&&(this.widget.estimatedHeight>=5||this.widget.lineBreaks>0)}eq(t){return t instanceof e&&vi(this.widget,t.widget)&&this.block==t.block&&this.startSide==t.startSide&&this.endSide==t.endSide}range(e,t=e){if(this.isReplace&&(e>t||e==t&&this.startSide>0&&this.endSide<=0))throw RangeError(`Invalid range for replacement decoration`);if(!this.isReplace&&t!=e)throw RangeError(`Widget decorations can only have zero-length ranges`);return super.range(e,t)}};gi.prototype.point=!0;function _i(e,t=!1){let{inclusiveStart:n,inclusiveEnd:r}=e;return n??=e.inclusive,r??=e.inclusive,{start:n??t,end:r??t}}function vi(e,t){return e==t||!!(e&&t&&e.compare(t))}function yi(e,t,n,r=0){let i=n.length-1;i>=0&&n[i]+r>=e?n[i]=Math.max(n[i],t):n.push(e,t)}var bi=class e extends hr{constructor(e,t,n){super(),this.tagName=e,this.attributes=t,this.rank=n}eq(t){return t==this||t instanceof e&&this.tagName==t.tagName&&li(this.attributes,t.attributes)}static create(t){return new e(t.tagName,t.attributes||ci,t.rank==null?50:Math.max(0,Math.min(t.rank,100)))}static set(e,t=!1){return N.of(e,t)}};bi.prototype.startSide=bi.prototype.endSide=-1;var R=e=>e.nodeType==1,xi=e=>e.nodeType==3;function Si(e){let t;return t=e.nodeType==11?e.getSelection?e:e.ownerDocument:e,t.getSelection()}function Ci(e,t){return t?e==t||e.contains(t.nodeType==1?t:t.parentNode):!1}function wi(e,t){if(!t.anchorNode)return!1;try{return Ci(e,t.anchorNode)}catch{return!1}}function Ti(e){return xi(e)?Hi(e,0,e.nodeValue.length).getClientRects():R(e)?e.getClientRects():[]}function Ei(e,t,n,r){return n?ki(e,t,n,r,-1)||ki(e,t,n,r,1):!1}function Di(e){for(var t=0;;t++)if(e=e.previousSibling,!e)return t}function Oi(e){return R(e)&&/^(DIV|P|LI|UL|OL|BLOCKQUOTE|DD|DT|H\d|SECTION|PRE)$/.test(e.nodeName)}function ki(e,t,n,r,i){for(;;){if(e==n&&t==r)return!0;if(t==(i<0?0:Ai(e))){if(e.nodeName==`DIV`)return!1;let n=e.parentNode;if(!n||!R(n))return!1;t=Di(e)+(i<0?0:1),e=n}else if(R(e)){if(e=e.childNodes[t+(i<0?-1:0)],R(e)&&(e.nodeName==`IMG`||e.nodeName==`BR`||e.contentEditable==`false`))return!1;t=i<0?Ai(e):0}else return!1}}function Ai(e){return xi(e)?e.nodeValue.length:e.childNodes.length}function ji(e,t){let{left:n,right:r}=e;if(n==r)return e;let i=t?n:r;return{left:i,right:i,top:e.top,bottom:e.bottom}}function Mi(e){let t=e.visualViewport;return t?{left:0,right:t.width,top:0,bottom:t.height}:{left:0,right:e.innerWidth,top:0,bottom:e.innerHeight}}function Ni(e,t){let n=t.width/e.offsetWidth,r=t.height/e.offsetHeight;return(n>.995&&n<1.005||!isFinite(n)||Math.abs(t.width-e.offsetWidth)<1)&&(n=1),(r>.995&&r<1.005||!isFinite(r)||Math.abs(t.height-e.offsetHeight)<1)&&(r=1),{scaleX:n,scaleY:r}}function Pi(e,t,n,r,i,a,o,s){let c=e.ownerDocument,l=c.defaultView||window;for(let u=e,d=!1;u&&!d;)if(R(u)){let e,f=u==c.body,p=1,m=1,h=!0,g=!0;if(f)e=Mi(l);else{let t=getComputedStyle(u);if(/^(fixed|sticky)$/.test(t.position)&&(d=!0),(u.scrollHeight<=u.clientHeight||!/auto|scroll/.test(t.overflowY))&&(g=!1),(u.scrollWidth<=u.clientWidth||!/auto|scroll/.test(t.overflowX))&&(h=!1),!h&&!g){u=u.assignedSlot||u.parentNode;continue}let n=u.getBoundingClientRect();({scaleX:p,scaleY:m}=Ni(u,n)),e={left:n.left,right:n.left+u.clientWidth*p,top:n.top,bottom:n.top+u.clientHeight*m}}let _=0,v=0;if(g){if(i==`nearest`)t.top<e.top+o?(v=t.top-(e.top+o),n>0&&t.bottom>e.bottom+v&&(v=t.bottom-e.bottom+o)):t.bottom>e.bottom-o&&(v=t.bottom-e.bottom+o,n<0&&t.top-v<e.top&&(v=t.top-(e.top+o)));else{let r=t.bottom-t.top,a=e.bottom-e.top;v=(i==`center`&&r<=a?t.top+r/2-a/2:i==`start`||i==`center`&&n<0?t.top-o:t.bottom-a+o)-e.top}}if(h&&(r==`nearest`?t.left<e.left+a?(_=t.left-(e.left+a),n>0&&t.right>e.right+_&&(_=t.right-e.right+a)):t.right>e.right-a&&(_=t.right-e.right+a,n<0&&t.left<e.left+_&&(_=t.left-(e.left+a))):_=(r==`center`?t.left+(t.right-t.left)/2-(e.right-e.left)/2:r==`start`==s?t.left-a:t.right-(e.right-e.left)+a)-e.left),_||v){if(f)l.scrollBy(_,v);else{let e=0,n=0;if(v){let e=u.scrollTop;u.scrollTop+=v/m,n=(u.scrollTop-e)*m}if(_){let t=u.scrollLeft;u.scrollLeft+=_/p,e=(u.scrollLeft-t)*p}t={left:t.left-e,top:t.top-n,right:t.right-e,bottom:t.bottom-n},e&&Math.abs(e-_)<1&&(r=`nearest`),n&&Math.abs(n-v)<1&&(i=`nearest`)}}if(f)break;(t.top<e.top||t.bottom>e.bottom||t.left<e.left||t.right>e.right)&&(t={left:Math.max(t.left,e.left),right:Math.min(t.right,e.right),top:Math.max(t.top,e.top),bottom:Math.min(t.bottom,e.bottom)}),u=u.assignedSlot||u.parentNode}else if(u.nodeType==11)u=u.host;else break}function Fi(e,t=!0){let n=e.ownerDocument,r=null,i=null;for(let a=e.parentNode;a&&!(a==n.body||(!t||r)&&i);)if(R(a))!i&&a.scrollHeight>a.clientHeight&&/scroll|auto/.test(getComputedStyle(a).overflowY)&&(i=a),t&&!r&&a.scrollWidth>a.clientWidth&&/scroll|auto/.test(getComputedStyle(a).overflowX)&&(r=a),a=a.assignedSlot||a.parentNode;else if(a.nodeType==11)a=a.host;else break;return{x:r,y:i}}var Ii=class{constructor(){this.anchorNode=null,this.anchorOffset=0,this.focusNode=null,this.focusOffset=0}eq(e){return this.anchorNode==e.anchorNode&&this.anchorOffset==e.anchorOffset&&this.focusNode==e.focusNode&&this.focusOffset==e.focusOffset}setRange(e){let{anchorNode:t,focusNode:n}=e;this.set(t,Math.min(e.anchorOffset,t?Ai(t):0),n,Math.min(e.focusOffset,n?Ai(n):0))}set(e,t,n,r){this.anchorNode=e,this.anchorOffset=t,this.focusNode=n,this.focusOffset=r}};function Li(e){let t=[];for(let n=e;n;n=n.nodeType==11?n.host:n.parentNode)R(n)&&t.push({node:n,left:n.scrollLeft,top:n.scrollTop});return t}function Ri(e,t=!0){for(let{node:n,left:r,top:i}of e)t&&n.scrollTop!=i&&(n.scrollTop=i),n.scrollLeft!=r&&(n.scrollLeft=r)}var zi=null;F.safari&&F.safari_version>=26&&(zi=!1);function Bi(e){if(e.setActive)return e.setActive();if(zi)return e.focus(zi);let t=Li(e);e.focus(zi==null?{get preventScroll(){return zi={preventScroll:!0},!0}}:void 0),zi||(zi=!1,Ri(t))}var Vi;function Hi(e,t,n=t){let r=Vi||=document.createRange();return r.setEnd(e,n),r.setStart(e,t),r}function Ui(e,t,n,r){let i={key:t,code:t,keyCode:n,which:n,cancelable:!0};r&&({altKey:i.altKey,ctrlKey:i.ctrlKey,shiftKey:i.shiftKey,metaKey:i.metaKey}=r);let a=new KeyboardEvent(`keydown`,i);a.synthetic=!0,e.dispatchEvent(a);let o=new KeyboardEvent(`keyup`,i);return o.synthetic=!0,e.dispatchEvent(o),a.defaultPrevented||o.defaultPrevented}function Wi(e){for(;e;){if(e&&(e.nodeType==9||e.nodeType==11&&e.host))return e;e=e.assignedSlot||e.parentNode}return null}function Gi(e,t){let n=t.focusNode,r=t.focusOffset;if(!n||t.anchorNode!=n||t.anchorOffset!=r)return!1;for(r=Math.min(r,Ai(n));;)if(r){if(!R(n))return!1;let e=n.childNodes[r-1];e.contentEditable==`false`?r--:(n=e,r=Ai(n))}else if(n==e)return!0;else r=Di(n),n=n.parentNode}function Ki(e){return e instanceof Window?e.pageYOffset>Math.max(0,e.document.documentElement.scrollHeight-e.innerHeight-4):e.scrollTop>Math.max(1,e.scrollHeight-e.clientHeight-4)}function qi(e,t){for(let n=e,r=t;;)if(xi(n)&&r>0)return{node:n,offset:r};else if(R(n)&&r>0){if(n.contentEditable==`false`)return null;n=n.childNodes[r-1],r=Ai(n)}else if(n.parentNode&&!Oi(n))r=Di(n),n=n.parentNode;else return null}function Ji(e,t){for(let n=e,r=t;;)if(xi(n)&&r<n.nodeValue.length)return{node:n,offset:r};else if(R(n)&&r<n.childNodes.length){if(n.contentEditable==`false`)return null;n=n.childNodes[r],r=0}else if(n.parentNode&&!Oi(n))r=Di(n)+1,n=n.parentNode;else return null}var Yi=class e{constructor(e,t,n=!0){this.node=e,this.offset=t,this.precise=n}static before(t,n){return new e(t.parentNode,Di(t),n)}static after(t,n){return new e(t.parentNode,Di(t)+1,n)}},z=(function(e){return e[e.LTR=0]=`LTR`,e[e.RTL=1]=`RTL`,e})(z||={}),Xi=z.LTR,Zi=z.RTL;function Qi(e){let t=[];for(let n=0;n<e.length;n++)t.push(1<<e[n]);return t}var $i=Qi(`88888888888888888888888888888888888666888888787833333333337888888000000000000000000000000008888880000000000000000000000000088888888888888888888888888888888888887866668888088888663380888308888800000000000000000000000800000000000000000000000000000008`),ea=Qi(`4444448826627288999999999992222222222222222222222222222222222222222222222229999999999999999999994444444444644222822222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222222999999949999999229989999223333333333`),ta=Object.create(null),na=[];for(let e of[`()`,`[]`,`{}`]){let t=e.charCodeAt(0),n=e.charCodeAt(1);ta[t]=n,ta[n]=-t}function ra(e){return e<=247?$i[e]:1424<=e&&e<=1524?2:1536<=e&&e<=1785?ea[e-1536]:1774<=e&&e<=2220?4:8192<=e&&e<=8204?256:64336<=e&&e<=65023?4:1}var ia=/[\u0590-\u05f4\u0600-\u06ff\u0700-\u08ac\ufb50-\ufdff]/,aa=class{get dir(){return this.level%2?Zi:Xi}constructor(e,t,n){this.from=e,this.to=t,this.level=n}side(e,t){return this.dir==t==e?this.to:this.from}forward(e,t){return e==(this.dir==t)}static find(e,t,n,r){let i=-1;for(let a=0;a<e.length;a++){let o=e[a];if(o.from<=t&&o.to>=t){if(o.level==n)return a;(i<0||(r==0?e[i].level>o.level:r<0?o.from<t:o.to>t))&&(i=a)}}if(i<0)throw RangeError(`Index out of range`);return i}};function oa(e,t){if(e.length!=t.length)return!1;for(let n=0;n<e.length;n++){let r=e[n],i=t[n];if(r.from!=i.from||r.to!=i.to||r.direction!=i.direction||!oa(r.inner,i.inner))return!1}return!0}var B=[];function sa(e,t,n,r,i){for(let a=0;a<=r.length;a++){let o=a?r[a-1].to:t,s=a<r.length?r[a].from:n,c=a?256:i;for(let t=o,n=c,r=c;t<s;t++){let i=ra(e.charCodeAt(t));i==512?i=n:i==8&&r==4&&(i=16),B[t]=i==4?2:i,i&7&&(r=i),n=i}for(let e=o,t=c,r=c;e<s;e++){let i=B[e];if(i==128)e<s-1&&t==B[e+1]&&t&24?i=B[e]=t:B[e]=256;else if(i==64){let i=e+1;for(;i<s&&B[i]==64;)i++;let a=e&&t==8||i<n&&B[i]==8?r==1?1:8:256;for(let t=e;t<i;t++)B[t]=a;e=i-1}else i==8&&r==1&&(B[e]=1);t=i,i&7&&(r=i)}}}function ca(e,t,n,r,i){let a=i==1?2:1;for(let o=0,s=0,c=0;o<=r.length;o++){let l=o?r[o-1].to:t,u=o<r.length?r[o].from:n;for(let t=l,n,r,o;t<u;t++)if(r=ta[n=e.charCodeAt(t)]){if(r<0){for(let e=s-3;e>=0;e-=3)if(na[e+1]==-r){let n=na[e+2],r=n&2?i:n&4?n&1?a:i:0;r&&(B[t]=B[na[e]]=r),s=e;break}}else if(na.length==189)break;else na[s++]=t,na[s++]=n,na[s++]=c}else if((o=B[t])==2||o==1){let e=o==i;c=+!e;for(let t=s-3;t>=0;t-=3){let n=na[t+2];if(n&2)break;if(e)na[t+2]|=2;else{if(n&4)break;na[t+2]|=4}}}}}function la(e,t,n,r){for(let i=0,a=r;i<=n.length;i++){let o=i?n[i-1].to:e,s=i<n.length?n[i].from:t;for(let c=o;c<s;){let o=B[c];if(o==256){let o=c+1;for(;;)if(o==s){if(i==n.length)break;o=n[i++].to,s=i<n.length?n[i].from:t}else if(B[o]==256)o++;else break;let l=a==1,u=l==((o<t?B[o]:r)==1)?l?1:2:r;for(let t=o,r=i,a=r?n[r-1].to:e;t>c;)t==a&&(t=n[--r].from,a=r?n[r-1].to:e),B[--t]=u;c=o}else a=o,c++}}}function ua(e,t,n,r,i,a,o){let s=r%2?2:1;if(r%2==i%2)for(let c=t,l=0;c<n;){let t=!0,u=!1;if(l==a.length||c<a[l].from){let e=B[c];e!=s&&(t=!1,u=e==16)}let d=!t&&s==1?[]:null,f=t?r:r+1,p=c;run:for(;;)if(l<a.length&&p==a[l].from){if(u)break run;let m=a[l];if(!t)for(let e=m.to,t=l+1;;){if(e==n)break run;if(t<a.length&&a[t].from==e)e=a[t++].to;else if(B[e]==s)break run;else break}l++,d?d.push(m):(m.from>c&&o.push(new aa(c,m.from,f)),da(e,m.direction==Xi==!(f%2)?r:r+1,i,m.inner,m.from,m.to,o),c=m.to),p=m.to}else if(p==n||(t?B[p]!=s:B[p]==s))break;else p++;d?ua(e,c,p,r+1,i,d,o):c<p&&o.push(new aa(c,p,f)),c=p}else for(let c=n,l=a.length;c>t;){let n=!0,u=!1;if(!l||c>a[l-1].to){let e=B[c-1];e!=s&&(n=!1,u=e==16)}let d=!n&&s==1?[]:null,f=n?r:r+1,p=c;run:for(;;)if(l&&p==a[l-1].to){if(u)break run;let m=a[--l];if(!n)for(let e=m.from,n=l;;){if(e==t)break run;if(n&&a[n-1].to==e)e=a[--n].from;else if(B[e-1]==s)break run;else break}d?d.push(m):(m.to<c&&o.push(new aa(m.to,c,f)),da(e,m.direction==Xi==!(f%2)?r:r+1,i,m.inner,m.from,m.to,o),c=m.from),p=m.from}else if(p==t||(n?B[p-1]!=s:B[p-1]==s))break;else p--;d?ua(e,p,c,r+1,i,d,o):p<c&&o.push(new aa(p,c,f)),c=p}}function da(e,t,n,r,i,a,o){let s=t%2?2:1;sa(e,i,a,r,s),ca(e,i,a,r,s),la(i,a,r,s),ua(e,i,a,t,n,r,o)}function fa(e,t,n){if(!e)return[new aa(0,0,+(t==Zi))];if(t==Xi&&!n.length&&!ia.test(e))return pa(e.length);if(n.length)for(;e.length>B.length;)B[B.length]=256;let r=[],i=t==Xi?0:1;return da(e,i,i,n,0,e.length,r),r}function pa(e){return[new aa(0,e,0)]}var ma=``;function ha(e,t,n,r,i){if(!e.length)return null;let a=r.head-e.from,o;if(r.head==e.from&&r.assoc<0){if(!i)return null;a=t[o=0].side(!1,n)}else if(r.head==e.to&&r.assoc>0){if(i)return null;a=t[o=t.length-1].side(!0,n)}else o=aa.find(t,a,r.bidiLevel??-1,r.assoc);let s=t[o],c=s.side(i,n);if(a==c){let e=o+=i?1:-1;if(e<0||e>=t.length)return null;s=t[o=e],a=s.side(!i,n),c=s.side(i,n)}let l=T(e.text,a,s.forward(i,n));(l<s.from||l>s.to)&&(l=c),ma=e.text.slice(Math.min(a,l),Math.max(a,l));let u=o==(i?t.length-1:0)?null:t[o+(i?1:-1)];if(l==c){if(!u)return i?O.cursor(e.to,1):O.cursor(e.from,-1);if(u.level+ +!i<s.level)return O.cursor(u.side(!i,n)+e.from,u.forward(i,n)?1:-1,u.level)}return O.cursor(l+e.from,s.forward(i,n)?-1:1,s.level)}function ga(e,t,n){for(let r=t;r<n;r++){let t=ra(e.charCodeAt(r));if(t==1)return Xi;if(t==2||t==4)return Zi}}var _a=k.define(),va=k.define(),ya=k.define(),ba=k.define(),xa=k.define(),Sa=k.define(),Ca=k.define(),wa=k.define(),Ta=k.define(),Ea=k.define({combine:e=>e.some(e=>e)}),Da=k.define({combine:e=>e.some(e=>e)}),Oa=k.define(),ka=class e{constructor(e,t,n,r,i,a=!1){this.range=e,this.y=t,this.x=n,this.yMargin=r,this.xMargin=i,this.isSnapshot=a}map(t){return t.empty?this:new e(this.range.map(t),this.y,this.x,this.yMargin,this.xMargin,this.isSnapshot)}clip(t){return this.range.to<=t.doc.length?this:new e(O.cursor(t.doc.length),this.y,this.x,this.yMargin,this.xMargin,this.isSnapshot)}},Aa=A.define({map:(e,t)=>e.map(t)}),ja=A.define();function Ma(e,t,n){let r=e.facet(ba);r.length?r[0](t):window.onerror&&window.onerror(String(t),n,void 0,void 0,t)||(n?console.error(n+`:`,t):console.error(t))}var Na=k.define({combine:e=>!e.length||e[0]}),Pa=0,Fa=k.define({combine(e){return e.filter((t,n)=>{for(let r=0;r<n;r++)if(e[r].plugin==t.plugin)return!1;return!0})}}),V=class e{constructor(e,t,n,r,i){this.id=e,this.create=t,this.domEventHandlers=n,this.domEventObservers=r,this.baseExtensions=i(this),this.extension=this.baseExtensions.concat(Fa.of({plugin:this,arg:void 0}))}of(e){return this.baseExtensions.concat(Fa.of({plugin:this,arg:e}))}static define(t,n){let{eventHandlers:r,eventObservers:i,provide:a,decorations:o}=n||{};return new e(Pa++,t,r,i,e=>{let t=[];return o&&t.push(za.of(t=>{let n=t.plugin(e);return n?o(n):L.none})),a&&t.push(a(e)),t})}static fromClass(t,n){return e.define((e,n)=>new t(e,n),n)}},Ia=class{constructor(e){this.spec=e,this.mustUpdate=null,this.value=null}get plugin(){return this.spec&&this.spec.plugin}update(e){if(!this.value){if(this.spec)try{this.value=this.spec.plugin.create(e,this.spec.arg)}catch(t){Ma(e.state,t,`CodeMirror plugin crashed`),this.deactivate()}}else if(this.mustUpdate){let e=this.mustUpdate;if(this.mustUpdate=null,this.value.update)try{this.value.update(e)}catch(t){if(Ma(e.state,t,`CodeMirror plugin crashed`),this.value.destroy)try{this.value.destroy()}catch{}this.deactivate()}}return this}destroy(e){if(this.value?.destroy)try{this.value.destroy()}catch(t){Ma(e.state,t,`CodeMirror plugin crashed`)}}deactivate(){this.spec=this.value=null}},La=k.define(),Ra=k.define(),za=k.define(),Ba=k.define(),Va=k.define(),Ha=k.define(),Ua=k.define();function Wa(e,t){let n=e.state.facet(Ua);if(!n.length)return n;let r=n.map(t=>t instanceof Function?t(e):t),i=[];return N.spans(r,t.from,t.to,{point(){},span(e,n,r,a){let o=e-t.from,s=n-t.from,c=i;for(let e=r.length-1;e>=0;e--,a--){let t=r[e].spec.bidiIsolate,n;if(a>0&&c.length&&(n=c[c.length-1]).to==o&&n.direction==t)n.to=s,c=n.inner;else{let e={from:o,to:s,direction:t,inner:[]};c.push(e),c=e.inner}}}}),Ga(t.text,i)}function Ga(e,t){for(let n of t){if(n.direction==null){for(let t=n.from,r=0;t<n.to;r++){let i=r<n.inner.length?n.inner[r]:null,a=ga(e,t,i?i.from:n.to);if(a){n.direction=a;break}if(!i)break;t=i.to}n.direction??=z.LTR}Ga(e,n.inner)}return t}var Ka=k.define();function qa(e){let t=0,n=0,r=0,i=0;for(let a of e.state.facet(Ka)){let o=a(e);o&&(o.left!=null&&(t=Math.max(t,o.left)),o.right!=null&&(n=Math.max(n,o.right)),o.top!=null&&(r=Math.max(r,o.top)),o.bottom!=null&&(i=Math.max(i,o.bottom)))}return{left:t,right:n,top:r,bottom:i}}var Ja=k.define(),Ya=class e{constructor(e,t,n,r){this.fromA=e,this.toA=t,this.fromB=n,this.toB=r}join(t){return new e(Math.min(this.fromA,t.fromA),Math.max(this.toA,t.toA),Math.min(this.fromB,t.fromB),Math.max(this.toB,t.toB))}addToSet(e){let t=e.length,n=this;for(;t>0;t--){let r=e[t-1];if(!(r.fromA>n.toA)){if(r.toA<n.fromA)break;n=n.join(r),e.splice(t-1,1)}}return e.splice(t,0,n),e}static extendWithRanges(t,n){if(n.length==0)return t;let r=[];for(let i=0,a=0,o=0;;){let s=i<t.length?t[i].fromB:1e9,c=a<n.length?n[a]:1e9,l=Math.min(s,c);if(l==1e9)break;let u=l+o,d=l,f=u;for(;;)if(a<n.length&&n[a]<=d){let e=n[a+1];a+=2,d=Math.max(d,e);for(let e=i;e<t.length&&t[e].fromB<=d;e++)o=t[e].toA-t[e].toB;f=Math.max(f,e+o)}else if(i<t.length&&t[i].fromB<=d){let e=t[i++];d=Math.max(d,e.toB),f=Math.max(f,e.toA),o=e.toA-e.toB}else break;r.push(new e(u,f,l,d))}return r}},Xa=class e{constructor(e,t,n){this.view=e,this.state=t,this.transactions=n,this.flags=0,this.startState=e.state,this.changes=yn.empty(this.startState.doc.length);for(let e of n)this.changes=this.changes.compose(e.changes);let r=[];this.changes.iterChangedRanges((e,t,n,i)=>r.push(new Ya(e,t,n,i))),this.changedRanges=r}static create(t,n,r){return new e(t,n,r)}get viewportChanged(){return(this.flags&4)>0}get viewportMoved(){return(this.flags&8)>0}get heightChanged(){return(this.flags&2)>0}get geometryChanged(){return this.docChanged||(this.flags&18)>0}get focusChanged(){return(this.flags&1)>0}get docChanged(){return!this.changes.empty}get selectionSet(){return this.transactions.some(e=>e.selection)}get empty(){return this.flags==0&&this.transactions.length==0}},Za=[],H=class{constructor(e,t,n=0){this.dom=e,this.length=t,this.flags=n,this.parent=null,e.cmTile=this}get breakAfter(){return this.flags&1}get children(){return Za}isWidget(){return!1}get isHidden(){return!1}isComposite(){return!1}isLine(){return!1}isText(){return!1}isBlock(){return!1}get domAttrs(){return null}sync(e){if(this.flags|=2,this.flags&4){this.flags&=-5;let e=this.domAttrs;e&&ui(this.dom,e)}}toString(){return this.constructor.name+(this.children.length?`(${this.children})`:``)+(this.breakAfter?`#`:``)}destroy(){this.parent=null}setDOM(e){this.dom=e,e.cmTile=this}get posAtStart(){return this.parent?this.parent.posBefore(this):0}get posAtEnd(){return this.posAtStart+this.length}posBefore(e,t=this.posAtStart){let n=t;for(let t of this.children){if(t==e)return n;n+=t.length+t.breakAfter}throw RangeError(`Invalid child in posBefore`)}posAfter(e){return this.posBefore(e)+e.length}covers(e){return!0}coordsIn(e,t,n){return null}domPosFor(e,t){let n=Di(this.dom),r=this.length?e>0:t>0;return new Yi(this.parent.dom,n+ +!!r,e==0||e==this.length)}markDirty(e){this.flags&=-3,e&&(this.flags|=4),this.parent&&this.parent.flags&2&&this.parent.markDirty(!1)}get overrideDOMText(){return null}get root(){for(let e=this;e;e=e.parent)if(e instanceof eo)return e;return null}static get(e){return e.cmTile}},Qa=class extends H{constructor(e){super(e,0),this._children=[]}isComposite(){return!0}get children(){return this._children}get lastChild(){return this.children.length?this.children[this.children.length-1]:null}append(e){this.children.push(e),e.parent=this}sync(e){if(this.flags&2)return;super.sync(e);let t=this.dom,n=null,r,i=e?.node==t?e:null,a=0;for(let o of this.children){if(o.sync(e),a+=o.length+o.breakAfter,r=n?n.nextSibling:t.firstChild,i&&r!=o.dom&&(i.written=!0),o.dom.parentNode==t)for(;r&&r!=o.dom;)r=$a(r);else t.insertBefore(o.dom,r);n=o.dom}for(r=n?n.nextSibling:t.firstChild,i&&r&&(i.written=!0);r;)r=$a(r);this.length=a}};function $a(e){let t=e.nextSibling;return e.parentNode.removeChild(e),t}var eo=class extends Qa{constructor(e,t){super(t),this.view=e}owns(e){for(;e;e=e.parent)if(e==this)return!0;return!1}isBlock(){return!0}nearest(e){for(;;){if(!e)return null;let t=H.get(e);if(t&&this.owns(t))return t;e=e.parentNode}}blockTiles(e){for(let t=[],n=this,r=0,i=0;;)if(r==n.children.length){if(!t.length)return;n=n.parent,n.breakAfter&&i++,r=t.pop()}else{let a=n.children[r++];if(a instanceof to)t.push(r),n=a,r=0;else{let t=i+a.length,n=e(a,i);if(n!==void 0)return n;i=t+a.breakAfter}}}resolveBlock(e,t){let n,r=-1,i,a=-1;if(this.blockTiles((o,s)=>{let c=s+o.length;if(e>=s&&e<=c){if(o.isWidget()&&t>=-1&&t<=1){if(o.flags&32)return!0;o.flags&16&&(n=void 0)}(s<e||e==c&&(t<-1?o.length:o.covers(1)))&&(!n||!o.isWidget()&&n.isWidget())&&(n=o,r=e-s),(c>e||e==s&&(t>1?o.length:o.covers(-1)))&&(!i||!o.isWidget()&&i.isWidget())&&(i=o,a=e-s)}}),!n&&!i)throw Error(`No tile at position `+e);return n&&t<0||!i?{tile:n,offset:r}:{tile:i,offset:a}}},to=class e extends Qa{constructor(e,t){super(e),this.wrapper=t}isBlock(){return!0}covers(e){return this.children.length?e<0?this.children[0].covers(-1):this.lastChild.covers(1):!1}get domAttrs(){return this.wrapper.attributes}static of(t,n){let r=new e(n||document.createElement(t.tagName),t);return n||(r.flags|=4),r}},no=class e extends Qa{constructor(e,t){super(e),this.attrs=t}isLine(){return!0}static start(t,n,r){let i=new e(n||document.createElement(`div`),t);return n&&r||(i.flags|=4),i}get domAttrs(){return this.attrs}resolveInline(e,t,n=!1){let r=null,i=-1,a=null,o=-1;function s(e,c){for(let l=0,u=0;l<e.children.length&&u<=c;l++){let d=e.children[l],f=u+d.length;f>=c&&(d.isComposite()?s(d,c-u):(!a||n&&a.isHidden&&(t>0&&!(a.flags&32)||n&&io(a,d)))&&(f>c||d.flags&32&&t<=1)?(a=d,o=c-u):(u<c||d.flags&16&&!(n&&d.isHidden)&&t>=-1)&&(r=d,i=c-u)),u=f}}s(this,e);let c=(t<0?r:a)||r||a;return c?{tile:c,offset:c==r?i:o}:null}coordsIn(e,t,n){let r=this.resolveInline(e,t,!0);return r?r.tile.coordsIn(Math.max(0,r.offset),t,n):ro(this)}domIn(e,t){let n=this.resolveInline(e,t);if(n){let{tile:e,offset:r}=n;if(this.dom.contains(e.dom))return e.isText()?new Yi(e.dom,Math.min(e.dom.nodeValue.length,r)):e.domPosFor(r,e.flags&16?1:e.flags&32?-1:t);let i=n.tile.parent,a=!1;for(let e of i.children){if(a)return new Yi(e.dom,0);e==n.tile&&(a=!0)}}return new Yi(this.dom,0)}};function ro(e){let t=e.dom.lastChild;if(!t)return e.dom.getBoundingClientRect();let n=Ti(t);return n[n.length-1]||null}function io(e,t){let n=e.coordsIn(0,1),r=t.coordsIn(0,1);return n&&r&&r.top<n.bottom}var ao=class e extends Qa{constructor(e,t){super(e),this.mark=t}get domAttrs(){return this.mark.attrs}static of(t,n){let r=new e(n||document.createElement(t.tagName),t);return n||(r.flags|=4),r}},oo=class e extends H{constructor(e,t){super(e,t.length),this.text=t}sync(e){this.flags&2||(super.sync(e),this.dom.nodeValue!=this.text&&(e&&e.node==this.dom&&(e.written=!0),this.dom.nodeValue=this.text))}isText(){return!0}toString(){return JSON.stringify(this.text)}coordsIn(e,t,n){let r=this.dom.nodeValue.length;e>r&&(e=r);let i=e,a=e,o=0;e==0&&t<0||e==r&&t>=0?F.chrome||F.gecko||(e?(i--,o=1):a<r&&(a++,o=-1)):t<0?i--:a<r&&a++;let s=Hi(this.dom,i,a).getClientRects();if(!s.length)return null;let c=s[(o?o<0:t>=0)?0:s.length-1];return F.safari&&!o&&c.width==0&&(c=Array.prototype.find.call(s,e=>e.width)||c),n==null?c:ji(c,(o?o>0:t<0)==n)}static of(t,n){let r=new e(n||document.createTextNode(t),t);return n||(r.flags|=2),r}},so=class e extends H{constructor(e,t,n,r){super(e,t,r),this.widget=n}isWidget(){return!0}get isHidden(){return this.widget.isHidden}covers(e){return this.flags&48?!1:(this.flags&(e<0?64:128))>0}coordsIn(e,t){return this.coordsInWidget(e,t,!1)}coordsInWidget(e,t,n){let r=this.widget.coordsAt(this.dom,e,t);if(r)return r;if(n)return ji(this.dom.getBoundingClientRect(),this.length?e==0:t<=0);{let t=this.dom.getClientRects(),n=null;if(!t.length)return null;let r=this.flags&16?!0:this.flags&32?!1:e>0;for(let i=r?t.length-1:0;n=t[i],!(e>0?i==0:i==t.length-1||n.top<n.bottom);i+=r?-1:1);return ji(n,!r)}}get overrideDOMText(){if(!this.length)return w.empty;let{root:e}=this;if(!e)return w.empty;let t=this.posAtStart;return e.view.state.doc.slice(t,t+this.length)}destroy(){super.destroy(),this.widget.destroy(this.dom)}static of(t,n,r,i,a){return a||(a=t.toDOM(n),t.editable||(a.contentEditable=`false`)),new e(a,r,t,i)}},co=class extends H{constructor(e){let t=document.createElement(`img`);t.className=`cm-widgetBuffer`,t.setAttribute(`aria-hidden`,`true`),super(t,0,e)}get isHidden(){return!0}get overrideDOMText(){return w.empty}coordsIn(e,t,n){let r=this.dom.getBoundingClientRect();return n==null?r:ji(r,t>0==n)}},lo=class{constructor(e){this.index=0,this.beforeBreak=!1,this.parents=[],this.tile=e}advance(e,t,n){let{tile:r,index:i,beforeBreak:a,parents:o}=this;for(;e||t>0;)if(!r.isComposite()){let t=r.length;if(i<t&&e){let a=Math.min(e,t-i);n&&n.skip(r,i,i+a),e-=a,i+=a}if(i==t)a=!!r.breakAfter,{tile:r,index:i}=o.pop(),i++;else if(!e)break}else if(a){if(!e)break;n&&n.break(),e--,a=!1}else if(i==r.children.length){if(!e&&!o.length)break;n&&n.leave(r),a=!!r.breakAfter,{tile:r,index:i}=o.pop(),i++}else{let s=r.children[i],c=s.breakAfter;(t>0?s.length<=e:s.length<e)&&(!n||n.skip(s,0,s.length)!==!1||!s.isComposite)?(a=!!c,i++,e-=s.length):(o.push({tile:r,index:i}),r=s,i=0,n&&s.isComposite()&&n.enter(s))}return this.tile=r,this.index=i,this.beforeBreak=a,this}get root(){return this.parents.length?this.parents[0].tile:this.tile}},uo=class{constructor(e,t,n,r){this.from=e,this.to=t,this.wrapper=n,this.rank=r}},fo=class{constructor(e,t,n){this.cache=e,this.root=t,this.blockWrappers=n,this.curLine=null,this.lastBlock=null,this.afterWidget=null,this.pos=0,this.wrappers=[],this.wrapperPos=0}addText(e,t,n,r){this.flushBuffer();let i=this.ensureMarks(t,n),a=i.lastChild;if(a&&a.isText()&&!(a.flags&8)&&a.length+e.length<512){this.cache.reused.set(a,2);let t=i.children[i.children.length-1]=new oo(a.dom,a.text+e);t.parent=i}else i.append(r||oo.of(e,this.cache.find(oo)?.dom));this.pos+=e.length,this.afterWidget=null}addComposition(e,t){let n=this.curLine;n.dom!=t.line.dom&&(n.setDOM(this.cache.reused.has(t.line)?So(t.line.dom):t.line.dom),this.cache.reused.set(t.line,2));let r=n;for(let e=t.marks.length-1;e>=0;e--){let n=t.marks[e],i=r.lastChild;if(i instanceof ao&&i.mark.eq(n.mark))i.dom!=n.dom&&i.setDOM(So(n.dom)),r=i;else{let{dom:e}=n;this.cache.reused.get(n)&&H.get(n.dom)&&(e=So(n.dom));let t=ao.of(n.mark,e);r.append(t),r=t}this.cache.reused.set(n,2)}let i=H.get(e.text);i&&this.cache.reused.set(i,2);let a=new oo(e.text,e.text.nodeValue);a.flags|=8,this.pos=e.range.toB,r.append(a)}addInlineWidget(e,t,n){let r=this.afterWidget&&e.flags&48&&(this.afterWidget.flags&48)==(e.flags&48);r||this.flushBuffer();let i=this.ensureMarks(t,n);!r&&!(e.flags&16)&&i.append(this.getBuffer(1)),i.append(e),this.pos+=e.length,this.afterWidget=e}addMark(e,t,n){this.flushBuffer(),this.ensureMarks(t,n).append(e),this.pos+=e.length,this.afterWidget=null}addBlockWidget(e){this.getBlockPos().append(e),this.pos+=e.length,this.lastBlock=e,this.endLine()}continueWidget(e){let t=this.afterWidget||this.lastBlock;t.length+=e,this.pos+=e}addLineStart(e,t){e||=yo;let n=no.start(e,t||this.cache.find(no)?.dom,!!t);this.getBlockPos().append(this.lastBlock=this.curLine=n)}addLine(e){this.getBlockPos().append(e),this.pos+=e.length,this.lastBlock=e,this.endLine()}addBreak(){this.lastBlock.flags|=1,this.endLine(),this.pos++}addLineStartIfNotCovered(e){this.blockPosCovered()||this.addLineStart(e)}ensureLine(e){this.curLine||this.addLineStart(e)}ensureMarks(e,t){let n=this.curLine;for(let r=e.length-1;r>=0;r--){let i=e[r],a;if(t>0&&(a=n.lastChild)&&a instanceof ao&&a.mark.eq(i))n=a,t--;else{let e=ao.of(i,this.cache.find(ao,e=>e.mark.eq(i))?.dom);n.append(e),n=e,t=0}}return n}endLine(){if(this.curLine){this.flushBuffer();let e=this.curLine.lastChild;(!e||!_o(this.curLine,!1)||e.dom.nodeName!=`BR`&&e.isWidget()&&!(F.ios&&_o(this.curLine,!0)))&&this.curLine.append(this.cache.findWidget(wo,0,32)||new so(wo.toDOM(),0,wo,32)),this.curLine=this.afterWidget=null}}updateBlockWrappers(){this.wrapperPos>this.pos+1e4&&(this.blockWrappers.goto(this.pos),this.wrappers.length=0);for(let e=this.wrappers.length-1;e>=0;e--)this.wrappers[e].to<this.pos&&this.wrappers.splice(e,1);for(let e=this.blockWrappers;e.value&&e.from<=this.pos;e.next())if(e.to>=this.pos){let t=e.rank*102+e.value.rank,n=new uo(e.from,e.to,e.value,t),r=this.wrappers.length;for(;r>0&&(this.wrappers[r-1].rank-n.rank||this.wrappers[r-1].to-n.to)<0;)r--;this.wrappers.splice(r,0,n)}this.wrapperPos=this.pos}getBlockPos(){this.updateBlockWrappers();let e=this.root;for(let t of this.wrappers){let n=e.lastChild;if(t.from<this.pos&&n instanceof to&&n.wrapper.eq(t.wrapper))e=n;else{let n=to.of(t.wrapper,this.cache.find(to,e=>e.wrapper.eq(t.wrapper))?.dom);e.append(n),e=n}}return e}blockPosCovered(){let e=this.lastBlock;return e!=null&&!e.breakAfter&&(!e.isWidget()||(e.flags&160)>0)}getBuffer(e){let t=2|(e<0?16:32),n=this.cache.find(co,void 0,1);return n&&(n.flags=t),n||new co(t)}flushBuffer(){this.afterWidget&&!(this.afterWidget.flags&32)&&(this.afterWidget.parent.append(this.getBuffer(-1)),this.afterWidget=null)}},po=class{constructor(e){this.skipCount=0,this.text=``,this.textOff=0,this.cursor=e.iter()}skip(e){this.textOff+e<=this.text.length?this.textOff+=e:(this.skipCount+=e-(this.text.length-this.textOff),this.text=``,this.textOff=0)}next(e){if(this.textOff==this.text.length){let{value:t,lineBreak:n,done:r}=this.cursor.next(this.skipCount);if(this.skipCount=0,r)throw Error(`Ran out of text content when drawing inline views`);this.text=t;let i=this.textOff=Math.min(e,t.length);return n?null:t.slice(0,i)}let t=Math.min(this.text.length,this.textOff+e),n=this.text.slice(this.textOff,t);return this.textOff=t,n}},mo=[so,no,oo,ao,co,to,eo];for(let e=0;e<mo.length;e++)mo[e].bucket=e;var ho=class{constructor(e){this.view=e,this.buckets=mo.map(()=>[]),this.index=mo.map(()=>0),this.reused=new Map}add(e){let t=e.constructor.bucket,n=this.buckets[t];n.length<6?n.push(e):n[this.index[t]=(this.index[t]+1)%6]=e}find(e,t,n=2){let r=e.bucket,i=this.buckets[r],a=this.index[r];for(let e=0;e<i.length;e++){let o=(e+a)%i.length,s=i[o];if((!t||t(s))&&!this.reused.has(s))return i.splice(o,1),o<a&&this.index[r]--,this.reused.set(s,n),s}return null}findWidget(e,t,n){let r=this.buckets[0];if(r.length)for(let i=0,a=0;;i++){if(i==r.length){if(a)return null;a=1,i=0}let o=r[i];if(!this.reused.has(o)&&(a==0?o.widget.compare(e):o.widget.constructor==e.constructor&&e.updateDOM(o.dom,this.view,o.widget)))return r.splice(i,1),i<this.index[0]&&this.index[0]--,o.widget==e&&o.length==t&&(o.flags&497)==n?(this.reused.set(o,1),o):(this.reused.set(o,2),new so(o.dom,t,e,o.flags&-498|n))}}reuse(e){return this.reused.set(e,1),e}maybeReuse(e,t=2){if(!this.reused.has(e))return this.reused.set(e,t),e.dom}clear(){for(let e=0;e<this.buckets.length;e++)this.buckets[e].length=this.index[e]=0}},go=class{constructor(e,t,n,r,i){this.view=e,this.decorations=r,this.disallowBlockEffectsFor=i,this.openWidget=!1,this.openMarks=0,this.cache=new ho(e),this.text=new po(e.state.doc),this.builder=new fo(this.cache,new eo(e,e.contentDOM),N.iter(n)),this.cache.reused.set(t,2),this.old=new lo(t),this.reuseWalker={skip:(e,t,n)=>{if(this.cache.add(e),e.isComposite())return!1},enter:e=>this.cache.add(e),leave:()=>{},break:()=>{}}}run(e,t){let n=t&&this.getCompositionContext(t.text);for(let r=0,i=0,a=0;;){let o=a<e.length?e[a++]:null,s=o?o.fromA:this.old.root.length;if(s>r){let e=s-r;this.preserve(e,!a,!o),r=s,i+=e}if(!o)break;t&&o.fromA<=t.range.fromA&&o.toA>=t.range.toA?(this.forward(o.fromA,t.range.fromA,t.range.fromA<t.range.toA?1:-1),this.emit(i,t.range.fromB),this.builder.flushBuffer(),this.cache.clear(),this.builder.addComposition(t,n),this.text.skip(t.range.toB-t.range.fromB),this.forward(t.range.fromA,o.toA),this.emit(t.range.toB,o.toB)):(this.forward(o.fromA,o.toA),this.emit(i,o.toB)),i=o.toB,r=o.toA}return this.builder.curLine&&this.builder.endLine(),this.builder.root}preserve(e,t,n){let r=xo(this.old),i=this.openMarks;this.old.advance(e,n?1:-1,{skip:(e,t,n)=>{if(e.isWidget()){if(this.openWidget)this.builder.continueWidget(n-t);else{let a=n>0||t<e.length?so.of(e.widget,this.view,n-t,e.flags&496,this.cache.maybeReuse(e)):this.cache.reuse(e);a.flags&256?(a.flags&=-2,this.builder.addBlockWidget(a)):(this.builder.ensureLine(null),this.builder.addInlineWidget(a,r,i),i=r.length)}}else if(e.isText())this.builder.ensureLine(null),!t&&n==e.length&&!this.cache.reused.has(e)?this.builder.addText(e.text,r,i,this.cache.reuse(e)):(this.cache.add(e),this.builder.addText(e.text.slice(t,n),r,i)),i=r.length;else if(e.isLine())e.flags&=-2,this.cache.reused.set(e,1),this.builder.addLine(e);else if(e instanceof co)this.cache.add(e);else if(e instanceof ao)this.builder.ensureLine(null),this.builder.addMark(e,r,i),this.cache.reused.set(e,1),i=r.length;else return!1;this.openWidget=!1},enter:e=>{e.isLine()?this.builder.addLineStart(e.attrs,this.cache.maybeReuse(e)):(this.cache.add(e),e instanceof ao&&r.unshift(e.mark)),this.openWidget=!1},leave:e=>{e.isLine()?r.length&&=i=0:e instanceof ao&&(r.shift(),i=Math.min(i,r.length))},break:()=>{this.builder.addBreak(),this.openWidget=!1}}),this.text.skip(e)}emit(e,t){let n=null,r=this.builder,i=-1,a=N.spans(this.decorations,e,t,{point:(e,t,a,o,s,c)=>{if(a instanceof gi){if(this.disallowBlockEffectsFor[c]){if(a.block)throw RangeError(`Block decorations may not be specified via plugins`);if(t>this.view.state.doc.lineAt(e).to)throw RangeError(`Decorations that replace line breaks may not be specified via plugins`)}if(i=o.length,s>o.length)r.continueWidget(t-e);else{let i=a.widget||(a.block?Co.block:Co.inline),c=vo(a),l=this.cache.findWidget(i,t-e,c)||so.of(i,this.view,t-e,c);a.block?(a.startSide>0&&r.addLineStartIfNotCovered(n),r.addBlockWidget(l)):(r.ensureLine(n),r.addInlineWidget(l,o,s))}n=null}else n=bo(n,a);t>e&&this.text.skip(t-e)},span:(e,t,a,o)=>{for(let i=e;i<t;){let s=this.text.next(Math.min(512,t-i));s==null?(r.addLineStartIfNotCovered(n),r.addBreak(),i++):(r.ensureLine(n),r.addText(s,a,i==e?o:a.length),i+=s.length),n=null}i=a.length}});i>-1&&(this.openWidget=a>i),this.openWidget||r.addLineStartIfNotCovered(n),this.openMarks=a}forward(e,t,n=1){t-e<=10?this.old.advance(t-e,n,this.reuseWalker):(this.old.advance(5,-1,this.reuseWalker),this.old.advance(t-e-10,-1),this.old.advance(5,n,this.reuseWalker))}getCompositionContext(e){let t=[],n=null;for(let r=e.parentNode;;r=r.parentNode){let e=H.get(r);if(r==this.view.contentDOM)break;e instanceof ao?t.push(e):e?.isLine()?n=e:e instanceof to||(r.nodeName==`DIV`&&!n?n=new no(r,yo):n||t.push(ao.of(new mi({tagName:r.nodeName.toLowerCase(),attributes:fi(r)}),r)))}return n?{line:n,marks:t}:null}};function _o(e,t){let n=e=>{for(let r of e.children)if((t?r.isText():r.length)||n(r))return!0;return!1};return n(e)}function vo(e){let t=e.isReplace?(e.startSide<0?64:0)|(e.endSide>0?128:0):e.startSide>0?32:16;return e.block&&(t|=256),t}var yo={class:`cm-line`};function bo(e,t){let n=t.spec.attributes,r=t.spec.class;return!n&&!r||(e||={class:`cm-line`},n&&si(n,e),r&&(e.class+=` `+r)),e}function xo(e){let t=[];for(let n=e.parents.length;n>1;n--){let r=n==e.parents.length?e.tile:e.parents[n].tile;r instanceof ao&&t.push(r.mark)}return t}function So(e){let t=H.get(e);return t&&t.setDOM(e.cloneNode()),e}var Co=class extends pi{constructor(e){super(),this.tag=e}eq(e){return e.tag==this.tag}toDOM(){return document.createElement(this.tag)}updateDOM(e){return e.nodeName.toLowerCase()==this.tag}get isHidden(){return!0}};Co.inline=new Co(`span`),Co.block=new Co(`div`);var wo=new class extends pi{toDOM(){return document.createElement(`br`)}get isHidden(){return!0}get editable(){return!0}},To=class{constructor(e){this.view=e,this.decorations=[],this.blockWrappers=[],this.dynamicDecorationMap=[!1],this.domChanged=null,this.hasComposition=null,this.editContextFormatting=L.none,this.lastCompositionAfterCursor=!1,this.minWidth=0,this.minWidthFrom=0,this.minWidthTo=0,this.impreciseAnchor=null,this.impreciseHead=null,this.forceSelection=!1,this.lastUpdate=Date.now(),this.updateDeco(),this.tile=new eo(e,e.contentDOM),this.updateInner([new Ya(0,0,0,e.state.doc.length)],null)}update(e){let t=e.changedRanges;this.minWidth>0&&t.length&&(t.every(({fromA:e,toA:t})=>t<this.minWidthFrom||e>this.minWidthTo)?(this.minWidthFrom=e.changes.mapPos(this.minWidthFrom,1),this.minWidthTo=e.changes.mapPos(this.minWidthTo,1)):this.minWidth=this.minWidthFrom=this.minWidthTo=0),this.updateEditContextFormatting(e);let n=-1;this.view.inputState.composing>=0&&!this.view.observer.editContext&&(this.domChanged?.newSel?n=this.domChanged.newSel.head:!Io(e.changes,this.hasComposition)&&!e.selectionSet&&(n=e.state.selection.main.head));let r=n>-1?ko(this.view,e.changes,n):null;if(this.domChanged=null,this.hasComposition){let{from:n,to:r}=this.hasComposition;t=new Ya(n,r,e.changes.mapPos(n,-1),e.changes.mapPos(r,1)).addToSet(t.slice())}this.hasComposition=r?{from:r.range.fromB,to:r.range.toB}:null,(F.ie||F.chrome)&&!r&&e&&e.state.doc.lines!=e.startState.doc.lines&&(this.forceSelection=!0);let i=this.decorations,a=this.blockWrappers;this.updateDeco();let o=Mo(i,this.decorations,e.changes);o.length&&(t=Ya.extendWithRanges(t,o));let s=Po(a,this.blockWrappers,e.changes);return s.length&&(t=Ya.extendWithRanges(t,s)),r&&!t.some(e=>e.fromA<=r.range.fromA&&e.toA>=r.range.toA)&&(t=r.range.addToSet(t.slice())),this.tile.flags&2&&t.length==0?!1:(this.updateInner(t,r),e.transactions.length&&(this.lastUpdate=Date.now()),!0)}updateInner(e,t){this.view.viewState.mustMeasureContent=!0;let{observer:n}=this.view;n.ignore(()=>{if(t||e.length){let n=this.tile,r=new go(this.view,n,this.blockWrappers,this.decorations,this.dynamicDecorationMap);t&&H.get(t.text)&&r.cache.reused.set(H.get(t.text),2),this.tile=r.run(e,t),Eo(n,r.cache.reused)}this.tile.dom.style.height=this.view.viewState.contentHeight/this.view.scaleY+`px`,this.tile.dom.style.flexBasis=this.minWidth?this.minWidth+`px`:``;let r=F.chrome||F.ios?{node:n.selectionRange.focusNode,written:!1}:void 0;this.tile.sync(r),r&&(r.written||n.selectionRange.focusNode!=r.node||!this.tile.dom.contains(r.node))&&(this.forceSelection=!0),this.tile.dom.style.height=``});let r=[];if(this.view.viewport.from||this.view.viewport.to<this.view.state.doc.length)for(let e of this.tile.children)e.isWidget()&&e.widget instanceof Lo&&r.push(e.dom);n.updateGaps(r)}updateEditContextFormatting(e){this.editContextFormatting=this.editContextFormatting.map(e.changes);for(let t of e.transactions)for(let e of t.effects)e.is(ja)&&(this.editContextFormatting=e.value)}updateSelection(e=!1,t=!1){(e||!this.view.observer.selectionRange.focusNode)&&this.view.observer.readSelectionRange();let{dom:n}=this.tile,r=this.view.root.activeElement,i=r==n,a=!i&&!(this.view.state.facet(Na)||n.tabIndex>-1)&&wi(n,this.view.observer.selectionRange)&&!(r&&n.contains(r));if(!(i||t||a))return;let o=this.forceSelection;this.forceSelection=!1;let s=this.view.state.selection.main,c,l;if(s.empty?l=c=this.inlineDOMNearPos(s.anchor,s.assoc||1):(l=this.inlineDOMNearPos(s.head,s.head==s.from?1:-1),c=this.inlineDOMNearPos(s.anchor,s.anchor==s.from?1:-1)),F.gecko&&s.empty&&!this.hasComposition&&Do(c)){let e=document.createTextNode(``);this.view.observer.ignore(()=>c.node.insertBefore(e,c.node.childNodes[c.offset]||null)),c=l=new Yi(e,0),o=!0}let u=this.view.observer.selectionRange;!o&&u.focusNode&&(Ei(c.node,c.offset,u.anchorNode,u.anchorOffset)&&Ei(l.node,l.offset,u.focusNode,u.focusOffset)||this.suppressWidgetCursorChange(u,s))||(this.view.observer.ignore(()=>{F.android&&F.chrome&&n.contains(u.focusNode)&&Fo(u.focusNode,n)&&(n.blur(),n.focus({preventScroll:!0}));let e=Si(this.view.root);if(e){if(s.empty){if(F.gecko){let e=Ao(c.node,c.offset);if(e&&e!=3){let t=(e==1?qi:Ji)(c.node,c.offset);t&&(c=new Yi(t.node,t.offset))}}e.collapse(c.node,c.offset),s.bidiLevel!=null&&e.caretBidiLevel!==void 0&&(e.caretBidiLevel=s.bidiLevel)}else if(e.extend){e.collapse(c.node,c.offset);try{e.extend(l.node,l.offset)}catch{}}else{let t=document.createRange();s.anchor>s.head&&([c,l]=[l,c]),t.setEnd(l.node,l.offset),t.setStart(c.node,c.offset),e.removeAllRanges(),e.addRange(t)}}a&&this.view.root.activeElement==n&&(n.blur(),r&&r.focus())}),this.view.observer.setSelectionRange(c,l)),this.impreciseAnchor=c.precise?null:new Yi(u.anchorNode,u.anchorOffset),this.impreciseHead=l.precise?null:new Yi(u.focusNode,u.focusOffset)}suppressWidgetCursorChange(e,t){return this.hasComposition&&t.empty&&Ei(e.focusNode,e.focusOffset,e.anchorNode,e.anchorOffset)&&this.posFromDOM(e.focusNode,e.focusOffset)==t.head}enforceCursorAssoc(){if(this.hasComposition)return;let{view:e}=this,t=e.state.selection.main,n=Si(e.root),{anchorNode:r,anchorOffset:i}=e.observer.selectionRange;if(!n||!t.empty||!t.assoc||!n.modify)return;let a=this.lineAt(t.head,t.assoc);if(!a)return;let o=a.posAtStart;if(t.head==o||t.head==o+a.length)return;let s=this.coordsAt(t.head,-1),c=this.coordsAt(t.head,1);if(!s||!c||s.bottom>c.top)return;let l=this.domAtPos(t.head+t.assoc,t.assoc);n.collapse(l.node,l.offset),n.modify(`move`,t.assoc<0?`forward`:`backward`,`lineboundary`),e.observer.readSelectionRange();let u=e.observer.selectionRange;e.docView.posFromDOM(u.anchorNode,u.anchorOffset)!=t.from&&n.collapse(r,i)}posFromDOM(e,t){let n=this.tile.nearest(e);if(!n)return this.tile.dom.compareDocumentPosition(e)&2?0:this.view.state.doc.length;let r=n.posAtStart;if(n.isComposite()){let i;if(e==n.dom)i=n.dom.childNodes[t];else{let r=Ai(e)==0?0:t==0?-1:1;for(;;){let t=e.parentNode;if(t==n.dom)break;r==0&&t.firstChild!=t.lastChild&&(r=e==t.firstChild?-1:1),e=t}i=r<0?e:e.nextSibling}if(i==n.dom.firstChild)return r;for(;i&&!H.get(i);)i=i.nextSibling;if(!i)return r+n.length;for(let e=0,t=r;;e++){let r=n.children[e];if(r.dom==i)return t;t+=r.length+r.breakAfter}}else if(n.isText())return e==n.dom?r+t:r+(t?n.length:0);else return r}domAtPos(e,t){let{tile:n,offset:r}=this.tile.resolveBlock(e,t);return n.isWidget()?n.domPosFor(r,t):n.domIn(r,t)}inlineDOMNearPos(e,t){let n,r=-1,i=!1,a,o=-1,s=!1;return this.tile.blockTiles((t,c)=>{if(t.isWidget()){if(t.flags&32&&c>=e)return!0;t.flags&16&&(i=!0)}else{let l=c+t.length;if(c<=e&&(n=t,r=e-c,i=l<e),l>=e&&!a&&(a=t,o=e-c,s=c>e),c>e&&a)return!0}}),!n&&!a?this.domAtPos(e,t):(i&&a?n=null:s&&n&&(a=null),n&&t<0||!a?n.domIn(r,t):a.domIn(o,t))}coordsAt(e,t,n){let{tile:r,offset:i}=this.tile.resolveBlock(e,t);return r.isWidget()?r.widget instanceof Lo?null:r.coordsInWidget(i,t,!0):r.coordsIn(i,t,n)}lineAt(e,t){let{tile:n}=this.tile.resolveBlock(e,t);return n.isLine()?n:null}coordsForChar(e){let{tile:t,offset:n}=this.tile.resolveBlock(e,1);if(!t.isLine())return null;function r(e,t){if(e.isComposite())for(let n of e.children){if(n.length>=t){let e=r(n,t);if(e)return e}if(t-=n.length,t<0)break}else if(e.isText()&&t<e.length){let n=T(e.text,t);if(n==t)return null;let r=Hi(e.dom,t,n).getClientRects();for(let e=0;e<r.length;e++){let t=r[e];if(e==r.length-1||t.top<t.bottom&&t.left<t.right)return t}}return null}return r(t,n)}measureVisibleLineHeights(e){let t=[],{from:n,to:r}=e,i=this.view.contentDOM.clientWidth,a=i>Math.max(this.view.scrollDOM.clientWidth,this.minWidth)+1,o=-1,s=this.view.textDirection==z.LTR,c=0,l=(e,u,d)=>{for(let f=0;f<e.children.length&&!(u>r);f++){let r=e.children[f],p=u+r.length,m=r.dom.getBoundingClientRect(),{height:h}=m;if(d&&!f&&(c+=m.top-d.top),r instanceof to)p>n&&l(r,u,m);else if(u>=n&&(c>0&&t.push(-c),t.push(h+c),c=0,a)){let e=r.dom.lastChild,t=e?Ti(e):[];if(t.length){let e=t[t.length-1],n=s?e.right-m.left:m.right-e.left;n>o&&(o=n,this.minWidth=i,this.minWidthFrom=u,this.minWidthTo=p)}}d&&f==e.children.length-1&&(c+=d.bottom-m.bottom),u=p+r.breakAfter}};return l(this.tile,0,null),t}textDirectionAt(e){let{tile:t}=this.tile.resolveBlock(e,1);return getComputedStyle(t.dom).direction==`rtl`?z.RTL:z.LTR}measureTextSize(){let e=this.tile.blockTiles(e=>{if(e.isLine()&&e.children.length&&e.length<=20){let t=0,n;for(let r of e.children){if(!r.isText()||/[^ -~]/.test(r.text))return;let e=Ti(r.dom);if(e.length!=1)return;t+=e[0].width,n=e[0].height}if(t)return{lineHeight:e.dom.getBoundingClientRect().height,charWidth:t/e.length,textHeight:n}}});if(e)return e;let t=document.createElement(`div`),n,r,i;return t.className=`cm-line`,t.style.width=`99999px`,t.style.position=`absolute`,t.textContent=`abc def ghi jkl mno pqr stu`,this.view.observer.ignore(()=>{this.tile.dom.appendChild(t);let e=Ti(t.firstChild)[0];n=t.getBoundingClientRect().height,r=e&&e.width?e.width/27:7,i=e&&e.height?e.height:n,t.remove()}),{lineHeight:n,charWidth:r,textHeight:i}}computeBlockGapDeco(){let e=[],t=this.view.viewState;for(let n=0,r=0;;r++){let i=r==t.viewports.length?null:t.viewports[r],a=i?i.from-1:this.view.state.doc.length;if(a>n){let r=(t.lineBlockAt(a).bottom-t.lineBlockAt(n).top)/this.view.scaleY;e.push(L.replace({widget:new Lo(r),block:!0,inclusive:!0,isBlockGap:!0}).range(n,a))}if(!i)break;n=i.to+1}return L.set(e)}updateDeco(){let e=1,t=this.view.state.facet(za).map(t=>(this.dynamicDecorationMap[e++]=typeof t==`function`)?t(this.view):t),n=!1,r=this.view.state.facet(Va).map((e,t)=>{let r=typeof e==`function`;return r&&(n=!0),r?e(this.view):e});for(r.length&&(this.dynamicDecorationMap[e++]=n,t.push(N.join(r))),this.decorations=[this.editContextFormatting,...t,this.computeBlockGapDeco(),this.view.viewState.lineGapDeco];e<this.decorations.length;)this.dynamicDecorationMap[e++]=!1;this.blockWrappers=this.view.state.facet(Ba).map(e=>typeof e==`function`?e(this.view):e)}scrollIntoView(e){if(e.isSnapshot){let t=this.view.viewState.lineBlockAt(e.range.head);this.view.scrollDOM.scrollTop=t.top-e.yMargin,this.view.scrollDOM.scrollLeft=e.xMargin;return}for(let t of this.view.state.facet(Oa))try{if(t(this.view,e.range,e))return!0}catch(e){Ma(this.view.state,e,`scroll handler`)}let{range:t}=e,n=this.coordsAt(t.head,t.assoc||(t.head>t.anchor?-1:1)),r;if(!n)return;!t.empty&&(r=this.coordsAt(t.anchor,t.anchor>t.head?-1:1))&&(n={left:Math.min(n.left,r.left),top:Math.min(n.top,r.top),right:Math.max(n.right,r.right),bottom:Math.max(n.bottom,r.bottom)});let i=qa(this.view),a={left:n.left-i.left,top:n.top-i.top,right:n.right+i.right,bottom:n.bottom+i.bottom},{offsetWidth:o,offsetHeight:s}=this.view.scrollDOM;if(Pi(this.view.scrollDOM,a,t.head<t.anchor?-1:1,e.x,e.y,Math.max(Math.min(e.xMargin,o),-o),Math.max(Math.min(e.yMargin,s),-s),this.view.textDirection==z.LTR),window.visualViewport&&window.innerHeight-window.visualViewport.height>1&&(n.top>window.visualViewport.offsetTop+window.visualViewport.height||n.bottom<window.visualViewport.offsetTop)){let e=this.view.docView.lineAt(t.head,1);if(e){let t=Li(e.dom);e.dom.scrollIntoView({block:`nearest`}),Ri(t,!1)}}}lineHasWidget(e){let t=e=>e.isWidget()||e.children.some(t);return t(this.tile.resolveBlock(e,1).tile)}destroy(){Eo(this.tile)}};function Eo(e,t){let n=t?.get(e);if(n!=1){n??e.destroy();for(let n of e.children)Eo(n,t)}}function Do(e){return R(e.node)&&e.node.firstChild&&(e.offset==0||e.node.childNodes[e.offset-1].contentEditable==`false`)&&(e.offset==e.node.childNodes.length||e.node.childNodes[e.offset].contentEditable==`false`)}function Oo(e,t){let n=e.observer.selectionRange;if(!n.focusNode)return null;let r=qi(n.focusNode,n.focusOffset),i=Ji(n.focusNode,n.focusOffset),a=r||i;if(i&&r&&i.node!=r.node){let t=H.get(i.node);if(!t||t.isText()&&t.text!=i.node.nodeValue)a=i;else if(e.docView.lastCompositionAfterCursor){let e=H.get(r.node);!e||e.isText()&&e.text!=r.node.nodeValue||(a=i)}}if(e.docView.lastCompositionAfterCursor=a!=r,!a)return null;let o=t-a.offset;return{from:o,to:o+a.node.nodeValue.length,node:a.node}}function ko(e,t,n){let r=Oo(e,n);if(!r)return null;let{node:i,from:a,to:o}=r,s=i.nodeValue;if(/[\n\r]/.test(s)||e.state.doc.sliceString(r.from,r.to)!=s)return null;let c=t.invertedDesc;return{range:new Ya(c.mapPos(a),c.mapPos(o),a,o),text:i}}function Ao(e,t){return R(e)?(t&&e.childNodes[t-1].contentEditable==`false`?1:0)|(t<e.childNodes.length&&e.childNodes[t].contentEditable==`false`?2:0):0}var jo=class{constructor(){this.changes=[]}compareRange(e,t){yi(e,t,this.changes)}comparePoint(e,t){yi(e,t,this.changes)}boundChange(e){yi(e,e,this.changes)}};function Mo(e,t,n){let r=new jo;return N.compare(e,t,n,r),r.changes}var No=class{constructor(){this.changes=[]}compareRange(e,t){yi(e,t,this.changes)}comparePoint(){}boundChange(e){yi(e,e,this.changes)}};function Po(e,t,n){let r=new No;return N.compare(e,t,n,r),r.changes}function Fo(e,t){for(let n=e;n&&n!=t;n=n.assignedSlot||n.parentNode)if(R(n)&&n.contentEditable==`false`)return!0;return!1}function Io(e,t){let n=!1;return t&&e.iterChangedRanges((e,r)=>{e<t.to&&r>t.from&&(n=!0)}),n}var Lo=class extends pi{constructor(e){super(),this.height=e}toDOM(){let e=document.createElement(`div`);return e.className=`cm-gap`,this.updateDOM(e),e}eq(e){return e.height==this.height}updateDOM(e){return e.style.height=this.height+`px`,!0}get editable(){return!0}get estimatedHeight(){return this.height}ignoreEvent(){return!1}};function Ro(e,t,n=1){let r=e.charCategorizer(t),i=e.doc.lineAt(t),a=t-i.from;if(i.length==0)return O.cursor(t);a==0?n=1:a==i.length&&(n=-1);let o=a,s=a;n<0?o=T(i.text,a,!1):s=T(i.text,a);let c=r(i.text.slice(o,s));for(;o>0;){let e=T(i.text,o,!1);if(r(i.text.slice(e,o))!=c)break;o=e}for(;s<i.length;){let e=T(i.text,s);if(r(i.text.slice(s,e))!=c)break;s=e}return O.undirectionalRange(o+i.from,s+i.from)}function zo(e,t,n,r,i){let a=Math.round((r-t.left)*e.defaultCharacterWidth);if(e.lineWrapping&&n.height>e.defaultLineHeight*1.5){let t=e.viewState.heightOracle.textHeight,r=Math.floor((i-n.top-(e.defaultLineHeight-t)*.5)/t);a+=r*e.viewState.heightOracle.lineLength}let o=e.state.sliceDoc(n.from,n.to);return n.from+Pr(o,a,e.state.tabSize)}function Bo(e,t,n){let r=e.lineBlockAt(t);if(Array.isArray(r.type)){let e;for(let i of r.type){if(i.from>t)break;if(!(i.to<t)){if(i.from<t&&i.to>t)return i;(!e||i.type==I.Text&&(e.type!=i.type||(n<0?i.from<t:i.to>t)))&&(e=i)}}return e||r}return r}function Vo(e,t,n,r){let i=Bo(e,t.head,t.assoc||-1),a=!r||i.type!=I.Text||!(e.lineWrapping||i.widgetLineBreaks)?null:e.coordsAtPos(t.assoc<0&&t.head>i.from?t.head-1:t.head);if(a){let t=e.dom.getBoundingClientRect(),r=e.textDirectionAt(i.from),o=e.posAndSideAtCoords({x:n==(r==z.LTR)?t.right-1:t.left+1,y:(a.top+a.bottom)/2});if(o)return O.cursor(o.pos,o.assoc)}return O.cursor(n?i.to:i.from,n?1:-1)}function Ho(e,t,n,r){let i=e.state.doc.lineAt(t.head),a=e.bidiSpans(i),o=e.textDirectionAt(i.from);for(let s=t,c=null;;){let t=ha(i,a,o,s,n),l=ma;if(!t){if(i.number==(n?e.state.doc.lines:1))return s;l=`
`,i=e.state.doc.line(i.number+(n?1:-1)),a=e.bidiSpans(i),t=n?O.cursor(i.from,-1):O.cursor(i.to,1)}if(!c){if(!r)return t;c=r(l)}else if(!c(l))return s;s=t}}function Uo(e,t,n){let r=e.state.charCategorizer(t),i=r(n);return e=>{let t=r(e);return i==j.Space&&(i=t),i==t}}function Wo(e,t,n,r){let i=t.head,a=n?1:-1;if(i==(n?e.state.doc.length:0))return O.cursor(i,t.assoc);let o=t.goalColumn,s,c=e.contentDOM.getBoundingClientRect(),l=e.coordsAtPos(i,t.assoc||((t.empty?n:t.head==t.from)?1:-1)),u=e.documentTop;if(l)o??=l.left-c.left,s=a<0?l.top:l.bottom;else{let t=e.viewState.lineBlockAt(i);o??=Math.min(c.right-c.left,e.defaultCharacterWidth*(i-t.from)),s=(a<0?t.top:t.bottom)+u}let d=c.left+o,f=e.viewState.heightOracle.textHeight>>1,p=r??f;for(let t=0;;t+=f){let r=s+(p+t)*a,i=Yo(e,{x:d,y:r},!1,a);if(n?r>c.bottom:r<c.top)return O.cursor(i.pos,i.assoc);let l=e.coordsAtPos(i.pos,i.assoc),u=l?(l.top+l.bottom)/2:0;if(!l||(n?u>s:u<s))return O.cursor(i.pos,i.assoc,void 0,o)}}function Go(e,t,n){for(;;){let r=0;for(let i of e)i.between(t-1,t+1,(e,i,a)=>{if(t>e&&t<i){let a=r||n||(t-e<i-t?-1:1);t=a<0?e:i,r=a}});if(!r)return t}}function Ko(e,t){let n=null;for(let r=0;r<t.ranges.length;r++){let i=t.ranges[r],a=null;if(i.empty){let t=Go(e,i.from,0);t!=i.from&&(a=O.cursor(t,-1))}else{let t=Go(e,i.from,-1),n=Go(e,i.to,1);(t!=i.from||n!=i.to)&&(a=i.undirectional?O.undirectionalRange(i.from,i.to):O.range(i.from==i.anchor?t:n,i.from==i.head?t:n))}a&&(n||=t.ranges.slice(),n[r]=a)}return n?O.create(n,t.mainIndex):t}function qo(e,t,n){let r=Go(e.state.facet(Ha).map(t=>t(e)),n.from,t.head>n.from?-1:1);return r==n.from?n:O.cursor(r,r<n.from?1:-1)}var Jo=class{constructor(e,t){this.pos=e,this.assoc=t}};function Yo(e,t,n,r){let i=e.contentDOM.getBoundingClientRect(),a=i.top+e.viewState.paddingTop,{x:o,y:s}=t,c=s-a,l;for(;;){if(c<0)return new Jo(0,1);if(c>e.viewState.docHeight)return new Jo(e.state.doc.length,-1);if(l=e.elementAtHeight(c),r==null)break;if(l.type==I.Text){if(r<0?l.to<e.viewport.from:l.from>e.viewport.to)break;let t=e.docView.coordsAt(r<0?l.from:l.to,r>0?-1:1);if(t&&(r<0?t.top<=c+a:t.bottom>=c+a))break}let t=e.viewState.heightOracle.textHeight/2;c=r>0?l.bottom+t:l.top-t}if(e.viewport.from>=l.to||e.viewport.to<=l.from){if(n)return null;if(l.type==I.Text){let t=zo(e,i,l,o,s);return new Jo(t,t==l.from?1:-1)}}if(l.type!=I.Text)return c<(l.top+l.bottom)/2?new Jo(l.from,1):new Jo(l.to,-1);let u=e.docView.lineAt(l.from,2);return u&&u.length==l.length||(u=e.docView.lineAt(l.from,-2)),new Xo(e,o,s,e.textDirectionAt(l.from)).scanTile(u,l.from)}var Xo=class{constructor(e,t,n,r){this.view=e,this.x=t,this.y=n,this.baseDir=r,this.line=null,this.spans=null}bidiSpansAt(e){return(!this.line||this.line.from>e||this.line.to<e)&&(this.line=this.view.state.doc.lineAt(e),this.spans=this.view.bidiSpans(this.line)),this}baseDirAt(e,t){let{line:n,spans:r}=this.bidiSpansAt(e);return r[aa.find(r,e-n.from,-1,t)].level==this.baseDir}dirAt(e,t){let{line:n,spans:r}=this.bidiSpansAt(e);return r[aa.find(r,e-n.from,-1,t)].dir}bidiIn(e,t){let{spans:n,line:r}=this.bidiSpansAt(e);return n.length>1||n.length&&(n[0].level!=this.baseDir||n[0].to+r.from<t)}scan(e,t,n=!1){let r=0,i=e.length-1,a=new Set,o=this.bidiIn(e[0],e[i]),s,c,l=-1,u=1e9,d;search:for(;r<i;){let n=i-r,f=r+i>>1;adjust:if(a.has(f)){for(let e=1;e<n;e++){let t=f+e;if(t>=i&&(t-=n),!a.has(t)){f=t;break adjust}}break search}a.add(f);let p=t(f),m=0;if(p)for(let e=0;e<p.length;e++){let t=p[e];if(!(t.width==0&&p.length>1)){if(t.bottom<this.y)(!s||s.bottom<t.bottom)&&(s=t),m=1;else if(t.top>this.y)(!c||c.top>t.top)&&(c=t),m=-1;else{let e=t.left>this.x?this.x-t.left:t.right<this.x?this.x-t.right:0,n=Math.abs(e);n<u&&(l=f,u=n,d=t),e&&(m=e<0==(this.baseDir==z.LTR)?-1:1)}}}m==-1&&(!o||this.baseDirAt(e[f],1))?i=f:m==1&&(!o||this.baseDirAt(e[f+1],-1))&&(r=f+1)}if(!d){if(!c&&!s)return{i:0,after:!1};let n=s&&(!c||this.y-s.bottom<c.top-this.y)?s:c;return this.y=(n.top+n.bottom)/2,this.scan(e,t,!0)}if(u&&!n){let{top:n,bottom:r}=d;if(s&&s.bottom>(n+n+r)/3)return this.y=s.bottom-1,this.scan(e,t,!0);if(c&&c.top<(n+r+r)/3)return this.y=c.top+1,this.scan(e,t,!0)}let f=(o?this.dirAt(e[l],1):this.baseDir)==z.LTR;return{i:l,after:this.x>(d.left+d.right)/2==f}}scanText(e,t){let n=[];for(let r=0;r<e.length;r=T(e.text,r))n.push(t+r);n.push(t+e.length);let r=this.scan(n,r=>{let i=n[r]-t,a=n[r+1]-t;return Hi(e.dom,i,a).getClientRects()});return r.after?new Jo(n[r.i+1],-1):new Jo(n[r.i],1)}scanTile(e,t){if(!e.length)return new Jo(t,1);if(e.children.length==1){let n=e.children[0];if(n.isText())return this.scanText(n,t);if(n.isComposite())return this.scanTile(n,t)}let n=[t];for(let r=0,i=t;r<e.children.length;r++)n.push(i+=e.children[r].length);let r=this.scan(n,t=>{let n=e.children[t];return n.flags&48?null:(R(n.dom)?n.dom:Hi(n.dom,0,n.length)).getClientRects()}),i=e.children[r.i],a=n[r.i];return i.isText()?this.scanText(i,a):i.isComposite()?this.scanTile(i,a):r.after?new Jo(n[r.i+1],-1):new Jo(a,1)}},Zo=`￿`,Qo=class{constructor(e,t){this.points=e,this.view=t,this.text=``,this.lineSeparator=t.state.facet(M.lineSeparator)}append(e){this.text+=e}lineBreak(){this.text+=Zo}readRange(e,t){if(!e)return this;let n=e.parentNode;for(let r=e;;){this.findPointBefore(n,r);let e=this.text.length;this.readNode(r);let i=H.get(r),a=r.nextSibling;if(a==t){i?.breakAfter&&!a&&n!=this.view.contentDOM&&this.lineBreak();break}let o=H.get(a);(i&&o?i.breakAfter:(i?i.breakAfter:Oi(r))||Oi(a)&&(r.nodeName!=`BR`||i?.isWidget())&&this.text.length>e)&&!es(a,t)&&this.lineBreak(),r=a}return this.findPointBefore(n,t),this}readTextNode(e){let t=e.nodeValue;for(let n of this.points)n.node==e&&(n.pos=this.text.length+Math.min(n.offset,t.length));for(let n=0,r=this.lineSeparator?null:/\r\n?|\n/g;;){let i=-1,a=1,o;if(this.lineSeparator?(i=t.indexOf(this.lineSeparator,n),a=this.lineSeparator.length):(o=r.exec(t))&&(i=o.index,a=o[0].length),this.append(t.slice(n,i<0?t.length:i)),i<0)break;if(this.lineBreak(),a>1)for(let t of this.points)t.node==e&&t.pos>this.text.length&&(t.pos-=a-1);n=i+a}}readNode(e){let t=H.get(e),n=t&&t.overrideDOMText;if(n!=null){this.findPointInside(e,n.length);for(let e=n.iter();!e.next().done;)e.lineBreak?this.lineBreak():this.append(e.value)}else xi(e)?this.readTextNode(e):e.nodeName==`BR`?e.nextSibling&&this.lineBreak():R(e)&&this.readRange(e.firstChild,null)}findPointBefore(e,t){for(let n of this.points)n.node==e&&e.childNodes[n.offset]==t&&(n.pos=this.text.length)}findPointInside(e,t){for(let n of this.points)(xi(e)?n.node==e:e.contains(n.node))&&(n.pos=this.text.length+($o(e,n.node,n.offset)?t:0))}};function $o(e,t,n){for(;;){if(!t||n<Ai(t))return!1;if(t==e)return!0;n=Di(t)+1,t=t.parentNode}}function es(e,t){let n;for(;e!=t&&e;e=e.nextSibling){let t=H.get(e);if(!t?.isWidget())return!1;t&&(n||=[]).push(t)}if(n){for(let e of n)if(e.overrideDOMText?.length)return!1}return!0}var ts=class{constructor(e,t){this.node=e,this.offset=t,this.pos=-1}},ns=class{constructor(e,t,n,r){this.typeOver=r,this.bounds=null,this.text=``,this.domChanged=t>-1;let{impreciseHead:i,impreciseAnchor:a}=e.docView,o=e.state.selection;if(e.state.readOnly&&t>-1)this.newSel=null;else if(t>-1&&(this.bounds=rs(e.docView.tile,t,n,0))){let t=i||a?[]:cs(e),n=new Qo(t,e);n.readRange(this.bounds.startDOM,this.bounds.endDOM),this.text=n.text,this.newSel=ls(t,this.bounds.from)}else{let t=e.observer.selectionRange,n=i&&i.node==t.focusNode&&i.offset==t.focusOffset||!Ci(e.contentDOM,t.focusNode)?o.main.head:e.docView.posFromDOM(t.focusNode,t.focusOffset),r=a&&a.node==t.anchorNode&&a.offset==t.anchorOffset||!Ci(e.contentDOM,t.anchorNode)?o.main.anchor:e.docView.posFromDOM(t.anchorNode,t.anchorOffset),s=e.viewport;if((F.ios||F.chrome)&&n!=r&&Math.min(n,r)<=o.main.from&&Math.max(n,r)>=o.main.to&&(s.from>0||s.to<e.state.doc.length)){let t=Math.min(n,r),i=Math.max(n,r),a=s.from-t,o=s.to-i;a!=0&&a!=1&&t!=0||o!=0&&o!=-1&&i!=e.state.doc.length||(n=0,r=e.state.doc.length)}if(e.inputState.composing>-1&&o.ranges.length>1)this.newSel=o.replaceRange(O.range(r,n));else if(e.lineWrapping&&r==n&&!(o.main.empty&&o.main.head==n)&&e.inputState.lastTouchTime>Date.now()-100){let t=e.coordsAtPos(n,-1),r=0;t&&(r=e.inputState.lastTouchY<=t.bottom?-1:1),this.newSel=O.create([O.cursor(n,r)])}else this.newSel=O.single(r,n)}}};function rs(e,t,n,r){if(e.isComposite()){let i=-1,a=-1,o=-1,s=-1;for(let c=0,l=r,u=r;c<e.children.length;c++){let r=e.children[c],d=l+r.length;if(l<t&&d>n)return rs(r,t,n,l);if(d>=t&&i==-1&&(i=c,a=l),l>n&&r.dom.parentNode==e.dom){o=c,s=u;break}u=d,l=d+r.breakAfter}return{from:a,to:s<0?r+e.length:s,startDOM:(i?e.children[i-1].dom.nextSibling:null)||e.dom.firstChild,endDOM:o<e.children.length&&o>=0?e.children[o].dom:null}}return e.isText()?{from:r,to:r+e.length,startDOM:e.dom,endDOM:e.dom.nextSibling}:null}function is(e,t){let n,{newSel:r}=t,{state:i}=e,a=i.selection.main,o=e.inputState.lastKeyTime>Date.now()-100?e.inputState.lastKeyCode:-1;if(t.bounds){let{from:e,to:r}=t.bounds,s=a.from,c=null;(o===8||F.android&&t.text.length<r-e)&&(s=a.to,c=`end`);let l=i.doc.sliceString(e,r,Zo),u,d;!a.empty&&a.from>=e&&a.to<=r&&(t.typeOver||l!=t.text)&&l.slice(0,a.from-e)==t.text.slice(0,a.from-e)&&l.slice(a.to-e)==t.text.slice(u=t.text.length-(l.length-(a.to-e)))?n={from:a.from,to:a.to,insert:w.of(t.text.slice(a.from-e,u).split(Zo))}:(d=ss(l,t.text,s-e,c))&&(F.chrome&&o==13&&d.toB==d.from+2&&t.text.slice(d.from,d.toB)==`￿￿`&&d.toB--,n={from:e+d.from,to:e+d.toA,insert:w.of(t.text.slice(d.from,d.toB).split(Zo))})}else r&&(!e.hasFocus&&i.facet(Na)||us(r,a))&&(r=null);if(!n&&!r)return!1;if((F.mac||F.android)&&n&&n.from==n.to&&n.from==a.head-1&&/^\. ?$/.test(n.insert.toString())&&e.contentDOM.getAttribute(`autocorrect`)==`off`?(r&&n.insert.length==2&&(r=O.single(r.main.anchor-1,r.main.head-1)),n={from:n.from,to:n.to,insert:w.of([n.insert.toString().replace(`.`,` `)])}):i.doc.lineAt(a.from).to<a.to&&e.docView.lineHasWidget(a.to)&&e.inputState.insertingTextAt>Date.now()-50?n={from:a.from,to:a.to,insert:i.toText(e.inputState.insertingText)}:F.chrome&&n&&n.from==n.to&&n.from==a.head&&n.insert.toString()==`
 `&&e.lineWrapping&&(r&&=O.single(r.main.anchor-1,r.main.head-1),n={from:a.from,to:a.to,insert:w.of([` `])}),n)return as(e,n,r,o);if(r&&!us(r,a)){let t=!1,n=`select`;return e.inputState.lastSelectionTime>Date.now()-50&&(e.inputState.lastSelectionOrigin==`select`&&(t=!0),n=e.inputState.lastSelectionOrigin,n==`select.pointer`&&(r=Ko(i.facet(Ha).map(t=>t(e)),r))),e.dispatch({selection:r,scrollIntoView:t,userEvent:n}),!0}return!1}function as(e,t,n,r=-1){if(F.ios&&e.inputState.flushIOSKey(t))return!0;let i=e.state.selection.main;if(F.android&&(t.to==i.to&&(t.from==i.from||t.from==i.from-1&&e.state.sliceDoc(t.from,i.from)==` `)&&t.insert.length==1&&t.insert.lines==2&&Ui(e.contentDOM,`Enter`,13)||(t.from==i.from-1&&t.to==i.to&&t.insert.length==0||r==8&&t.insert.length<t.to-t.from&&t.to>i.head)&&Ui(e.contentDOM,`Backspace`,8)||t.from==i.from&&t.to==i.to+1&&t.insert.length==0&&Ui(e.contentDOM,`Delete`,46)))return!0;let a=t.insert.toString();e.inputState.composing>=0&&e.inputState.composing++;let o,s=()=>o||=os(e,t,n);return e.state.facet(Sa).some(n=>n(e,t.from,t.to,a,s))||e.dispatch(s()),!0}function os(e,t,n){let r,i=e.state,a=i.selection.main,o=-1;if(t.from==t.to&&t.from<a.from||t.from>a.to){let n=t.from<a.from?-1:1,r=n<0?a.from:a.to,s=Go(i.facet(Ha).map(t=>t(e)),r,n);t.from==s&&(o=s)}if(o>-1)r={changes:t,selection:O.cursor(t.from+t.insert.length,-1)};else if(t.from>=a.from&&t.to<=a.to&&t.to-t.from>=(a.to-a.from)/3&&(!n||n.main.empty&&n.main.from==t.from+t.insert.length)&&e.inputState.composing<0){let n=a.from<t.from?i.sliceDoc(a.from,t.from):``,o=a.to>t.to?i.sliceDoc(t.to,a.to):``;r=i.replaceSelection(e.state.toText(n+t.insert.sliceString(0,void 0,e.state.lineBreak)+o))}else{let o=i.changes(t),s=n&&n.main.to<=o.newLength?n.main:void 0;if(i.selection.ranges.length>1&&(e.inputState.composing>=0||e.inputState.compositionPendingChange)&&t.to<=a.to+10&&t.to>=a.to-10){let c=e.state.sliceDoc(t.from,t.to),l,u=n&&Oo(e,n.main.head);if(u){let e=t.insert.length-(t.to-t.from);l={from:u.from,to:u.to-e}}else l=e.state.doc.lineAt(a.head);let d=a.to-t.to;r=i.changeByRange(n=>{if(n.from==a.from&&n.to==a.to)return{changes:o,range:s||n.map(o)};let r=n.to-d,u=r-c.length;if(e.state.sliceDoc(u,r)!=c||r>=l.from&&u<=l.to)return{range:n};let f=i.changes({from:u,to:r,insert:t.insert}),p=n.to-a.to;return{changes:f,range:s?O.range(Math.max(0,s.anchor+p),Math.max(0,s.head+p)):n.map(f)}})}else r={changes:o,selection:s&&i.selection.replaceRange(s)}}let s=`input.type`;return(e.composing||e.inputState.compositionPendingChange&&e.inputState.compositionEndedAt>Date.now()-50)&&(e.inputState.compositionPendingChange=!1,s+=`.compose`,e.inputState.compositionFirstChange&&(s+=`.start`,e.inputState.compositionFirstChange=!1)),i.update(r,{userEvent:s,scrollIntoView:!0})}function ss(e,t,n,r){let i=Math.min(e.length,t.length),a=0;for(;a<i&&e.charCodeAt(a)==t.charCodeAt(a);)a++;if(a==i&&e.length==t.length)return null;let o=e.length,s=t.length;for(;o>0&&s>0&&e.charCodeAt(o-1)==t.charCodeAt(s-1);)o--,s--;if(r==`end`){let e=Math.max(0,a-Math.min(o,s));n-=o+e-a}if(o<a&&e.length<t.length){let e=n<=a&&n>=o?a-n:0;a-=e,s=a+(s-o),o=a}else if(s<a){let e=n<=a&&n>=s?a-n:0;a-=e,o=a+(o-s),s=a}return{from:a,toA:o,toB:s}}function cs(e){let t=[];if(e.root.activeElement!=e.contentDOM)return t;let{anchorNode:n,anchorOffset:r,focusNode:i,focusOffset:a}=e.observer.selectionRange;return n&&(t.push(new ts(n,r)),(i!=n||a!=r)&&t.push(new ts(i,a))),t}function ls(e,t){if(e.length==0)return null;let n=e[0].pos,r=e.length==2?e[1].pos:n;return n<0||r<0?null:n==r?O.create([O.cursor(r+t,-1)]):O.single(n+t,r+t)}function us(e,t){return t.head==e.main.head&&t.anchor==e.main.anchor}var ds=class{setSelectionOrigin(e){this.lastSelectionOrigin=e,this.lastSelectionTime=Date.now()}constructor(e){this.view=e,this.lastKeyCode=0,this.lastKeyTime=0,this.touchActive=!1,this.lastTouchTime=0,this.lastTouchX=0,this.lastTouchY=0,this.lastFocusTime=0,this.lastScrollTop=0,this.lastScrollLeft=0,this.lastWheelEvent=0,this.pendingIOSKey=void 0,this.lastIOSMomentumScroll=0,this.tabFocusMode=-1,this.lastSelectionOrigin=null,this.lastSelectionTime=0,this.lastContextMenu=0,this.scrollHandlers=[],this.handlers=Object.create(null),this.composing=-1,this.compositionFirstChange=null,this.compositionEndedAt=0,this.compositionPendingKey=!1,this.compositionPendingChange=!1,this.insertingText=``,this.insertingTextAt=0,this.mouseSelection=null,this.draggedContent=null,this.handleEvent=this.handleEvent.bind(this),this.notifiedFocused=e.hasFocus,F.safari&&e.contentDOM.addEventListener(`input`,()=>null),F.gecko&&Js(e.contentDOM.ownerDocument)}handleEvent(e){Ts(this.view,e)&&!this.ignoreDuringComposition(e)&&(e.type==`keydown`&&this.keydown(e)||(this.view.updateState==0?this.runHandlers(e.type,e):Promise.resolve().then(()=>this.runHandlers(e.type,e))))}runHandlers(e,t){let n=this.handlers[e];if(n){for(let e of n.observers)e(this.view,t);for(let e of n.handlers){if(t.defaultPrevented)break;if(e(this.view,t)){t.preventDefault();break}}}}ensureHandlers(e){let t=ms(e),n=this.handlers,r=this.view.contentDOM;for(let e in t)if(e!=`scroll`){let i=!t[e].handlers.length,a=n[e];a&&i!=!a.handlers.length&&(r.removeEventListener(e,this.handleEvent),a=null),a||r.addEventListener(e,this.handleEvent,{passive:i})}for(let e in n)e!=`scroll`&&!t[e]&&r.removeEventListener(e,this.handleEvent);this.handlers=t}keydown(e){if(this.lastKeyCode=e.keyCode,this.lastKeyTime=Date.now(),e.keyCode==9&&this.tabFocusMode>-1&&(!this.tabFocusMode||Date.now()<=this.tabFocusMode))return!0;if(this.tabFocusMode>0&&e.keyCode!=27&&_s.indexOf(e.keyCode)<0&&(this.tabFocusMode=-1),F.android&&F.chrome&&!e.synthetic&&(e.keyCode==13||e.keyCode==8))return this.view.observer.delayAndroidKey(e.key,e.keyCode),!0;if(F.ios&&!e.synthetic&&!e.altKey&&!e.metaKey&&(hs.some(t=>t.keyCode==e.keyCode)&&!e.ctrlKey||gs.indexOf(e.key)>-1&&e.ctrlKey)){let t={ctrlKey:e.ctrlKey,altKey:e.altKey,metaKey:e.metaKey,shiftKey:e.shiftKey};t.shiftKey&&F.ios&&!/^(off|none)$/.test(this.view.contentDOM.autocapitalize)&&fs(this.view.win)&&(t.shiftKey=!1);let n=this.pendingIOSKey={key:e.key,keyCode:e.keyCode,mods:t};return setTimeout(()=>{this.pendingIOSKey==n&&this.flushIOSKey()},50),!0}return e.keyCode!=229&&this.view.observer.forceFlush(),!1}flushIOSKey(e){let t=this.pendingIOSKey;return!t||this.view.observer.pendingRecords().length||t.key==`Enter`&&e&&e.from<e.to&&/^\S+$/.test(e.insert.toString())?!1:(this.pendingIOSKey=void 0,Ui(this.view.contentDOM,t.key,t.keyCode,t.mods))}ignoreDuringComposition(e){return!/^key/.test(e.type)||e.synthetic?!1:this.composing>0?!0:F.safari&&!F.ios&&this.compositionPendingKey&&Date.now()-this.compositionEndedAt<100?(this.compositionPendingKey=!1,!0):!1}startMouseSelection(e){this.mouseSelection&&this.mouseSelection.destroy(),this.mouseSelection=e}update(e){this.view.observer.update(e),this.mouseSelection&&this.mouseSelection.update(e),this.draggedContent&&e.docChanged&&(this.draggedContent=this.draggedContent.map(e.changes)),e.transactions.length&&(this.lastKeyCode=this.lastSelectionTime=0)}destroy(){this.mouseSelection&&this.mouseSelection.destroy()}};function fs(e){return e.visualViewport?e.visualViewport.height*e.visualViewport.scale/e.document.documentElement.clientHeight<.85:!1}function ps(e,t){return(n,r)=>{try{return t.call(e,r,n)}catch(e){Ma(n.state,e)}}}function ms(e){let t=Object.create(null);function n(e){return t[e]||(t[e]={observers:[],handlers:[]})}for(let t of e){let e=t.spec,r=e&&e.plugin.domEventHandlers,i=e&&e.plugin.domEventObservers;if(r)for(let e in r){let i=r[e];i&&n(e).handlers.push(ps(t.value,i))}if(i)for(let e in i){let r=i[e];r&&n(e).observers.push(ps(t.value,r))}}for(let e in Es)n(e).handlers.push(Es[e]);for(let e in Ds)n(e).observers.push(Ds[e]);return t}var hs=[{key:`Backspace`,keyCode:8,inputType:`deleteContentBackward`},{key:`Enter`,keyCode:13,inputType:`insertParagraph`},{key:`Enter`,keyCode:13,inputType:`insertLineBreak`},{key:`Delete`,keyCode:46,inputType:`deleteContentForward`}],gs=`dthko`,_s=[16,17,18,20,91,92,224,225],vs=6;function ys(e){return Math.max(0,e)*.7+8}function bs(e,t){return Math.max(Math.abs(e.clientX-t.clientX),Math.abs(e.clientY-t.clientY))}var xs=class{constructor(e,t,n,r){this.view=e,this.startEvent=t,this.style=n,this.mustSelect=r,this.scrollSpeed={x:0,y:0},this.scrolling=-1,this.lastEvent=t,this.scrollParents=Fi(e.contentDOM),this.atoms=e.state.facet(Ha).map(t=>t(e));let i=e.contentDOM.ownerDocument;i.addEventListener(`mousemove`,this.move=this.move.bind(this)),i.addEventListener(`mouseup`,this.up=this.up.bind(this)),this.extend=t.shiftKey,this.multiple=e.state.facet(M.allowMultipleSelections)&&Ss(e,t),this.dragging=ws(e,t)&&Ls(t)==1?null:!1}start(e){this.dragging===!1&&this.select(e)}move(e){if(e.buttons==0)return this.destroy();if(this.dragging||this.dragging==null&&bs(this.startEvent,e)<10)return;this.select(this.lastEvent=e);let t=0,n=0,r=0,i=0,a=this.view.win.innerWidth,o=this.view.win.innerHeight;this.scrollParents.x&&({left:r,right:a}=this.scrollParents.x.getBoundingClientRect()),this.scrollParents.y&&({top:i,bottom:o}=this.scrollParents.y.getBoundingClientRect());let s=qa(this.view);e.clientX-s.left<=r+vs?t=-ys(r-e.clientX):e.clientX+s.right>=a-vs&&(t=ys(e.clientX-a)),e.clientY-s.top<=i+vs?n=-ys(i-e.clientY):e.clientY+s.bottom>=o-vs&&(n=ys(e.clientY-o)),this.setScrollSpeed(t,n)}up(e){this.dragging??this.select(this.lastEvent),this.dragging||e.preventDefault(),this.destroy()}destroy(){this.setScrollSpeed(0,0);let e=this.view.contentDOM.ownerDocument;e.removeEventListener(`mousemove`,this.move),e.removeEventListener(`mouseup`,this.up),this.view.inputState.mouseSelection=this.view.inputState.draggedContent=null}setScrollSpeed(e,t){this.scrollSpeed={x:e,y:t},e||t?this.scrolling<0&&(this.scrolling=setInterval(()=>this.scroll(),50)):this.scrolling>-1&&(clearInterval(this.scrolling),this.scrolling=-1)}scroll(){let{x:e,y:t}=this.scrollSpeed;e&&this.scrollParents.x&&(this.scrollParents.x.scrollLeft+=e,e=0),t&&this.scrollParents.y&&(this.scrollParents.y.scrollTop+=t,t=0),(e||t)&&this.view.win.scrollBy(e,t),this.dragging===!1&&this.select(this.lastEvent)}select(e){let{view:t}=this,n=Ko(this.atoms,this.style.get(e,this.extend,this.multiple));(this.mustSelect||!n.eq(t.state.selection,this.dragging===!1))&&this.view.dispatch({selection:n,userEvent:`select.pointer`}),this.mustSelect=!1}update(e){e.transactions.some(e=>e.isUserEvent(`input.type`))?this.destroy():this.style.update(e)&&setTimeout(()=>this.select(this.lastEvent),20)}};function Ss(e,t){let n=e.state.facet(_a);return n.length?n[0](t):F.mac?t.metaKey:t.ctrlKey}function Cs(e,t){let n=e.state.facet(va);return n.length?n[0](t):F.mac?!t.altKey:!t.ctrlKey}function ws(e,t){let{main:n}=e.state.selection;if(n.empty)return!1;let r=Si(e.root);if(!r||r.rangeCount==0)return!0;let i=r.getRangeAt(0).getClientRects();for(let e=0;e<i.length;e++){let n=i[e];if(n.left<=t.clientX&&n.right>=t.clientX&&n.top<=t.clientY&&n.bottom>=t.clientY)return!0}return!1}function Ts(e,t){if(!t.bubbles)return!0;if(t.defaultPrevented)return!1;for(let n=t.target,r;n!=e.contentDOM;n=n.parentNode)if(!n||n.nodeType==11||(r=H.get(n))&&r.isWidget()&&!r.isHidden&&r.widget.ignoreEvent(t))return!1;return!0}var Es=Object.create(null),Ds=Object.create(null),Os=F.ie&&F.ie_version<15||F.ios&&F.webkit_version<604;function ks(e){let t=e.dom.parentNode;if(!t)return;let n=t.appendChild(document.createElement(`textarea`));n.style.cssText=`position: fixed; left: -10000px; top: 10px`,n.focus(),setTimeout(()=>{e.focus(),n.remove(),js(e,n.value)},50)}function As(e,t,n){for(let r of e.facet(t))n=r(n,e);return n}function js(e,t){t=As(e.state,wa,t);let{state:n}=e,r,i=1,a=n.toText(t),o=a.lines==n.selection.ranges.length;if(Us!=null&&n.selection.ranges.every(e=>e.empty)&&Us==a.toString()){let e=-1;r=n.changeByRange(r=>{let s=n.doc.lineAt(r.from);if(s.from==e)return{range:r};e=s.from;let c=n.toText((o?a.line(i++).text:t)+n.lineBreak);return{changes:{from:s.from,insert:c},range:O.cursor(r.from+c.length,-1)}})}else r=o?n.changeByRange(e=>{let t=a.line(i++);return{changes:{from:e.from,to:e.to,insert:t.text},range:O.cursor(e.from+t.length,-1)}}):n.replaceSelection(a);e.dispatch(r,{userEvent:`input.paste`,scrollIntoView:!0})}Ds.scroll=e=>{let t=e.inputState;t.lastScrollTop=e.scrollDOM.scrollTop,t.lastScrollLeft=e.scrollDOM.scrollLeft,F.ios&&!t.touchActive&&(t.lastIOSMomentumScroll=Date.now())},Ds.wheel=Ds.mousewheel=e=>{e.inputState.lastWheelEvent=Date.now()},Es.keydown=(e,t)=>(e.inputState.setSelectionOrigin(`select`),t.keyCode==27&&e.inputState.tabFocusMode!=0&&(e.inputState.tabFocusMode=Date.now()+2e3),!1),Ds.touchstart=(e,t)=>{let n=e.inputState,r=t.targetTouches[0];n.touchActive=!0,n.lastTouchTime=Date.now(),r&&(n.lastTouchX=r.clientX,n.lastTouchY=r.clientY),n.setSelectionOrigin(`select.pointer`)},Ds.touchmove=e=>{e.inputState.setSelectionOrigin(`select.pointer`)},Ds.touchend=(e,t)=>{e.inputState.touchActive=!1},Es.mousedown=(e,t)=>{if(e.observer.flush(),e.inputState.lastTouchTime>Date.now()-2e3)return!1;let n=null;for(let r of e.state.facet(ya))if(n=r(e,t),n)break;if(!n&&t.button==0&&(n=Rs(e,t)),n){let r=!e.hasFocus;e.inputState.startMouseSelection(new xs(e,t,n,r)),r&&e.observer.ignore(()=>{Bi(e.contentDOM);let t=e.root.activeElement;t&&!t.contains(e.contentDOM)&&t.blur()});let i=e.inputState.mouseSelection;if(i)return i.start(t),i.dragging===!1}else e.inputState.setSelectionOrigin(`select.pointer`);return!1};function Ms(e,t,n,r){if(r==1)return O.cursor(t,n);if(r==2)return Ro(e.state,t,n);{let r=e.docView.lineAt(t,n),i=e.state.doc.lineAt(r?r.posAtEnd:t),a=r?r.posAtStart:i.from,o=r?r.posAtEnd:i.to;return o<e.state.doc.length&&o==i.to&&o++,O.undirectionalRange(a,o)}}var Ns=F.ie&&F.ie_version<=11,Ps=null,Fs=0,Is=0;function Ls(e){if(!Ns)return e.detail;let t=Ps,n=Is;return Ps=e,Is=Date.now(),Fs=!t||n>Date.now()-400&&Math.abs(t.clientX-e.clientX)<2&&Math.abs(t.clientY-e.clientY)<2?(Fs+1)%3:1}function Rs(e,t){let n=e.posAndSideAtCoords({x:t.clientX,y:t.clientY},!1),r=Ls(t),i=e.state.selection;return{update(e){e.docChanged&&(n.pos=e.changes.mapPos(n.pos),i=i.map(e.changes))},get(t,a,o){let s=e.posAndSideAtCoords({x:t.clientX,y:t.clientY},!1),c,l=Ms(e,s.pos,s.assoc,r);if(n.pos!=s.pos&&!a){let t=Ms(e,n.pos,n.assoc,r),i=Math.min(t.from,l.from),a=Math.max(t.to,l.to);l=i<l.from?O.range(i,a,l.assoc):O.range(a,i,l.assoc)}return a?i.replaceRange(i.main.extend(l.from,l.to,l.assoc)):o&&r==1&&i.ranges.length>1&&(c=zs(i,s.pos))?c:o?i.addRange(l):O.create([l])}}}function zs(e,t){for(let n=0;n<e.ranges.length;n++){let{from:r,to:i}=e.ranges[n];if(r<=t&&i>=t)return O.create(e.ranges.slice(0,n).concat(e.ranges.slice(n+1)),e.mainIndex==n?0:e.mainIndex-+(e.mainIndex>n))}return null}Es.dragstart=(e,t)=>{let{selection:{main:n}}=e.state;if(t.target.draggable){let r=e.docView.tile.nearest(t.target);if(r&&r.isWidget()){let e=r.posAtStart,t=e+r.length;(e>=n.to||t<=n.from)&&(n=O.undirectionalRange(e,t))}}let{inputState:r}=e;return r.mouseSelection&&(r.mouseSelection.dragging=!0),r.draggedContent=n,t.dataTransfer&&(t.dataTransfer.setData(`Text`,As(e.state,Ta,e.state.sliceDoc(n.from,n.to))),t.dataTransfer.effectAllowed=`copyMove`),!1},Es.dragend=e=>(e.inputState.draggedContent=null,!1);function Bs(e,t,n,r){if(n=As(e.state,wa,n),!n)return;let i=e.posAtCoords({x:t.clientX,y:t.clientY},!1),{draggedContent:a}=e.inputState,o=r&&a&&Cs(e,t)?{from:a.from,to:a.to}:null,s={from:i,insert:n},c=e.state.changes(o?[o,s]:s);e.focus(),e.dispatch({changes:c,selection:{anchor:c.mapPos(i,-1),head:c.mapPos(i,1)},userEvent:o?`move.drop`:`input.drop`}),e.inputState.draggedContent=null}Es.drop=(e,t)=>{if(!t.dataTransfer)return!1;if(e.state.readOnly)return!0;let n=t.dataTransfer.files;if(n&&n.length){let r=Array(n.length),i=0,a=()=>{++i==n.length&&Bs(e,t,r.filter(e=>e!=null).join(e.state.lineBreak),!1)};for(let e=0;e<n.length;e++){let t=new FileReader;t.onerror=a,t.onload=()=>{/[\x00-\x08\x0e-\x1f]{2}/.test(t.result)||(r[e]=t.result),a()},t.readAsText(n[e])}return!0}{let n=t.dataTransfer.getData(`Text`);if(n)return Bs(e,t,n,!0),!0}return!1},Es.paste=(e,t)=>{if(e.state.readOnly)return!0;e.observer.flush();let n=Os?null:t.clipboardData;return n?(js(e,n.getData(`text/plain`)||n.getData(`text/uri-list`)),!0):(ks(e),!1)};function Vs(e,t){let n=e.dom.parentNode;if(!n)return;let r=n.appendChild(document.createElement(`textarea`));r.style.cssText=`position: fixed; left: -10000px; top: 10px`,r.value=t,r.focus(),r.selectionEnd=t.length,r.selectionStart=0,setTimeout(()=>{r.remove(),e.focus()},50)}function Hs(e){let t=[],n=[],r=!1;for(let r of e.selection.ranges)r.empty||(t.push(e.sliceDoc(r.from,r.to)),n.push(r));if(!t.length){let i=-1;for(let{from:r}of e.selection.ranges){let a=e.doc.lineAt(r);a.number>i&&(t.push(a.text),n.push({from:a.from,to:Math.min(e.doc.length,a.to+1)})),i=a.number}r=!0}return{text:As(e,Ta,t.join(e.lineBreak)),ranges:n,linewise:r}}var Us=null;Es.copy=Es.cut=(e,t)=>{if(!wi(e.contentDOM,e.observer.selectionRange))return!1;let{text:n,ranges:r,linewise:i}=Hs(e.state);if(!n&&!i)return!1;Us=i?n:null,t.type==`cut`&&!e.state.readOnly&&e.dispatch({changes:r,scrollIntoView:!0,userEvent:`delete.cut`});let a=Os?null:t.clipboardData;return a?(a.clearData(),a.setData(`text/plain`,n),!0):(Vs(e,n),!1)};var Ws=Qn.define();function Gs(e,t){let n=[];for(let r of e.facet(Ca)){let i=r(e,t);i&&n.push(i)}return n.length?e.update({effects:n,annotations:Ws.of(!0)}):null}function Ks(e){setTimeout(()=>{let t=e.hasFocus;if(t!=e.inputState.notifiedFocused){let n=Gs(e.state,t);n?e.dispatch(n):e.update([])}},10)}Ds.focus=e=>{e.inputState.lastFocusTime=Date.now(),!e.scrollDOM.scrollTop&&(e.inputState.lastScrollTop||e.inputState.lastScrollLeft)&&(e.scrollDOM.scrollTop=e.inputState.lastScrollTop,e.scrollDOM.scrollLeft=e.inputState.lastScrollLeft),Ks(e)},Ds.blur=e=>{e.observer.clearSelectionRange(),Ks(e)},Ds.compositionstart=Ds.compositionupdate=(e,t)=>{if(!e.observer.editContext&&(e.inputState.compositionFirstChange??(e.inputState.compositionFirstChange=!0),e.inputState.composing<0)){let{main:t}=e.state.selection;!t.empty&&e.lineBlockAt(t.from).from!=e.lineBlockAt(t.to).from&&!e.state.readOnly&&e.dispatch({changes:e.state.selection.ranges.filter(e=>!e.empty).map(e=>({from:e.from,to:e.to})),userEvent:`input`}),e.inputState.composing=0}},Ds.compositionend=e=>{e.observer.editContext||(e.inputState.composing=-1,e.inputState.compositionEndedAt=Date.now(),e.inputState.compositionPendingKey=!0,e.inputState.compositionPendingChange=e.observer.pendingRecords().length>0,e.inputState.compositionFirstChange=null,F.chrome&&F.android?e.observer.flushSoon():e.inputState.compositionPendingChange?Promise.resolve().then(()=>e.observer.flush()):setTimeout(()=>{e.inputState.composing<0&&e.docView.hasComposition&&e.update([])},50))},Ds.contextmenu=e=>{e.inputState.lastContextMenu=Date.now()},Es.beforeinput=(e,t)=>{if((t.inputType==`insertText`||t.inputType==`insertCompositionText`)&&(e.inputState.insertingText=t.data,e.inputState.insertingTextAt=Date.now()),t.inputType==`insertReplacementText`&&e.observer.editContext){let n=t.dataTransfer?.getData(`text/plain`),r=t.getTargetRanges();if(n&&r.length){let t=r[0];return as(e,{from:e.posAtDOM(t.startContainer,t.startOffset),to:e.posAtDOM(t.endContainer,t.endOffset),insert:e.state.toText(n)},null),!0}}let n;if(F.chrome&&F.android&&(n=hs.find(e=>e.inputType==t.inputType))&&(e.observer.delayAndroidKey(n.key,n.keyCode),n.key==`Backspace`||n.key==`Delete`)){let t=window.visualViewport?.height||0;setTimeout(()=>{(window.visualViewport?.height||0)>t+10&&e.hasFocus&&(e.contentDOM.blur(),e.focus())},100)}return F.ios&&t.inputType==`deleteContentForward`&&e.observer.flushSoon(),F.safari&&t.inputType==`insertText`&&e.inputState.composing>=0&&setTimeout(()=>Ds.compositionend(e,t),20),!1};var qs=new Set;function Js(e){qs.has(e)||(qs.add(e),e.addEventListener(`copy`,()=>{}),e.addEventListener(`cut`,()=>{}))}var Ys=[`pre-wrap`,`normal`,`pre-line`,`break-spaces`],Xs=!1;function Zs(){Xs=!1}var Qs=class{constructor(e){this.lineWrapping=e,this.doc=w.empty,this.heightSamples={},this.lineHeight=14,this.charWidth=7,this.textHeight=14,this.lineLength=30}heightForGap(e,t){let n=this.doc.lineAt(t).number-this.doc.lineAt(e).number+1;return this.lineWrapping&&(n+=Math.max(0,Math.ceil((t-e-n*this.lineLength*.5)/this.lineLength))),this.lineHeight*n}heightForLine(e){return this.lineWrapping?(1+Math.max(0,Math.ceil((e-this.lineLength)/Math.max(1,this.lineLength-5))))*this.lineHeight:this.lineHeight}setDoc(e){return this.doc=e,this}mustRefreshForWrapping(e){return Ys.indexOf(e)>-1!=this.lineWrapping}mustRefreshForHeights(e){let t=!1;for(let n=0;n<e.length;n++){let r=e[n];r<0?n++:this.heightSamples[Math.floor(r*10)]||(t=!0,this.heightSamples[Math.floor(r*10)]=!0)}return t}refresh(e,t,n,r,i,a){let o=Ys.indexOf(e)>-1,s=Math.abs(t-this.lineHeight)>.3||this.lineWrapping!=o;if(this.lineWrapping=o,this.lineHeight=t,this.charWidth=n,this.textHeight=r,this.lineLength=i,s){this.heightSamples={};for(let e=0;e<a.length;e++){let t=a[e];t<0?e++:this.heightSamples[Math.floor(t*10)]=!0}}return s}},$s=class{constructor(e,t){this.from=e,this.heights=t,this.index=0}get more(){return this.index<this.heights.length}},ec=class e{constructor(e,t,n,r,i){this.from=e,this.length=t,this.top=n,this.height=r,this._content=i}get type(){return typeof this._content==`number`?I.Text:Array.isArray(this._content)?this._content:this._content.type}get to(){return this.from+this.length}get bottom(){return this.top+this.height}get widget(){return this._content instanceof gi?this._content.widget:null}get widgetLineBreaks(){return typeof this._content==`number`?this._content:0}join(t){let n=(Array.isArray(this._content)?this._content:[this]).concat(Array.isArray(t._content)?t._content:[t]);return new e(this.from,this.length+t.length,this.top,this.height+t.height,n)}},U=(function(e){return e[e.ByPos=0]=`ByPos`,e[e.ByHeight=1]=`ByHeight`,e[e.ByPosNoHeight=2]=`ByPosNoHeight`,e})(U||={}),tc=.001,nc=class e{constructor(e,t,n=2){this.length=e,this.height=t,this.flags=n}get outdated(){return(this.flags&2)>0}set outdated(e){this.flags=(e?2:0)|this.flags&-3}setHeight(e){this.height!=e&&(Math.abs(this.height-e)>tc&&(Xs=!0),this.height=e)}replace(t,n,r){return e.of(r)}decomposeLeft(e,t){t.push(this)}decomposeRight(e,t){t.push(this)}applyChanges(e,t,n,r){let i=this,a=n.doc;for(let o=r.length-1;o>=0;o--){let{fromA:s,toA:c,fromB:l,toB:u}=r[o],d=i.lineAt(s,U.ByPosNoHeight,n.setDoc(t),0,0),f=d.to>=c?d:i.lineAt(c,U.ByPosNoHeight,n,0,0);for(u+=f.to-c,c=f.to;o>0&&d.from<=r[o-1].toA;)s=r[o-1].fromA,l=r[o-1].fromB,o--,s<d.from&&(d=i.lineAt(s,U.ByPosNoHeight,n,0,0));l+=d.from-s,s=d.from;let p=dc.build(n.setDoc(a),e,l,u);i=rc(i,i.replace(s,c,p))}return i.updateHeight(n,0)}static empty(){return new oc(0,0,0)}static of(t){if(t.length==1)return t[0];let n=0,r=t.length,i=0,a=0;for(;;)if(n==r){if(i>a*2){let e=t[n-1];e.break?t.splice(--n,1,e.left,null,e.right):t.splice(--n,1,e.left,e.right),r+=1+e.break,i-=e.size}else if(a>i*2){let e=t[r];e.break?t.splice(r,1,e.left,null,e.right):t.splice(r,1,e.left,e.right),r+=2+e.break,a-=e.size}else break}else if(i<a){let e=t[n++];e&&(i+=e.size)}else{let e=t[--r];e&&(a+=e.size)}let o=!1;return t[n-1]==null?(o=!0,n--):t[n]??(o=!0,r++),new cc(e.of(t.slice(0,n)),o,e.of(t.slice(r)))}};function rc(e,t){return e==t?e:(e.constructor!=t.constructor&&(Xs=!0),t)}nc.prototype.size=1;var ic=L.replace({}),ac=class extends nc{constructor(e,t,n){super(e,t),this.deco=n,this.spaceAbove=0}mainBlock(e,t){return new ec(t,this.length,e+this.spaceAbove,this.height-this.spaceAbove,this.deco||0)}blockAt(e,t,n,r){return this.spaceAbove&&e<n+this.spaceAbove?new ec(r,0,n,this.spaceAbove,ic):this.mainBlock(n,r)}lineAt(e,t,n,r,i){let a=this.mainBlock(r,i);return this.spaceAbove?this.blockAt(0,n,r,i).join(a):a}forEachLine(e,t,n,r,i,a){e<=i+this.length&&t>=i&&a(this.lineAt(0,U.ByPos,n,r,i))}setMeasuredHeight(e){let t=e.heights[e.index++];t<0?(this.spaceAbove=-t,t=e.heights[e.index++]):this.spaceAbove=0,this.setHeight(t)}updateHeight(e,t=0,n=!1,r){return r&&r.from<=t&&r.more&&this.setMeasuredHeight(r),this.outdated=!1,this}toString(){return`block(${this.length})`}},oc=class e extends ac{constructor(e,t,n){super(e,t,null),this.collapsed=0,this.widgetHeight=0,this.breaks=0,this.spaceAbove=n}mainBlock(e,t){return new ec(t,this.length,e+this.spaceAbove,this.height-this.spaceAbove,this.breaks)}replace(t,n,r){let i=r[0];return r.length==1&&(i instanceof e||i instanceof sc&&i.flags&4)&&Math.abs(this.length-i.length)<10?(i instanceof sc?i=new e(i.length,this.height,this.spaceAbove):i.height=this.height,this.outdated||(i.outdated=!1),i):nc.of(r)}updateHeight(e,t=0,n=!1,r){return r&&r.from<=t&&r.more?this.setMeasuredHeight(r):(n||this.outdated)&&(this.spaceAbove=0,this.setHeight(Math.max(this.widgetHeight,e.heightForLine(this.length-this.collapsed))+this.breaks*e.lineHeight)),this.outdated=!1,this}toString(){return`line(${this.length}${this.collapsed?-this.collapsed:``}${this.widgetHeight?`:`+this.widgetHeight:``})`}},sc=class e extends nc{constructor(e){super(e,0)}heightMetrics(e,t){let n=e.doc.lineAt(t).number,r=e.doc.lineAt(t+this.length).number,i=r-n+1,a,o=0;if(e.lineWrapping){let t=Math.min(this.height,e.lineHeight*i);a=t/i,this.length>i+1&&(o=(this.height-t)/(this.length-i-1))}else a=this.height/i;return{firstLine:n,lastLine:r,perLine:a,perChar:o}}blockAt(e,t,n,r){let{firstLine:i,lastLine:a,perLine:o,perChar:s}=this.heightMetrics(t,r);if(t.lineWrapping){let i=r+(e<t.lineHeight?0:Math.round(Math.max(0,Math.min(1,(e-n)/this.height))*this.length)),a=t.doc.lineAt(i),c=o+a.length*s,l=Math.max(n,e-c/2);return new ec(a.from,a.length,l,c,0)}{let r=Math.max(0,Math.min(a-i,Math.floor((e-n)/o))),{from:s,length:c}=t.doc.line(i+r);return new ec(s,c,n+o*r,o,0)}}lineAt(e,t,n,r,i){if(t==U.ByHeight)return this.blockAt(e,n,r,i);if(t==U.ByPosNoHeight){let{from:t,to:r}=n.doc.lineAt(e);return new ec(t,r-t,0,0,0)}let{firstLine:a,perLine:o,perChar:s}=this.heightMetrics(n,i),c=n.doc.lineAt(e),l=o+c.length*s,u=c.number-a,d=r+o*u+s*(c.from-i-u);return new ec(c.from,c.length,Math.max(r,Math.min(d,r+this.height-l)),l,0)}forEachLine(e,t,n,r,i,a){e=Math.max(e,i),t=Math.min(t,i+this.length);let{firstLine:o,perLine:s,perChar:c}=this.heightMetrics(n,i);for(let l=e,u=r;l<=t;){let t=n.doc.lineAt(l);if(l==e){let n=t.number-o;u+=s*n+c*(e-i-n)}let r=s+c*t.length;a(new ec(t.from,t.length,u,r,0)),u+=r,l=t.to+1}}replace(t,n,r){let i=this.length-n;if(i>0){let t=r[r.length-1];t instanceof e?r[r.length-1]=new e(t.length+i):r.push(null,new e(i-1))}if(t>0){let n=r[0];n instanceof e?r[0]=new e(t+n.length):r.unshift(new e(t-1),null)}return nc.of(r)}decomposeLeft(t,n){n.push(new e(t-1),null)}decomposeRight(t,n){n.push(null,new e(this.length-t-1))}updateHeight(t,n=0,r=!1,i){let a=n+this.length;if(i&&i.from<=n+this.length&&i.more){let r=[],o=Math.max(n,i.from),s=-1;for(i.from>n&&r.push(new e(i.from-n-1).updateHeight(t,n));o<=a&&i.more;){let e=t.doc.lineAt(o).length;r.length&&r.push(null);let n=i.heights[i.index++],a=0;n<0&&(a=-n,n=i.heights[i.index++]),s==-1?s=n:Math.abs(n-s)>=tc&&(s=-2);let c=new oc(e,n,a);c.outdated=!1,r.push(c),o+=e+1}o<=a&&r.push(null,new e(a-o).updateHeight(t,o));let c=nc.of(r);return(s<0||Math.abs(c.height-this.height)>=tc||Math.abs(s-this.heightMetrics(t,n).perLine)>=tc)&&(Xs=!0),rc(this,c)}return(r||this.outdated)&&(this.setHeight(t.heightForGap(n,n+this.length)),this.outdated=!1),this}toString(){return`gap(${this.length})`}},cc=class extends nc{constructor(e,t,n){super(e.length+ +!!t+n.length,e.height+n.height,+!!t|(e.outdated||n.outdated?2:0)),this.left=e,this.right=n,this.size=e.size+n.size}get break(){return this.flags&1}blockAt(e,t,n,r){let i=n+this.left.height;return e<i?this.left.blockAt(e,t,n,r):this.right.blockAt(e,t,i,r+this.left.length+this.break)}lineAt(e,t,n,r,i){let a=r+this.left.height,o=i+this.left.length+this.break,s=t==U.ByHeight?e<a:e<o,c=s?this.left.lineAt(e,t,n,r,i):this.right.lineAt(e,t,n,a,o);if(this.break||(s?c.to<o:c.from>o))return c;let l=t==U.ByPosNoHeight?U.ByPosNoHeight:U.ByPos;return s?c.join(this.right.lineAt(o,l,n,a,o)):this.left.lineAt(o,l,n,r,i).join(c)}forEachLine(e,t,n,r,i,a){let o=r+this.left.height,s=i+this.left.length+this.break;if(this.break)e<s&&this.left.forEachLine(e,t,n,r,i,a),t>=s&&this.right.forEachLine(e,t,n,o,s,a);else{let c=this.lineAt(s,U.ByPos,n,r,i);e<c.from&&this.left.forEachLine(e,Math.min(t,c.from-1),n,r,i,a),c.to>=e&&c.from<=t&&a(c),t>c.to&&this.right.forEachLine(Math.max(e,c.to+1),t,n,o,s,a)}}replace(e,t,n){let r=this.left.length+this.break;if(t<r)return this.balanced(this.left.replace(e,t,n),this.right);if(e>this.left.length)return this.balanced(this.left,this.right.replace(e-r,t-r,n));let i=[];e>0&&this.decomposeLeft(e,i);let a=i.length;for(let e of n)i.push(e);if(e>0&&lc(i,a-1),t<this.length){let e=i.length;this.decomposeRight(t,i),lc(i,e)}return nc.of(i)}decomposeLeft(e,t){let n=this.left.length;if(e<=n)return this.left.decomposeLeft(e,t);t.push(this.left),this.break&&(n++,e>=n&&t.push(null)),e>n&&this.right.decomposeLeft(e-n,t)}decomposeRight(e,t){let n=this.left.length,r=n+this.break;if(e>=r)return this.right.decomposeRight(e-r,t);e<n&&this.left.decomposeRight(e,t),this.break&&e<r&&t.push(null),t.push(this.right)}balanced(e,t){return e.size>2*t.size||t.size>2*e.size?nc.of(this.break?[e,null,t]:[e,t]):(this.left=rc(this.left,e),this.right=rc(this.right,t),this.setHeight(e.height+t.height),this.outdated=e.outdated||t.outdated,this.size=e.size+t.size,this.length=e.length+this.break+t.length,this)}updateHeight(e,t=0,n=!1,r){let{left:i,right:a}=this,o=t+i.length+this.break,s=null;return r&&r.from<=t+i.length&&r.more?s=i=i.updateHeight(e,t,n,r):i.updateHeight(e,t,n),r&&r.from<=o+a.length&&r.more?s=a=a.updateHeight(e,o,n,r):a.updateHeight(e,o,n),s?this.balanced(i,a):(this.height=this.left.height+this.right.height,this.outdated=!1,this)}toString(){return this.left+(this.break?` `:`-`)+this.right}};function lc(e,t){let n,r;e[t]==null&&(n=e[t-1])instanceof sc&&(r=e[t+1])instanceof sc&&e.splice(t-1,3,new sc(n.length+1+r.length))}var uc=5,dc=class e{constructor(e,t){this.pos=e,this.oracle=t,this.nodes=[],this.lineStart=-1,this.lineEnd=-1,this.covering=null,this.writtenTo=e}get isCovered(){return this.covering&&this.nodes[this.nodes.length-1]==this.covering}span(e,t){if(this.lineStart>-1){let e=Math.min(t,this.lineEnd),n=this.nodes[this.nodes.length-1];n instanceof oc?n.length+=e-this.pos:(e>this.pos||!this.isCovered)&&this.nodes.push(new oc(e-this.pos,-1,0)),this.writtenTo=e,t>e&&(this.nodes.push(null),this.writtenTo++,this.lineStart=-1)}this.pos=t}point(e,t,n){if(e<t||n.heightRelevant){let r=n.widget?n.widget.estimatedHeight:0,i=n.widget?n.widget.lineBreaks:0;r<0&&(r=this.oracle.lineHeight);let a=t-e;n.block?this.addBlock(new ac(a,r,n)):(a||i||r>=uc)&&this.addLineDeco(r,i,a)}else t>e&&this.span(e,t);this.lineEnd>-1&&this.lineEnd<this.pos&&(this.lineEnd=this.oracle.doc.lineAt(this.pos).to)}enterLine(){if(this.lineStart>-1)return;let{from:e,to:t}=this.oracle.doc.lineAt(this.pos);this.lineStart=e,this.lineEnd=t,this.writtenTo<e&&((this.writtenTo<e-1||this.nodes[this.nodes.length-1]==null)&&this.nodes.push(this.blankContent(this.writtenTo,e-1)),this.nodes.push(null)),this.pos>e&&this.nodes.push(new oc(this.pos-e,-1,0)),this.writtenTo=this.pos}blankContent(e,t){let n=new sc(t-e);return this.oracle.doc.lineAt(e).to==t&&(n.flags|=4),n}ensureLine(){this.enterLine();let e=this.nodes.length?this.nodes[this.nodes.length-1]:null;if(e instanceof oc)return e;let t=new oc(0,-1,0);return this.nodes.push(t),t}addBlock(e){this.enterLine();let t=e.deco;t&&t.startSide>0&&!this.isCovered&&this.ensureLine(),this.nodes.push(e),this.writtenTo=this.pos+=e.length,t&&t.endSide>0&&(this.covering=e)}addLineDeco(e,t,n){let r=this.ensureLine();r.length+=n,r.collapsed+=n,r.widgetHeight=Math.max(r.widgetHeight,e),r.breaks+=t,this.writtenTo=this.pos+=n}finish(e){let t=this.nodes.length==0?null:this.nodes[this.nodes.length-1];this.lineStart>-1&&!(t instanceof oc)&&!this.isCovered?this.nodes.push(new oc(0,-1,0)):(this.writtenTo<this.pos||t==null)&&this.nodes.push(this.blankContent(this.writtenTo,this.pos));let n=e;for(let e of this.nodes)e instanceof oc&&e.updateHeight(this.oracle,n),n+=e?e.length:1;return this.nodes}static build(t,n,r,i){let a=new e(r,t);return N.spans(n,r,i,a,0),a.finish(r)}};function fc(e,t,n){let r=new pc;return N.compare(e,t,n,r,0),r.changes}var pc=class{constructor(){this.changes=[]}compareRange(){}comparePoint(e,t,n,r){(e<t||n&&n.heightRelevant||r&&r.heightRelevant)&&yi(e,t,this.changes,5)}};function mc(e,t){let n=e.getBoundingClientRect(),r=e.ownerDocument,i=r.defaultView||window,a=Math.max(0,n.left),o=Math.min(i.innerWidth,n.right),s=Math.max(0,n.top),c=Math.min(i.innerHeight,n.bottom);for(let t=e.parentNode;t&&t!=r.body;)if(R(t)){let n=window.getComputedStyle(t);if((t.scrollHeight>t.clientHeight||t.scrollWidth>t.clientWidth)&&n.overflow!=`visible`){let n=t.getBoundingClientRect();a=Math.max(a,n.left),o=Math.min(o,n.right),s=Math.max(s,n.top),c=Math.min(t==e.parentNode?i.innerHeight:c,n.bottom)}t=n.position==`absolute`||n.position==`fixed`?t.offsetParent:t.parentNode}else if(t.nodeType==11)t=t.host;else break;return{left:a-n.left,right:Math.max(a,o)-n.left,top:s-(n.top+t),bottom:Math.max(s,c)-(n.top+t)}}function hc(e){let t=e.getBoundingClientRect(),n=e.ownerDocument.defaultView||window;return t.left<n.innerWidth&&t.right>0&&t.top<n.innerHeight&&t.bottom>0}function gc(e,t){let n=e.getBoundingClientRect();return{left:0,right:n.right-n.left,top:t,bottom:n.bottom-(n.top+t)}}var _c=class{constructor(e,t,n,r){this.from=e,this.to=t,this.size=n,this.displaySize=r}static same(e,t){if(e.length!=t.length)return!1;for(let n=0;n<e.length;n++){let r=e[n],i=t[n];if(r.from!=i.from||r.to!=i.to||r.size!=i.size)return!1}return!0}draw(e,t){return L.replace({widget:new vc(this.displaySize*(t?e.scaleY:e.scaleX),t)}).range(this.from,this.to)}},vc=class extends pi{constructor(e,t){super(),this.size=e,this.vertical=t}eq(e){return e.size==this.size&&e.vertical==this.vertical}toDOM(){let e=document.createElement(`div`);return this.vertical?e.style.height=this.size+`px`:(e.style.width=this.size+`px`,e.style.height=`2px`,e.style.display=`inline-block`),e}get estimatedHeight(){return this.vertical?this.size:-1}},yc=class{constructor(e,t){this.view=e,this.state=t,this.pixelViewport={left:0,right:window.innerWidth,top:0,bottom:0},this.inView=!0,this.paddingTop=0,this.paddingBottom=0,this.contentDOMWidth=0,this.contentDOMHeight=0,this.editorHeight=0,this.editorWidth=0,this.scaleX=1,this.scaleY=1,this.scrollOffset=0,this.scrolledToBottom=!1,this.scrollAnchorPos=0,this.scrollAnchorHeight=-1,this.scaler=Tc,this.scrollTarget=null,this.printing=!1,this.mustMeasureContent=!0,this.defaultTextDirection=z.LTR,this.visibleRanges=[],this.mustEnforceCursorAssoc=!1;let n=t.facet(Ra).some(e=>typeof e!=`function`&&e.class==`cm-lineWrapping`);this.heightOracle=new Qs(n),this.stateDeco=Ec(t),this.heightMap=nc.empty().applyChanges(this.stateDeco,w.empty,this.heightOracle.setDoc(t.doc),[new Ya(0,0,0,t.doc.length)]);for(let e=0;e<2&&(this.viewport=this.getViewport(0,null),this.updateForViewport());e++);this.updateViewportLines(),this.lineGaps=this.ensureLineGaps([]),this.lineGapDeco=L.set(this.lineGaps.map(e=>e.draw(this,!1))),this.scrollParent=e.scrollDOM,this.computeVisibleRanges()}updateForViewport(){let e=[this.viewport],{main:t}=this.state.selection;for(let n=0;n<=1;n++){let r=n?t.head:t.anchor;if(!e.some(({from:e,to:t})=>r>=e&&r<=t)){let{from:t,to:n}=this.lineBlockAt(r);e.push(new bc(t,n))}}return this.viewports=e.sort((e,t)=>e.from-t.from),this.updateScaler()}updateScaler(){let e=this.scaler;return this.scaler=this.heightMap.height<=7e6?Tc:Dc.get(this.heightOracle,this.heightMap,this.viewports),e.eq(this.scaler)?0:2}updateViewportLines(){this.viewportLines=[],this.heightMap.forEachLine(this.viewport.from,this.viewport.to,this.heightOracle.setDoc(this.state.doc),0,0,e=>{this.viewportLines.push(Oc(e,this.scaler))})}update(e,t=null){this.state=e.state;let n=this.stateDeco;this.stateDeco=Ec(this.state);let r=e.changedRanges,i=Ya.extendWithRanges(r,fc(n,this.stateDeco,e?e.changes:yn.empty(this.state.doc.length))),a=this.heightMap.height,o=this.scrolledToBottom?null:this.scrollAnchorAt(this.scrollOffset);Zs(),this.heightMap=this.heightMap.applyChanges(this.stateDeco,e.startState.doc,this.heightOracle.setDoc(this.state.doc),i),(this.heightMap.height!=a||Xs)&&(e.flags|=2),o?(this.scrollAnchorPos=e.changes.mapPos(o.from,-1),this.scrollAnchorHeight=o.top):(this.scrollAnchorPos=-1,this.scrollAnchorHeight=a);let s=i.length?this.mapViewport(this.viewport,e.changes):this.viewport;(t&&(t.range.head<s.from||t.range.head>s.to)||!this.viewportIsAppropriate(s))&&(s=this.getViewport(0,t));let c=s.from!=this.viewport.from||s.to!=this.viewport.to;this.viewport=s,e.flags|=this.updateForViewport(),(c||!e.changes.empty||e.flags&2)&&this.updateViewportLines(),(this.lineGaps.length||this.viewport.to-this.viewport.from>4e3)&&this.updateLineGaps(this.ensureLineGaps(this.mapLineGaps(this.lineGaps,e.changes))),e.flags|=this.computeVisibleRanges(e.changes),t&&(this.scrollTarget=t),!this.mustEnforceCursorAssoc&&(e.selectionSet||e.focusChanged)&&e.view.lineWrapping&&e.state.selection.main.empty&&e.state.selection.main.assoc&&!e.state.facet(Da)&&(this.mustEnforceCursorAssoc=!0)}measure(){let{view:e}=this,t=e.contentDOM,n=window.getComputedStyle(t),r=this.heightOracle,i=n.whiteSpace;this.defaultTextDirection=n.direction==`rtl`?z.RTL:z.LTR;let a=this.heightOracle.mustRefreshForWrapping(i)||this.mustMeasureContent===`refresh`,o=t.getBoundingClientRect(),s=a||this.mustMeasureContent||this.contentDOMHeight!=o.height;this.contentDOMHeight=o.height,this.mustMeasureContent=!1;let c=0,l=0;if(o.width&&o.height){let{scaleX:e,scaleY:n}=Ni(t,o);(e>.005&&Math.abs(this.scaleX-e)>.005||n>.005&&Math.abs(this.scaleY-n)>.005)&&(this.scaleX=e,this.scaleY=n,c|=16,a=s=!0)}let u=(parseInt(n.paddingTop)||0)*this.scaleY,d=(parseInt(n.paddingBottom)||0)*this.scaleY;(this.paddingTop!=u||this.paddingBottom!=d)&&(this.paddingTop=u,this.paddingBottom=d,c|=18),this.editorWidth!=e.scrollDOM.clientWidth&&(r.lineWrapping&&(s=!0),this.editorWidth=e.scrollDOM.clientWidth,c|=16);let f=Fi(this.view.contentDOM,!1).y;f!=this.scrollParent&&(this.scrollParent=f,this.scrollAnchorHeight=-1,this.scrollOffset=0);let p=this.getScrollOffset();this.scrollOffset!=p&&(this.scrollAnchorHeight=-1,this.scrollOffset=p),this.scrolledToBottom=Ki(this.scrollParent||e.win);let m=(this.printing?gc:mc)(t,this.paddingTop),h=m.top-this.pixelViewport.top,g=m.bottom-this.pixelViewport.bottom;this.pixelViewport=m;let _=this.pixelViewport.bottom>this.pixelViewport.top&&this.pixelViewport.right>this.pixelViewport.left;if(_!=this.inView&&(this.inView=_,_&&(s=!0)),!this.inView&&!this.scrollTarget&&!hc(e.dom))return 0;let v=o.width;if((this.contentDOMWidth!=v||this.editorHeight!=e.scrollDOM.clientHeight)&&(this.contentDOMWidth=o.width,this.editorHeight=e.scrollDOM.clientHeight,c|=16),s){let t=e.docView.measureVisibleLineHeights(this.viewport);if(r.mustRefreshForHeights(t)&&(a=!0),a||r.lineWrapping&&Math.abs(v-this.contentDOMWidth)>r.charWidth){let{lineHeight:n,charWidth:o,textHeight:s}=e.docView.measureTextSize();a=n>0&&r.refresh(i,n,o,s,Math.max(5,v/o),t),a&&(e.docView.minWidth=0,c|=16)}h>0&&g>0?l=Math.max(h,g):h<0&&g<0&&(l=Math.min(h,g)),Zs();for(let n of this.viewports){let i=n.from==this.viewport.from?t:e.docView.measureVisibleLineHeights(n);this.heightMap=(a?nc.empty().applyChanges(this.stateDeco,w.empty,this.heightOracle,[new Ya(0,0,0,e.state.doc.length)]):this.heightMap).updateHeight(r,0,a,new $s(n.from,i))}Xs&&(c|=2)}let y=!this.viewportIsAppropriate(this.viewport,l)||this.scrollTarget&&(this.scrollTarget.range.head<this.viewport.from||this.scrollTarget.range.head>this.viewport.to);return y&&(c&2&&(c|=this.updateScaler()),this.viewport=this.getViewport(l,this.scrollTarget),c|=this.updateForViewport()),(c&2||y)&&this.updateViewportLines(),(this.lineGaps.length||this.viewport.to-this.viewport.from>4e3)&&this.updateLineGaps(this.ensureLineGaps(a?[]:this.lineGaps,e)),c|=this.computeVisibleRanges(),this.mustEnforceCursorAssoc&&(this.mustEnforceCursorAssoc=!1,e.docView.enforceCursorAssoc()),c}get visibleTop(){return this.scaler.fromDOM(this.pixelViewport.top)}get visibleBottom(){return this.scaler.fromDOM(this.pixelViewport.bottom)}getViewport(e,t){let n=.5-Math.max(-.5,Math.min(.5,e/1e3/2)),r=this.heightMap,i=this.heightOracle,{visibleTop:a,visibleBottom:o}=this,s=new bc(r.lineAt(a-n*1e3,U.ByHeight,i,0,0).from,r.lineAt(o+(1-n)*1e3,U.ByHeight,i,0,0).to);if(t){let{head:e}=t.range;if(e<s.from||e>s.to){let n=Math.min(this.editorHeight,this.pixelViewport.bottom-this.pixelViewport.top),a=r.lineAt(e,U.ByPos,i,0,0),o;o=t.y==`center`?(a.top+a.bottom)/2-n/2:t.y==`start`||t.y==`nearest`&&e<s.from?a.top:a.bottom-n,s=new bc(r.lineAt(o-500,U.ByHeight,i,0,0).from,r.lineAt(o+n+500,U.ByHeight,i,0,0).to)}}return s}mapViewport(e,t){let n=t.mapPos(e.from,-1),r=t.mapPos(e.to,1);return new bc(this.heightMap.lineAt(n,U.ByPos,this.heightOracle,0,0).from,this.heightMap.lineAt(r,U.ByPos,this.heightOracle,0,0).to)}viewportIsAppropriate({from:e,to:t},n=0){if(!this.inView)return!0;let{top:r}=this.heightMap.lineAt(e,U.ByPos,this.heightOracle,0,0),{bottom:i}=this.heightMap.lineAt(t,U.ByPos,this.heightOracle,0,0),{visibleTop:a,visibleBottom:o}=this;return(e==0||r<=a-Math.max(10,Math.min(-n,250)))&&(t==this.state.doc.length||i>=o+Math.max(10,Math.min(n,250)))&&r>a-2e3&&i<o+2e3}mapLineGaps(e,t){if(!e.length||t.empty)return e;let n=[];for(let r of e)t.touchesRange(r.from,r.to)||n.push(new _c(t.mapPos(r.from),t.mapPos(r.to),r.size,r.displaySize));return n}ensureLineGaps(e,t){let n=this.heightOracle.lineWrapping,r=n?1e4:2e3,i=r>>1,a=r<<1;if(this.defaultTextDirection!=z.LTR&&!n)return[];let o=[],s=(r,a,c,l)=>{if(a-r<i)return;let u=this.state.selection.main,d=[u.from];u.empty||d.push(u.to);for(let e of d)if(e>r&&e<a){s(r,e-10,c,l),s(e+10,a,c,l);return}let f=wc(e,e=>e.from>=c.from&&e.to<=c.to&&Math.abs(e.from-r)<i&&Math.abs(e.to-a)<i&&!d.some(t=>e.from<t&&e.to>t));if(!f){if(a<c.to&&t&&n&&t.visibleRanges.some(e=>e.from<=a&&e.to>=a)){let e=t.moveToLineBoundary(O.cursor(a),!1,!0).head;e>r&&(a=e)}let e=this.gapSize(c,r,a,l);f=new _c(r,a,e,n||e<2e6?e:2e6)}o.push(f)},c=t=>{if(t.length<a||t.type!=I.Text)return;let i=xc(t.from,t.to,this.stateDeco);if(i.total<a)return;let o=this.scrollTarget?this.scrollTarget.range.head:null,c,l;if(n){let e=r/this.heightOracle.lineLength*this.heightOracle.lineHeight,n,a;if(o!=null){let r=Cc(i,o),s=((this.visibleBottom-this.visibleTop)/2+e)/t.height;n=r-s,a=r+s}else n=(this.visibleTop-t.top-e)/t.height,a=(this.visibleBottom-t.top+e)/t.height;c=Sc(i,n),l=Sc(i,a)}else{let n=i.total*this.heightOracle.charWidth,a=r*this.heightOracle.charWidth,s=0;if(n>2e6)for(let n of e)n.from>=t.from&&n.from<t.to&&n.size!=n.displaySize&&n.from*this.heightOracle.charWidth+s<this.pixelViewport.left&&(s=n.size-n.displaySize);let u=this.pixelViewport.left+s,d=this.pixelViewport.right+s,f,p;if(o!=null){let e=Cc(i,o),t=((d-u)/2+a)/n;f=e-t,p=e+t}else f=(u-a)/n,p=(d+a)/n;c=Sc(i,f),l=Sc(i,p)}c>t.from&&s(t.from,c,t,i),l<t.to&&s(l,t.to,t,i)};for(let e of this.viewportLines)Array.isArray(e.type)?e.type.forEach(c):c(e);return o}gapSize(e,t,n,r){let i=Cc(r,n)-Cc(r,t);return this.heightOracle.lineWrapping?e.height*i:r.total*this.heightOracle.charWidth*i}updateLineGaps(e){_c.same(e,this.lineGaps)||(this.lineGaps=e,this.lineGapDeco=L.set(e.map(e=>e.draw(this,this.heightOracle.lineWrapping))))}computeVisibleRanges(e){let t=this.stateDeco;this.lineGaps.length&&(t=t.concat(this.lineGapDeco));let n=[];N.spans(t,this.viewport.from,this.viewport.to,{span(e,t){n.push({from:e,to:t})},point(){}},20);let r=0;if(n.length!=this.visibleRanges.length)r=12;else for(let t=0;t<n.length&&!(r&8);t++){let i=this.visibleRanges[t],a=n[t];(i.from!=a.from||i.to!=a.to)&&(r|=4,e&&e.mapPos(i.from,-1)==a.from&&e.mapPos(i.to,1)==a.to||(r|=8))}return this.visibleRanges=n,r}lineBlockAt(e){return e>=this.viewport.from&&e<=this.viewport.to&&this.viewportLines.find(t=>t.from<=e&&t.to>=e)||Oc(this.heightMap.lineAt(e,U.ByPos,this.heightOracle,0,0),this.scaler)}lineBlockAtHeight(e){return e>=this.viewportLines[0].top&&e<=this.viewportLines[this.viewportLines.length-1].bottom&&this.viewportLines.find(t=>t.top<=e&&t.bottom>=e)||Oc(this.heightMap.lineAt(this.scaler.fromDOM(e),U.ByHeight,this.heightOracle,0,0),this.scaler)}getScrollOffset(){return this.scrollParent==this.view.scrollDOM?this.scrollParent.scrollTop*this.scaleY:(this.scrollParent?this.scrollParent.getBoundingClientRect().top:0)-this.view.contentDOM.getBoundingClientRect().top}scrollAnchorAt(e){let t=this.lineBlockAtHeight(e+12-this.paddingTop);return t.from>=this.viewport.from||this.viewportLines[0].top-e>200?t:this.viewportLines[0]}elementAtHeight(e){return Oc(this.heightMap.blockAt(this.scaler.fromDOM(e),this.heightOracle,0,0),this.scaler)}get docHeight(){return this.scaler.toDOM(this.heightMap.height)}get contentHeight(){return this.docHeight+this.paddingTop+this.paddingBottom}},bc=class{constructor(e,t){this.from=e,this.to=t}};function xc(e,t,n){let r=[],i=e,a=0;return N.spans(n,e,t,{span(){},point(e,t){e>i&&(r.push({from:i,to:e}),a+=e-i),i=t}},20),i<t&&(r.push({from:i,to:t}),a+=t-i),{total:a,ranges:r}}function Sc({total:e,ranges:t},n){if(n<=0)return t[0].from;if(n>=1)return t[t.length-1].to;let r=Math.floor(e*n);for(let e=0;;e++){let{from:n,to:i}=t[e],a=i-n;if(r<=a)return n+r;r-=a}}function Cc(e,t){let n=0;for(let{from:r,to:i}of e.ranges){if(t<=i){n+=t-r;break}n+=i-r}return n/e.total}function wc(e,t){for(let n of e)if(t(n))return n}var Tc={toDOM(e){return e},fromDOM(e){return e},scale:1,eq(e){return e==this}};function Ec(e){let t=e.facet(za).filter(e=>typeof e!=`function`),n=e.facet(Va).filter(e=>typeof e!=`function`);return n.length&&t.push(N.join(n)),t}var Dc=class e{constructor(e,t){this.scale=e,this.viewports=t}static get(t,n,r){let i=0,a=0,o=0,s=r.map(({from:e,to:r})=>{let a=n.lineAt(e,U.ByPos,t,0,0).top,o=n.lineAt(r,U.ByPos,t,0,0).bottom;return i+=o-a,{from:e,to:r,top:a,bottom:o,domTop:0,domBottom:0}});if(n.height-i<10)return Tc;let c=(7e6-i)/(n.height-i);for(let e of s)e.domTop=o+(e.top-a)*c,o=e.domBottom=e.domTop+(e.bottom-e.top),a=e.bottom;return new e(c,s)}toDOM(e){for(let t=0,n=0,r=0;;t++){let i=t<this.viewports.length?this.viewports[t]:null;if(!i||e<i.top)return r+(e-n)*this.scale;if(e<=i.bottom)return i.domTop+(e-i.top);n=i.bottom,r=i.domBottom}}fromDOM(e){for(let t=0,n=0,r=0;;t++){let i=t<this.viewports.length?this.viewports[t]:null;if(!i||e<i.domTop)return n+(e-r)/this.scale;if(e<=i.domBottom)return i.top+(e-i.domTop);n=i.bottom,r=i.domBottom}}eq(t){return t instanceof e&&this.scale==t.scale&&this.viewports.length==t.viewports.length&&this.viewports.every((e,n)=>e.from==t.viewports[n].from&&e.to==t.viewports[n].to)}};function Oc(e,t){if(t.scale==1)return e;let n=t.toDOM(e.top),r=t.toDOM(e.bottom);return new ec(e.from,e.length,n,r-n,Array.isArray(e._content)?e._content.map(e=>Oc(e,t)):e._content)}var kc=k.define({combine:e=>e.join(` `)}),Ac=k.define({combine:e=>e.indexOf(!0)>-1}),jc=zr.newName(),Mc=zr.newName(),Nc=zr.newName(),Pc={"&light":`.`+Mc,"&dark":`.`+Nc};function Fc(e,t,n){return new zr(t,{finish(t){return/&/.test(t)?t.replace(/&\w*/,t=>{if(t==`&`)return e;if(!n||!n[t])throw RangeError(`Unsupported selector: ${t}`);return n[t]}):e+` `+t}})}var Ic=Fc(`.`+jc,{"&":{position:`relative !important`,boxSizing:`border-box`,"&.cm-focused":{outline:`1px dotted #212121`},display:`flex !important`,flexDirection:`column`},".cm-scroller":{display:`flex !important`,alignItems:`flex-start !important`,fontFamily:`monospace`,lineHeight:1.4,height:`100%`,overflowX:`auto`,position:`relative`,zIndex:0,overflowAnchor:`none`},".cm-content":{margin:0,flexGrow:2,flexShrink:0,display:`block`,whiteSpace:`pre`,wordWrap:`normal`,boxSizing:`border-box`,minHeight:`100%`,padding:`4px 0`,outline:`none`,"&[contenteditable=true]":{WebkitUserModify:`read-write-plaintext-only`}},".cm-lineWrapping":{whiteSpace_fallback:`pre-wrap`,whiteSpace:`break-spaces`,wordBreak:`break-word`,overflowWrap:`anywhere`,flexShrink:1},"&light .cm-content":{caretColor:`black`},"&dark .cm-content":{caretColor:`white`},".cm-line":{display:`block`,padding:`0 2px 0 6px`},".cm-layer":{userSelect:`none`,position:`absolute`,left:0,top:0,contain:`size style`,"& > *":{position:`absolute`}},"&light .cm-selectionBackground":{background:`#d9d9d9`},"&dark .cm-selectionBackground":{background:`#222`},"&light.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground":{background:`#d7d4f0`},"&dark.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground":{background:`#233`},".cm-cursorLayer":{pointerEvents:`none`},"&.cm-focused > .cm-scroller > .cm-cursorLayer":{animation:`steps(1) cm-blink 1.2s infinite`},"@keyframes cm-blink":{"0%":{},"50%":{opacity:0},"100%":{}},"@keyframes cm-blink2":{"0%":{},"50%":{opacity:0},"100%":{}},".cm-cursor, .cm-dropCursor":{borderLeft:`1.2px solid black`,marginLeft:`-0.6px`,pointerEvents:`none`},".cm-cursor":{display:`none`},"&dark .cm-cursor":{borderLeftColor:`#ddd`},".cm-selectionHandle":{backgroundColor:`currentColor`,width:`1.5px`},".cm-selectionHandle-start::before, .cm-selectionHandle-end::before":{content:`""`,backgroundColor:`inherit`,borderRadius:`50%`,width:`8px`,height:`8px`,position:`absolute`,left:`-3.25px`},".cm-selectionHandle-start::before":{top:`-8px`},".cm-selectionHandle-end::before":{bottom:`-8px`},".cm-dropCursor":{position:`absolute`},"&.cm-focused > .cm-scroller > .cm-cursorLayer .cm-cursor":{display:`block`},".cm-iso":{unicodeBidi:`isolate`},".cm-announced":{position:`fixed`,top:`-10000px`},"@media print":{".cm-announced":{display:`none`}},"&light .cm-activeLine":{backgroundColor:`#cceeff44`},"&dark .cm-activeLine":{backgroundColor:`#99eeff33`},"&light .cm-specialChar":{color:`red`},"&dark .cm-specialChar":{color:`#f78`},".cm-gutters":{flexShrink:0,display:`flex`,height:`100%`,boxSizing:`border-box`,zIndex:200},".cm-gutters-before":{insetInlineStart:0},".cm-gutters-after":{insetInlineEnd:0},"&light .cm-gutters":{backgroundColor:`#f5f5f5`,color:`#6c6c6c`,border:`0px solid #ddd`,"&.cm-gutters-before":{borderRightWidth:`1px`},"&.cm-gutters-after":{borderLeftWidth:`1px`}},"&dark .cm-gutters":{backgroundColor:`#333338`,color:`#ccc`},".cm-gutter":{display:`flex !important`,flexDirection:`column`,flexShrink:0,boxSizing:`border-box`,minHeight:`100%`,overflow:`hidden`},".cm-gutterElement":{boxSizing:`border-box`},".cm-lineNumbers .cm-gutterElement":{padding:`0 3px 0 5px`,minWidth:`20px`,textAlign:`right`,whiteSpace:`nowrap`},"&light .cm-activeLineGutter":{backgroundColor:`#e2f2ff`},"&dark .cm-activeLineGutter":{backgroundColor:`#222227`},".cm-panels":{boxSizing:`border-box`,position:`sticky`,left:0,right:0,zIndex:300},"&light .cm-panels":{backgroundColor:`#f5f5f5`,color:`black`},".cm-panels-top":{top:`0`},".cm-panels-bottom":{bottom:`0`},"&light .cm-panels-top":{borderBottom:`1px solid #ddd`},"&light .cm-panels-bottom":{borderTop:`1px solid #ddd`},"&dark .cm-panels":{backgroundColor:`#333338`,color:`white`},".cm-dialog":{padding:`2px 19px 4px 6px`,position:`relative`,"& label":{fontSize:`80%`}},".cm-dialog-close":{position:`absolute`,top:`3px`,right:`4px`,backgroundColor:`inherit`,border:`none`,font:`inherit`,fontSize:`14px`,padding:`0`},".cm-tab":{display:`inline-block`,overflow:`hidden`,verticalAlign:`bottom`},".cm-widgetBuffer":{verticalAlign:`baseline`,height:`1em`,width:0,display:`inline`},".cm-placeholder":{color:`#888`,display:`inline-block`,verticalAlign:`top`,userSelect:`none`},".cm-highlightSpace":{background:`radial-gradient(circle at 50% 55%, #aaa 20%, transparent 0) no-repeat`,backgroundSize:`.4em`,backgroundPosition:`calc(min(50%, 0px)) center`},".cm-highlightTab":{backgroundImage:`url('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="200" height="20"><path stroke="%23888" stroke-width="1" fill="none" d="M1 10H196L190 5M190 15L196 10M197 4L197 16"/></svg>')`,backgroundSize:`auto 100%`,backgroundPosition:`right 90%`,backgroundRepeat:`no-repeat`},".cm-trailingSpace":{backgroundColor:`#ff332255`},".cm-button":{verticalAlign:`middle`,color:`inherit`,fontSize:`70%`,padding:`.2em 1em`,borderRadius:`1px`},"&light .cm-button":{backgroundImage:`linear-gradient(#eff1f5, #d9d9df)`,border:`1px solid #888`,"&:active":{backgroundImage:`linear-gradient(#b4b4b4, #d0d3d6)`}},"&dark .cm-button":{backgroundImage:`linear-gradient(#393939, #111)`,border:`1px solid #888`,"&:active":{backgroundImage:`linear-gradient(#111, #333)`}},".cm-textfield":{verticalAlign:`middle`,color:`inherit`,fontSize:`70%`,border:`1px solid silver`,padding:`.2em .5em`},"&light .cm-textfield":{backgroundColor:`white`},"&dark .cm-textfield":{border:`1px solid #555`,backgroundColor:`inherit`}},Pc),Lc={childList:!0,characterData:!0,subtree:!0,attributes:!0,characterDataOldValue:!0},Rc=F.ie&&F.ie_version<=11,zc=class{constructor(e){this.view=e,this.active=!1,this.editContext=null,this.selectionRange=new Ii,this.selectionChanged=!1,this.delayedFlush=-1,this.resizeTimeout=-1,this.queue=[],this.delayedAndroidKey=null,this.flushingAndroidKey=-1,this.lastChange=0,this.scrollTargets=[],this.intersection=null,this.resizeScroll=null,this.intersecting=!1,this.gapIntersection=null,this.gaps=[],this.printQuery=null,this.parentCheck=-1,this.dom=e.contentDOM,this.observer=new MutationObserver(t=>{for(let e of t)this.queue.push(e);(F.ie&&F.ie_version<=11||F.ios&&e.composing)&&t.some(e=>e.type==`childList`&&e.removedNodes.length||e.type==`characterData`&&e.oldValue.length>e.target.nodeValue.length)?this.flushSoon():this.flush()}),window.EditContext&&F.android&&e.constructor.EDIT_CONTEXT!==!1&&!(F.chrome&&F.chrome_version<126)&&(this.editContext=new Uc(e),e.state.facet(Na)&&(e.contentDOM.editContext=this.editContext.editContext)),Rc&&(this.onCharData=e=>{this.queue.push({target:e.target,type:`characterData`,oldValue:e.prevValue}),this.flushSoon()}),this.onSelectionChange=this.onSelectionChange.bind(this),this.onResize=this.onResize.bind(this),this.onPrint=this.onPrint.bind(this),this.onScroll=this.onScroll.bind(this),window.matchMedia&&(this.printQuery=window.matchMedia(`print`)),typeof ResizeObserver==`function`&&(this.resizeScroll=new ResizeObserver(()=>{this.view.docView?.lastUpdate<Date.now()-75&&this.onResize()}),this.resizeScroll.observe(e.scrollDOM)),this.addWindowListeners(this.win=e.win),this.start(),typeof IntersectionObserver==`function`&&(this.intersection=new IntersectionObserver(e=>{this.parentCheck<0&&(this.parentCheck=setTimeout(this.listenForScroll.bind(this),1e3)),e.length>0&&e[e.length-1].intersectionRatio>0!=this.intersecting&&(this.intersecting=!this.intersecting,this.intersecting!=this.view.inView&&this.onScrollChanged(document.createEvent(`Event`)))},{threshold:[0,.001]}),this.intersection.observe(this.dom),this.gapIntersection=new IntersectionObserver(e=>{e.length>0&&e[e.length-1].intersectionRatio>0&&this.onScrollChanged(document.createEvent(`Event`))},{})),this.listenForScroll(),this.readSelectionRange()}onScrollChanged(e){this.view.inputState.runHandlers(`scroll`,e),this.intersecting&&this.view.measure()}onScroll(e){this.intersecting&&this.flush(this.pendingRecords().length>0),this.editContext&&this.view.requestMeasure(this.editContext.measureReq),this.onScrollChanged(e)}onResize(){this.resizeTimeout<0&&(this.resizeTimeout=setTimeout(()=>{this.resizeTimeout=-1,this.view.requestMeasure()},50))}onPrint(e){(e.type!=`change`&&e.type||e.matches)&&(this.view.viewState.printing=!0,this.view.measure(),setTimeout(()=>{this.view.viewState.printing=!1,this.view.requestMeasure()},500))}updateGaps(e){if(this.gapIntersection&&(e.length!=this.gaps.length||this.gaps.some((t,n)=>t!=e[n]))){this.gapIntersection.disconnect();for(let t of e)this.gapIntersection.observe(t);this.gaps=e}}onSelectionChange(e){let t=this.selectionChanged;if(!this.readSelectionRange()||this.delayedAndroidKey)return;let{view:n}=this,r=this.selectionRange;if(n.state.facet(Na)?n.root.activeElement!=this.dom:!wi(this.dom,r))return;let i=r.anchorNode&&n.docView.tile.nearest(r.anchorNode);i&&i.isWidget()&&i.widget.ignoreEvent(e)?t||(this.selectionChanged=!1):(F.ie&&F.ie_version<=11||F.android&&F.chrome)&&!n.state.selection.main.empty&&r.focusNode&&Ei(r.focusNode,r.focusOffset,r.anchorNode,r.anchorOffset)?this.flushSoon():this.flush(!1)}readSelectionRange(){let{view:e}=this,t=Si(e.root);if(!t)return!1;let n=F.safari&&e.root.nodeType==11&&e.root.activeElement==this.dom&&Hc(this.view,t)||t;if(!n||this.selectionRange.eq(n))return!1;let r=wi(this.dom,n);return r&&!this.selectionChanged&&e.inputState.lastFocusTime>Date.now()-200&&e.inputState.lastTouchTime<Date.now()-300&&Gi(this.dom,n)?(this.view.inputState.lastFocusTime=0,e.docView.updateSelection(),!1):(this.selectionRange.setRange(n),r&&(this.selectionChanged=!0),!0)}setSelectionRange(e,t){this.selectionRange.set(e.node,e.offset,t.node,t.offset),this.selectionChanged=!1}clearSelectionRange(){this.selectionRange.set(null,0,null,0)}listenForScroll(){this.parentCheck=-1;let e=0,t=null;for(let n=this.dom;n;)if(R(n))!t&&e<this.scrollTargets.length&&this.scrollTargets[e]==n?e++:t||=this.scrollTargets.slice(0,e),t&&t.push(n),n=n.assignedSlot||n.parentNode;else if(n.nodeType==11)n=n.host;else break;if(e<this.scrollTargets.length&&!t&&(t=this.scrollTargets.slice(0,e)),t){for(let e of this.scrollTargets)e.removeEventListener(`scroll`,this.onScroll);for(let e of this.scrollTargets=t)e.addEventListener(`scroll`,this.onScroll)}}ignore(e){if(!this.active)return e();try{return this.stop(),e()}finally{this.start(),this.clear()}}start(){this.active||=(this.observer.observe(this.dom,Lc),Rc&&this.dom.addEventListener(`DOMCharacterDataModified`,this.onCharData),!0)}stop(){this.active&&(this.active=!1,this.observer.disconnect(),Rc&&this.dom.removeEventListener(`DOMCharacterDataModified`,this.onCharData))}clear(){this.processRecords(),this.queue.length=0,this.selectionChanged=!1}delayAndroidKey(e,t){if(!this.delayedAndroidKey){let e=()=>{let e=this.delayedAndroidKey;e&&(this.clearDelayedAndroidKey(),this.view.inputState.lastKeyCode=e.keyCode,this.view.inputState.lastKeyTime=Date.now(),!this.flush()&&e.force&&Ui(this.dom,e.key,e.keyCode))};this.flushingAndroidKey=this.view.win.requestAnimationFrame(e)}this.delayedAndroidKey&&e!=`Enter`||(this.delayedAndroidKey={key:e,keyCode:t,force:this.lastChange<Date.now()-50||!!this.delayedAndroidKey?.force})}clearDelayedAndroidKey(){this.win.cancelAnimationFrame(this.flushingAndroidKey),this.delayedAndroidKey=null,this.flushingAndroidKey=-1}flushSoon(){this.delayedFlush<0&&(this.delayedFlush=this.view.win.requestAnimationFrame(()=>{this.delayedFlush=-1,this.flush()}))}forceFlush(){this.delayedFlush>=0&&(this.view.win.cancelAnimationFrame(this.delayedFlush),this.delayedFlush=-1),this.flush()}pendingRecords(){for(let e of this.observer.takeRecords())this.queue.push(e);return this.queue}processRecords(){let e=this.pendingRecords();e.length&&(this.queue=[]);let t=-1,n=-1,r=!1;for(let i of e){let e=this.readMutation(i);e&&(e.typeOver&&(r=!0),t==-1?{from:t,to:n}=e:(t=Math.min(e.from,t),n=Math.max(e.to,n)))}return{from:t,to:n,typeOver:r}}readChange(){let{from:e,to:t,typeOver:n}=this.processRecords(),r=this.selectionChanged&&wi(this.dom,this.selectionRange);if(e<0&&!r)return null;e>-1&&(this.lastChange=Date.now()),this.view.inputState.lastFocusTime=0,this.selectionChanged=!1;let i=new ns(this.view,e,t,n);return this.view.docView.domChanged={newSel:i.newSel?i.newSel.main:null},i}flush(e=!0){if(this.delayedFlush>=0||this.delayedAndroidKey)return!1;e&&this.readSelectionRange();let t=this.selectionChanged,n=this.readChange();if(!n)return this.view.requestMeasure(),!1;let r=this.view.state,i=is(this.view,n);return this.view.state==r&&(n.domChanged||t)&&this.view.update([]),i}readMutation(e){let t=this.view.docView.tile.nearest(e.target);if(!t||t.isWidget())return null;if(t.markDirty(e.type==`attributes`),e.type==`childList`){let n=Bc(t,e.previousSibling||e.target.previousSibling,-1),r=Bc(t,e.nextSibling||e.target.nextSibling,1);return{from:n?t.posAfter(n):t.posAtStart,to:r?t.posBefore(r):t.posAtEnd,typeOver:!1}}return e.type==`characterData`?{from:t.posAtStart,to:t.posAtEnd,typeOver:e.target.nodeValue==e.oldValue}:null}setWindow(e){e!=this.win&&(this.removeWindowListeners(this.win),this.win=e,this.addWindowListeners(this.win))}addWindowListeners(e){e.addEventListener(`resize`,this.onResize),this.printQuery?this.printQuery.addEventListener?this.printQuery.addEventListener(`change`,this.onPrint):this.printQuery.addListener(this.onPrint):e.addEventListener(`beforeprint`,this.onPrint),e.addEventListener(`scroll`,this.onScroll),e.document.addEventListener(`selectionchange`,this.onSelectionChange)}removeWindowListeners(e){e.removeEventListener(`scroll`,this.onScroll),e.removeEventListener(`resize`,this.onResize),this.printQuery?this.printQuery.removeEventListener?this.printQuery.removeEventListener(`change`,this.onPrint):this.printQuery.removeListener(this.onPrint):e.removeEventListener(`beforeprint`,this.onPrint),e.document.removeEventListener(`selectionchange`,this.onSelectionChange)}update(e){this.editContext&&(this.editContext.update(e),e.startState.facet(Na)!=e.state.facet(Na)&&(e.view.contentDOM.editContext=e.state.facet(Na)?this.editContext.editContext:null))}destroy(){var e,t,n;this.stop(),(e=this.intersection)==null||e.disconnect(),(t=this.gapIntersection)==null||t.disconnect(),(n=this.resizeScroll)==null||n.disconnect();for(let e of this.scrollTargets)e.removeEventListener(`scroll`,this.onScroll);this.removeWindowListeners(this.win),clearTimeout(this.parentCheck),clearTimeout(this.resizeTimeout),this.win.cancelAnimationFrame(this.delayedFlush),this.win.cancelAnimationFrame(this.flushingAndroidKey),this.editContext&&(this.view.contentDOM.editContext=null,this.editContext.destroy())}};function Bc(e,t,n){for(;t;){let r=H.get(t);if(r&&r.parent==e)return r;let i=t.parentNode;t=i==e.dom?n>0?t.nextSibling:t.previousSibling:i}return null}function Vc(e,t){let n=t.startContainer,r=t.startOffset,i=t.endContainer,a=t.endOffset,o=e.docView.domAtPos(e.state.selection.main.anchor,1);return Ei(o.node,o.offset,i,a)&&([n,r,i,a]=[i,a,n,r]),{anchorNode:n,anchorOffset:r,focusNode:i,focusOffset:a}}function Hc(e,t){if(t.getComposedRanges){let n=t.getComposedRanges(e.root)[0];if(n)return Vc(e,n)}let n=null;function r(e){e.preventDefault(),e.stopImmediatePropagation(),n=e.getTargetRanges()[0]}return e.contentDOM.addEventListener(`beforeinput`,r,!0),e.dom.ownerDocument.execCommand(`indent`),e.contentDOM.removeEventListener(`beforeinput`,r,!0),n?Vc(e,n):null}var Uc=class{constructor(e){this.from=0,this.to=0,this.pendingContextChange=null,this.handlers=Object.create(null),this.composing=null,this.resetRange(e.state);let t=this.editContext=new window.EditContext({text:e.state.doc.sliceString(this.from,this.to),selectionStart:this.toContextPos(Math.max(this.from,Math.min(this.to,e.state.selection.main.anchor))),selectionEnd:this.toContextPos(e.state.selection.main.head)});this.handlers.textupdate=n=>{let r=e.state.selection.main,{anchor:i,head:a}=r,o=this.toEditorPos(n.updateRangeStart),s=this.toEditorPos(n.updateRangeEnd);e.inputState.composing>=0&&!this.composing&&(this.composing={contextBase:n.updateRangeStart,editorBase:o,drifted:!1});let c=s-o>n.text.length;o==this.from&&i<this.from?o=i:s==this.to&&i>this.to&&(s=i);let l=ss(e.state.sliceDoc(o,s),n.text,(c?r.from:r.to)-o,c?`end`:null);if(!l){let t=O.single(this.toEditorPos(n.selectionStart),this.toEditorPos(n.selectionEnd));us(t,r)||e.dispatch({selection:t,userEvent:`select`});return}let u={from:l.from+o,to:l.toA+o,insert:w.of(n.text.slice(l.from,l.toB).split(`
`))};if((F.mac||F.android)&&u.from==a-1&&/^\. ?$/.test(n.text)&&e.contentDOM.getAttribute(`autocorrect`)==`off`&&(u={from:o,to:s,insert:w.of([n.text.replace(`.`,` `)])}),this.pendingContextChange=u,!e.state.readOnly){let t=this.to-this.from+(u.to-u.from+u.insert.length);as(e,u,O.single(this.toEditorPos(n.selectionStart,t),this.toEditorPos(n.selectionEnd,t)))}this.pendingContextChange&&(this.revertPending(e.state),this.setSelection(e.state)),u.from<u.to&&!u.insert.length&&e.inputState.composing>=0&&!/[\\p{Alphabetic}\\p{Number}_]/.test(t.text.slice(Math.max(0,n.updateRangeStart-1),Math.min(t.text.length,n.updateRangeStart+1)))&&this.handlers.compositionend(n)},this.handlers.characterboundsupdate=n=>{let r=[],i=null;for(let t=this.toEditorPos(n.rangeStart),a=this.toEditorPos(n.rangeEnd);t<a;t++){let n=e.coordsForChar(t);i=n&&new DOMRect(n.left,n.top,n.right-n.left,n.bottom-n.top)||i||new DOMRect,r.push(i)}t.updateCharacterBounds(n.rangeStart,r)},this.handlers.textformatupdate=t=>{let n=[];for(let e of t.getTextFormats()){let t=e.underlineStyle,r=e.underlineThickness;if(!/none/i.test(t)&&!/none/i.test(r)){let i=this.toEditorPos(e.rangeStart),a=this.toEditorPos(e.rangeEnd);if(i<a){let e=`text-decoration: underline ${/^[a-z]/.test(t)?t+` `:t==`Dashed`?`dashed `:t==`Squiggle`?`wavy `:``}${/thin/i.test(r)?1:2}px`;n.push(L.mark({attributes:{style:e}}).range(i,a))}}}e.dispatch({effects:ja.of(L.set(n))})},this.handlers.compositionstart=()=>{e.inputState.composing<0&&(e.inputState.composing=0,e.inputState.compositionFirstChange=!0)},this.handlers.compositionend=()=>{if(e.inputState.composing=-1,e.inputState.compositionFirstChange=null,this.composing){let{drifted:t}=this.composing;this.composing=null,t&&this.reset(e.state)}};for(let e in this.handlers)t.addEventListener(e,this.handlers[e]);this.measureReq={read:e=>{let t=Si(e.root);t&&t.rangeCount&&this.editContext.updateSelectionBounds(t.getRangeAt(0).getBoundingClientRect())}}}applyEdits(e){let t=0,n=!1,r=this.pendingContextChange;return e.changes.iterChanges((i,a,o,s,c)=>{if(n)return;let l=c.length-(a-i);if(r&&a>=r.to){if(r.from==i&&r.to==a&&r.insert.eq(c)){r=this.pendingContextChange=null,t+=l,this.to+=l;return}r=null,this.revertPending(e.state)}if(i+=t,a+=t,a<=this.from)this.from+=l,this.to+=l;else if(i<this.to){if(i<this.from||a>this.to||this.to-this.from+c.length>3e4){n=!0;return}this.editContext.updateText(this.toContextPos(i),this.toContextPos(a),c.toString()),this.to+=l}t+=l}),r&&!n&&this.revertPending(e.state),!n}update(e){let t=this.pendingContextChange,n=e.startState.selection.main;this.composing&&(this.composing.drifted||!e.changes.touchesRange(n.from,n.to)&&e.transactions.some(e=>!e.isUserEvent(`input.type`)&&e.changes.touchesRange(this.from,this.to)))?(this.composing.drifted=!0,this.composing.editorBase=e.changes.mapPos(this.composing.editorBase)):!this.applyEdits(e)||!this.rangeIsValid(e.state)?(this.pendingContextChange=null,this.reset(e.state)):(e.docChanged||e.selectionSet||t)&&this.setSelection(e.state),(e.geometryChanged||e.docChanged||e.selectionSet)&&e.view.requestMeasure(this.measureReq)}resetRange(e){let{head:t}=e.selection.main;this.from=Math.max(0,t-1e4),this.to=Math.min(e.doc.length,t+1e4)}reset(e){this.resetRange(e),this.editContext.updateText(0,this.editContext.text.length,e.doc.sliceString(this.from,this.to)),this.setSelection(e)}revertPending(e){let t=this.pendingContextChange;this.pendingContextChange=null,this.editContext.updateText(this.toContextPos(t.from),this.toContextPos(t.from+t.insert.length),e.doc.sliceString(t.from,t.to))}setSelection(e){let{main:t}=e.selection,n=this.toContextPos(Math.max(this.from,Math.min(this.to,t.anchor))),r=this.toContextPos(t.head);(this.editContext.selectionStart!=n||this.editContext.selectionEnd!=r)&&this.editContext.updateSelection(n,r)}rangeIsValid(e){let{head:t}=e.selection.main;return!(this.from>0&&t-this.from<500||this.to<e.doc.length&&this.to-t<500||this.to-this.from>3e4)}toEditorPos(e,t=this.to-this.from){e=Math.min(e,t);let n=this.composing;return n&&n.drifted?n.editorBase+(e-n.contextBase):e+this.from}toContextPos(e){let t=this.composing;return t&&t.drifted?t.contextBase+(e-t.editorBase):e-this.from}destroy(){for(let e in this.handlers)this.editContext.removeEventListener(e,this.handlers[e])}},W=class e{get state(){return this.viewState.state}get viewport(){return this.viewState.viewport}get visibleRanges(){return this.viewState.visibleRanges}get inView(){return this.viewState.inView}get composing(){return!!this.inputState&&this.inputState.composing>0}get compositionStarted(){return!!this.inputState&&this.inputState.composing>=0}get root(){return this._root}get win(){return this.dom.ownerDocument.defaultView||window}constructor(e={}){this.plugins=[],this.pluginMap=new Map,this.editorAttrs={},this.contentAttrs={},this.bidiCache=[],this.destroyed=!1,this.updateState=2,this.measureScheduled=-1,this.measureRequests=[],this.clearAnnouncement=-1,this.contentDOM=document.createElement(`div`),this.scrollDOM=document.createElement(`div`),this.scrollDOM.tabIndex=-1,this.scrollDOM.className=`cm-scroller`,this.scrollDOM.appendChild(this.contentDOM),this.announceDOM=document.createElement(`div`),this.announceDOM.className=`cm-announced`,this.announceDOM.setAttribute(`aria-live`,`polite`),this.dom=document.createElement(`div`),this.dom.appendChild(this.announceDOM),this.dom.appendChild(this.scrollDOM),e.parent&&e.parent.appendChild(this.dom);let{dispatch:t}=e;this.dispatchTransactions=e.dispatchTransactions||t&&(e=>e.forEach(e=>t(e,this)))||(e=>this.update(e)),this.dispatch=this.dispatch.bind(this),this._root=e.root||Wi(e.parent)||document,this.viewState=new yc(this,e.state||M.create(e)),e.scrollTo&&e.scrollTo.is(Aa)&&(this.viewState.scrollTarget=e.scrollTo.value.clip(this.viewState.state)),this.plugins=this.state.facet(Fa).map(e=>new Ia(e));for(let e of this.plugins)e.update(this);this.observer=new zc(this),this.inputState=new ds(this),this.inputState.ensureHandlers(this.plugins),this.docView=new To(this),this.mountStyles(),this.updateAttrs(),this.updateState=0,this.requestMeasure(),document.fonts?.ready&&document.fonts.ready.then(()=>{this.viewState.mustMeasureContent=`refresh`,this.requestMeasure()})}dispatch(...e){let t=e.length==1&&e[0]instanceof tr?e:e.length==1&&Array.isArray(e[0])?e[0]:[this.state.update(...e)];this.dispatchTransactions(t,this)}update(t){if(this.updateState!=0)throw Error(`Calls to EditorView.update are not allowed while an update is in progress`);let n=!1,r=!1,i,a=this.state;for(let e of t){if(e.startState!=a)throw RangeError(`Trying to update state with a transaction that doesn't start from the previous state.`);a=e.state}if(this.destroyed){this.viewState.state=a;return}let o=this.hasFocus,s=0,c=null;t.some(e=>e.annotation(Ws))?(this.inputState.notifiedFocused=o,s=1):o!=this.inputState.notifiedFocused&&(this.inputState.notifiedFocused=o,c=Gs(a,o),c||(s=1));let l=this.observer.delayedAndroidKey,u=null;if(l?(this.observer.clearDelayedAndroidKey(),u=this.observer.readChange(),(u&&!this.state.doc.eq(a.doc)||!this.state.selection.eq(a.selection))&&(u=null)):this.observer.clear(),a.facet(M.phrases)!=this.state.facet(M.phrases))return this.setState(a);i=Xa.create(this,a,t),i.flags|=s;let d=this.viewState.scrollTarget;try{this.updateState=2;for(let n of t){if(d&&=d.map(n.changes),n.scrollIntoView){let{main:t}=n.state.selection,{x:r,y:i}=this.state.facet(e.cursorScrollMargin);d=new ka(t.empty?t:O.cursor(t.head,t.head>t.anchor?-1:1),`nearest`,`nearest`,i,r)}for(let e of n.effects)e.is(Aa)&&(d=e.value.clip(this.state))}this.viewState.update(i,d),this.bidiCache=Kc.update(this.bidiCache,i.changes),i.empty||(this.updatePlugins(i),this.inputState.update(i)),n=this.docView.update(i),this.state.facet(Ja)!=this.styleModules&&this.mountStyles(),r=this.updateAttrs(),this.showAnnouncements(t),this.docView.updateSelection(n,t.some(e=>e.isUserEvent(`select.pointer`)))}finally{this.updateState=0}if(i.startState.facet(kc)!=i.state.facet(kc)&&(this.viewState.mustMeasureContent=!0),(n||r||d||this.viewState.mustEnforceCursorAssoc||this.viewState.mustMeasureContent)&&this.requestMeasure(),n&&this.docViewUpdate(),!i.empty)for(let e of this.state.facet(xa))try{e(i)}catch(e){Ma(this.state,e,`update listener`)}(c||u)&&Promise.resolve().then(()=>{c&&this.state==c.startState&&this.dispatch(c),u&&!is(this,u)&&l.force&&Ui(this.contentDOM,l.key,l.keyCode)})}setState(e){if(this.updateState!=0)throw Error(`Calls to EditorView.setState are not allowed while an update is in progress`);if(this.destroyed){this.viewState.state=e;return}this.updateState=2;let t=this.hasFocus;try{for(let e of this.plugins)e.destroy(this);this.viewState=new yc(this,e),this.plugins=e.facet(Fa).map(e=>new Ia(e)),this.pluginMap.clear();for(let e of this.plugins)e.update(this);this.docView.destroy(),this.docView=new To(this),this.inputState.ensureHandlers(this.plugins),this.mountStyles(),this.updateAttrs(),this.bidiCache=[]}finally{this.updateState=0}t&&this.focus(),this.requestMeasure()}updatePlugins(e){let t=e.startState.facet(Fa),n=e.state.facet(Fa);if(t!=n){let r=[];for(let i of n){let n=t.indexOf(i);if(n<0)r.push(new Ia(i));else{let t=this.plugins[n];t.mustUpdate=e,r.push(t)}}for(let t of this.plugins)t.mustUpdate!=e&&t.destroy(this);this.plugins=r,this.pluginMap.clear()}else for(let t of this.plugins)t.mustUpdate=e;for(let e=0;e<this.plugins.length;e++)this.plugins[e].update(this);t!=n&&this.inputState.ensureHandlers(this.plugins)}docViewUpdate(){for(let e of this.plugins){let t=e.value;if(t&&t.docViewUpdate)try{t.docViewUpdate(this)}catch(e){Ma(this.state,e,`doc view update listener`)}}}measure(e=!0){if(this.destroyed)return;if(this.measureScheduled>-1&&this.win.cancelAnimationFrame(this.measureScheduled),this.observer.delayedAndroidKey){this.measureScheduled=-1,this.requestMeasure();return}this.measureScheduled=0,e&&this.observer.forceFlush();let t=null,n=this.viewState.scrollParent,r=this.viewState.getScrollOffset(),{scrollAnchorPos:i,scrollAnchorHeight:a,scaleY:o}=this.viewState;Math.abs(r-this.viewState.scrollOffset)>1&&(a=-1),this.viewState.scrollAnchorHeight=-1;try{for(let e=0;;e++){if(a<0){if(Ki(n||this.win))i=-1,a=this.viewState.heightMap.height/this.viewState.scaleY;else{let e=this.viewState.scrollAnchorAt(r);i=e.from,a=e.top}o=this.viewState.scaleY}this.updateState=1;let s=this.viewState.measure();if(!s&&!this.measureRequests.length&&this.viewState.scrollTarget==null)break;if(e>5){console.warn(this.measureRequests.length?`Measure loop restarted more than 5 times`:`Viewport failed to stabilize`);break}let c=[];s&4||([this.measureRequests,c]=[c,this.measureRequests]);let l=c.map(e=>{try{return e.read(this)}catch(e){return Ma(this.state,e),Gc}}),u=Xa.create(this,this.state,[]),d=!1;u.flags|=s,t?t.flags|=s:t=u,this.updateState=2,u.empty||(this.updatePlugins(u),this.inputState.update(u),this.updateAttrs(),d=this.docView.update(u),d&&this.docViewUpdate());for(let e=0;e<c.length;e++)if(l[e]!=Gc)try{let t=c[e];t.write&&t.write(l[e],this)}catch(e){Ma(this.state,e)}if(d&&this.docView.updateSelection(!0),!u.viewportChanged&&this.measureRequests.length==0){if(this.viewState.editorHeight){if(this.viewState.scrollTarget){this.docView.scrollIntoView(this.viewState.scrollTarget),this.viewState.scrollTarget=null,a=-1;continue}{let e=(i<0?this.viewState.heightMap.height:this.viewState.lineBlockAt(i).top)/this.viewState.scaleY-a/o;if((e>1||e<-1)&&!(F.ios&&this.inputState.lastIOSMomentumScroll>Date.now()-100)&&(n==this.scrollDOM||this.hasFocus||Math.max(this.inputState.lastWheelEvent,this.inputState.lastTouchTime)>Date.now()-100)){r+=e,n?i<0?n.scrollTop=n.scrollHeight:n.scrollTop+=e:this.win.scrollBy(0,e),a=-1;continue}}}break}}}finally{this.updateState=0,this.measureScheduled=-1}if(t&&!t.empty)for(let e of this.state.facet(xa))e(t)}get themeClasses(){return jc+` `+(this.state.facet(Ac)?Nc:Mc)+` `+this.state.facet(kc)}updateAttrs(){let e=qc(this,La,{class:`cm-editor`+(this.hasFocus?` cm-focused `:` `)+this.themeClasses}),t={spellcheck:`false`,autocorrect:`off`,autocapitalize:`off`,writingsuggestions:`false`,translate:`no`,contenteditable:this.state.facet(Na)?`true`:`false`,class:`cm-content`,style:`${F.tabSize}: ${this.state.tabSize}`,role:`textbox`,"aria-multiline":`true`};this.state.readOnly&&(t[`aria-readonly`]=`true`),qc(this,Ra,t);let n=this.observer.ignore(()=>{let n=di(this.contentDOM,this.contentAttrs,t),r=di(this.dom,this.editorAttrs,e);return n||r});return this.editorAttrs=e,this.contentAttrs=t,n}showAnnouncements(t){let n=!0;for(let r of t)for(let t of r.effects)if(t.is(e.announce)){n&&=(this.announceDOM.textContent=``,this.win.clearTimeout(this.clearAnnouncement),this.clearAnnouncement=this.win.setTimeout(()=>{this.announceDOM.textContent=`\xA0`},200),!1);let e=this.announceDOM.appendChild(document.createElement(`div`));e.textContent=t.value}}mountStyles(){this.styleModules=this.state.facet(Ja);let t=this.state.facet(e.cspNonce);zr.mount(this.root,this.styleModules.concat(Ic).reverse(),t?{nonce:t}:void 0)}readMeasured(){if(this.updateState==2)throw Error(`Reading the editor layout isn't allowed during an update`);this.updateState==0&&this.measureScheduled>-1&&this.measure(!1)}requestMeasure(e){if(this.measureScheduled<0&&(this.measureScheduled=this.win.requestAnimationFrame(()=>this.measure())),e){if(this.measureRequests.indexOf(e)>-1)return;if(e.key!=null){for(let t=0;t<this.measureRequests.length;t++)if(this.measureRequests[t].key===e.key){this.measureRequests[t]=e;return}}this.measureRequests.push(e)}}plugin(e){let t=this.pluginMap.get(e);return(t===void 0||t&&t.plugin!=e)&&this.pluginMap.set(e,t=this.plugins.find(t=>t.plugin==e)||null),t&&t.update(this).value}get documentTop(){return this.contentDOM.getBoundingClientRect().top+this.viewState.paddingTop}get documentPadding(){return{top:this.viewState.paddingTop,bottom:this.viewState.paddingBottom}}get scaleX(){return this.viewState.scaleX}get scaleY(){return this.viewState.scaleY}elementAtHeight(e){return this.readMeasured(),this.viewState.elementAtHeight(e)}lineBlockAtHeight(e){return this.readMeasured(),this.viewState.lineBlockAtHeight(e)}get viewportLineBlocks(){return this.viewState.viewportLines}lineBlockAt(e){return this.viewState.lineBlockAt(e)}get contentHeight(){return this.viewState.contentHeight}moveByChar(e,t,n){return qo(this,e,Ho(this,e,t,n))}moveByGroup(e,t){return qo(this,e,Ho(this,e,t,t=>Uo(this,e.head,t)))}visualLineSide(e,t){return t?O.cursor(e.to,1):O.cursor(e.from,-1)}moveToLineBoundary(e,t,n=!0){return Vo(this,e,t,n)}moveVertically(e,t,n){return qo(this,e,Wo(this,e,t,n))}domAtPos(e,t=1){return this.docView.domAtPos(e,t)}posAtDOM(e,t=0){return this.docView.posFromDOM(e,t)}posAtCoords(e,t=!0){this.readMeasured();let n=Yo(this,e,t);return n&&n.pos}posAndSideAtCoords(e,t=!0){return this.readMeasured(),Yo(this,e,t)}coordsAtPos(e,t=1){this.readMeasured();let n=this.state.doc.lineAt(e),r=this.bidiSpans(n),i=r[aa.find(r,e-n.from,-1,t)];return n.length&&(e==n.from&&t<0||e==n.to&&t>0)&&i.dir!=this.textDirectionAt(n.from)&&(e==n.to?(e=n.from+i.from,t=1):(e=n.from+i.to,t=-1)),this.docView.coordsAt(e,t,i.dir==z.RTL)}coordsForChar(e){return this.readMeasured(),this.docView.coordsForChar(e)}get defaultCharacterWidth(){return this.viewState.heightOracle.charWidth}get defaultLineHeight(){return this.viewState.heightOracle.lineHeight}get textDirection(){return this.viewState.defaultTextDirection}textDirectionAt(e){return!this.state.facet(Ea)||e<this.viewport.from||e>this.viewport.to?this.textDirection:(this.readMeasured(),this.docView.textDirectionAt(e))}get lineWrapping(){return this.viewState.heightOracle.lineWrapping}bidiSpans(e){if(e.length>Wc)return pa(e.length);let t=this.textDirectionAt(e.from),n;for(let r of this.bidiCache)if(r.from==e.from&&r.dir==t&&(r.fresh||oa(r.isolates,n=Wa(this,e))))return r.order;n||=Wa(this,e);let r=fa(e.text,t,n);return this.bidiCache.push(new Kc(e.from,e.to,t,n,!0,r)),r}get hasFocus(){return(this.dom.ownerDocument.hasFocus()||F.safari&&this.inputState?.lastContextMenu>Date.now()-3e4)&&this.root.activeElement==this.contentDOM}focus(){this.observer.ignore(()=>{Bi(this.contentDOM),this.docView.updateSelection()})}setRoot(e){this._root!=e&&(this._root=e,this.observer.setWindow((e.nodeType==9?e:e.ownerDocument).defaultView||window),this.mountStyles())}destroy(){this.root.activeElement==this.contentDOM&&this.contentDOM.blur();for(let e of this.plugins)e.destroy(this);this.plugins=[],this.inputState.destroy(),this.docView.destroy(),this.dom.remove(),this.observer.destroy(),this.win.clearTimeout(this.clearAnnouncement),this.measureScheduled>-1&&this.win.cancelAnimationFrame(this.measureScheduled),this.destroyed=!0}static scrollIntoView(e,t={}){return Aa.of(new ka(typeof e==`number`?O.cursor(e):e,t.y??`nearest`,t.x??`nearest`,t.yMargin??5,t.xMargin??5))}scrollSnapshot(){let{scrollTop:e,scrollLeft:t}=this.scrollDOM,n=this.viewState.scrollAnchorAt(e);return Aa.of(new ka(O.cursor(n.from),`start`,`start`,n.top-e,t,!0))}setTabFocusMode(e){e==null?this.inputState.tabFocusMode=this.inputState.tabFocusMode<0?0:-1:typeof e==`boolean`?this.inputState.tabFocusMode=e?0:-1:this.inputState.tabFocusMode!=0&&(this.inputState.tabFocusMode=Date.now()+e)}static domEventHandlers(e){return V.define(()=>({}),{eventHandlers:e})}static domEventObservers(e){return V.define(()=>({}),{eventObservers:e})}static theme(e,t){let n=zr.newName(),r=[kc.of(n),Ja.of(Fc(`.${n}`,e))];return t&&t.dark&&r.push(Ac.of(!0)),r}static baseTheme(e){return Ln.lowest(Ja.of(Fc(`.`+jc,e,Pc)))}static findFromDOM(e){let t=e.querySelector(`.cm-content`);return(t&&H.get(t)||H.get(e))?.root?.view||null}};W.styleModule=Ja,W.inputHandler=Sa,W.clipboardInputFilter=wa,W.clipboardOutputFilter=Ta,W.scrollHandler=Oa,W.focusChangeEffect=Ca,W.perLineTextDirection=Ea,W.exceptionSink=ba,W.updateListener=xa,W.editable=Na,W.mouseSelectionStyle=ya,W.dragMovesSelection=va,W.clickAddsSelectionRange=_a,W.decorations=za,W.blockWrappers=Ba,W.outerDecorations=Va,W.atomicRanges=Ha,W.bidiIsolatedRanges=Ua,W.cursorScrollMargin=k.define({combine:e=>{let t=5,n=5;for(let r of e)typeof r==`number`?t=n=r:{x:t,y:n}=r;return{x:t,y:n}}}),W.scrollMargins=Ka,W.darkTheme=Ac,W.cspNonce=k.define({combine:e=>e.length?e[0]:``}),W.contentAttributes=Ra,W.editorAttributes=La,W.lineWrapping=W.contentAttributes.of({class:`cm-lineWrapping`}),W.announce=A.define();var Wc=4096,Gc={},Kc=class e{constructor(e,t,n,r,i,a){this.from=e,this.to=t,this.dir=n,this.isolates=r,this.fresh=i,this.order=a}static update(t,n){if(n.empty&&!t.some(e=>e.fresh))return t;let r=[],i=t.length?t[t.length-1].dir:z.LTR;for(let a=Math.max(0,t.length-10);a<t.length;a++){let o=t[a];o.dir==i&&!n.touchesRange(o.from,o.to)&&r.push(new e(n.mapPos(o.from,1),n.mapPos(o.to,-1),o.dir,o.isolates,!1,o.order))}return r}};function qc(e,t,n){for(let r=e.state.facet(t),i=r.length-1;i>=0;i--){let t=r[i],a=typeof t==`function`?t(e):t;a&&si(a,n)}return n}var Jc=F.mac?`mac`:F.windows?`win`:F.linux?`linux`:`key`;function Yc(e,t){let n=e.split(/-(?!$)/),r=n[n.length-1];r==`Space`&&(r=` `);let i,a,o,s;for(let e=0;e<n.length-1;++e){let r=n[e];if(/^(cmd|meta|m)$/i.test(r))s=!0;else if(/^a(lt)?$/i.test(r))i=!0;else if(/^(c|ctrl|control)$/i.test(r))a=!0;else if(/^s(hift)?$/i.test(r))o=!0;else if(/^mod$/i.test(r))t==`mac`?s=!0:a=!0;else throw Error(`Unrecognized modifier name: `+r)}return i&&(r=`Alt-`+r),a&&(r=`Ctrl-`+r),s&&(r=`Meta-`+r),o&&(r=`Shift-`+r),r}function Xc(e,t,n){return t.altKey&&(e=`Alt-`+e),t.ctrlKey&&(e=`Ctrl-`+e),t.metaKey&&(e=`Meta-`+e),n!==!1&&t.shiftKey&&(e=`Shift-`+e),e}var Zc=Ln.default(W.domEventHandlers({keydown(e,t){return ol(el(t.state),e,t,`editor`)}})),Qc=k.define({enables:Zc}),$c=new WeakMap;function el(e){let t=e.facet(Qc),n=$c.get(t);return n||$c.set(t,n=il(t.reduce((e,t)=>e.concat(t),[]))),n}function tl(e,t,n){return ol(el(e.state),t,e,n)}var nl=null,rl=4e3;function il(e,t=Jc){let n=Object.create(null),r=Object.create(null),i=(e,t)=>{let n=r[e];if(n==null)r[e]=t;else if(n!=t)throw Error(`Key binding `+e+` is used both as a regular binding and as a multi-stroke prefix`)},a=(e,r,a,o,s)=>{let c=n[e]||(n[e]=Object.create(null)),l=r.split(/ (?!$)/).map(e=>Yc(e,t));for(let t=1;t<l.length;t++){let n=l.slice(0,t).join(` `);i(n,!0),c[n]||(c[n]={preventDefault:!0,stopPropagation:!1,run:[t=>{let r=nl={view:t,prefix:n,scope:e};return setTimeout(()=>{nl==r&&(nl=null)},rl),!0}]})}let u=l.join(` `);i(u,!1);let d=c[u]||(c[u]={preventDefault:!1,stopPropagation:!1,run:(c._any?.run)?.slice()||[]});a&&d.run.push(a),o&&(d.preventDefault=!0),s&&(d.stopPropagation=!0)};for(let r of e){let e=r.scope?r.scope.split(` `):[`editor`];if(r.any)for(let t of e){let e=n[t]||(n[t]=Object.create(null));e._any||={preventDefault:!1,stopPropagation:!1,run:[]};let{any:i}=r;for(let t in e)e[t].run.push(e=>i(e,al))}let i=r[t]||r.key;if(i)for(let t of e)a(t,i,r.run,r.preventDefault,r.stopPropagation),r.shift&&a(t,`Shift-`+i,r.shift,r.preventDefault,r.stopPropagation)}return n}var al=null;function ol(e,t,n,r){al=t;let i=Jr(t),a=gn(mn(i,0))==i.length&&i!=` `,o=``,s=!1,c=!1,l=!1;nl&&nl.view==n&&nl.scope==r&&(o=nl.prefix+` `,_s.indexOf(t.keyCode)<0&&(c=!0,nl=null));let u=new Set,d=e=>{if(e){for(let t of e.run)if(!u.has(t)&&(u.add(t),t(n)))return e.stopPropagation&&(l=!0),!0;e.preventDefault&&(e.stopPropagation&&(l=!0),c=!0)}return!1},f=e[r],p,m;return f&&(d(f[o+Xc(i,t,!a)])?s=!0:a&&(t.altKey||t.metaKey||t.ctrlKey)&&!(F.windows&&t.ctrlKey&&t.altKey)&&!(F.mac&&t.altKey&&!(t.ctrlKey||t.metaKey))&&(p=Hr[t.keyCode])&&p!=i?(d(f[o+Xc(p,t,!0)])||t.shiftKey&&(m=Ur[t.keyCode])!=i&&m!=p&&d(f[o+Xc(m,t,!1)]))&&(s=!0):a&&t.shiftKey&&d(f[o+Xc(i,t,!0)])&&(s=!0),!s&&d(f._any)&&(s=!0)),c&&(s=!0),s&&l&&t.stopPropagation(),al=null,s}var sl=class e{constructor(e,t,n,r,i){this.className=e,this.left=t,this.top=n,this.width=r,this.height=i}draw(){let e=document.createElement(`div`);return e.className=this.className,this.adjust(e),e}update(e,t){return t.className==this.className&&(this.adjust(e),!0)}adjust(e){e.style.left=this.left+`px`,e.style.top=this.top+`px`,this.width!=null&&(e.style.width=this.width+`px`),e.style.height=this.height+`px`}eq(e){return this.left==e.left&&this.top==e.top&&this.width==e.width&&this.height==e.height&&this.className==e.className}static forRange(t,n,r){if(r.empty){let i=t.coordsAtPos(r.head,r.assoc||1);if(!i)return[];let a=cl(t);return[new e(n,i.left-a.left,i.top-a.top,null,i.bottom-i.top)]}return ul(t,n,r)}};function cl(e){let t=e.scrollDOM.getBoundingClientRect();return{left:(e.textDirection==z.LTR?t.left:t.right-e.scrollDOM.clientWidth*e.scaleX)-e.scrollDOM.scrollLeft*e.scaleX,top:t.top-e.scrollDOM.scrollTop*e.scaleY}}function ll(e,t,n,r){let i=e.coordsAtPos(t,n*2);if(!i)return r;let a=e.dom.getBoundingClientRect(),o=(i.top+i.bottom)/2,s=e.posAtCoords({x:a.left+1,y:o}),c=e.posAtCoords({x:a.right-1,y:o});return s==null||c==null?r:{from:Math.max(r.from,Math.min(s,c)),to:Math.min(r.to,Math.max(s,c))}}function ul(e,t,n){if(n.to<=e.viewport.from||n.from>=e.viewport.to)return[];let r=Math.max(n.from,e.viewport.from),i=Math.min(n.to,e.viewport.to),a=e.textDirection==z.LTR,o=e.contentDOM,s=o.getBoundingClientRect(),c=cl(e),l=o.querySelector(`.cm-line`),u=l&&window.getComputedStyle(l),d=s.left+(u?parseInt(u.paddingLeft)+Math.min(0,parseInt(u.textIndent)):0),f=s.right-(u?parseInt(u.paddingRight):0),p=Bo(e,r,1),m=Bo(e,i,-1),h=p.type==I.Text?p:null,g=m.type==I.Text?m:null;if(h&&(e.lineWrapping||p.widgetLineBreaks)&&(h=ll(e,r,1,h)),g&&(e.lineWrapping||m.widgetLineBreaks)&&(g=ll(e,i,-1,g)),h&&g&&h.from==g.from&&h.to==g.to)return v(y(n.from,n.to,h));{let t=h?y(n.from,null,h):b(p,!1),r=g?y(null,n.to,g):b(m,!0),i=[];return(h||p).to<(g||m).from-(h&&g?1:0)||p.widgetLineBreaks>1&&t.bottom+e.defaultLineHeight/2<r.top?i.push(_(d,t.bottom,f,r.top)):t.bottom<r.top&&e.elementAtHeight((t.bottom+r.top)/2).type==I.Text&&(t.bottom=r.top=(t.bottom+r.top)/2),v(t).concat(i).concat(v(r))}function _(e,n,r,i){return new sl(t,e-c.left,n-c.top,Math.max(0,r-e),i-n)}function v({top:e,bottom:t,horizontal:n}){let r=[];for(let i=0;i<n.length;i+=2)r.push(_(n[i],e,n[i+1],t));return r}function y(t,n,r){let i=1e9,o=-1e9,s=[];function c(t,n,c,l,u){let p=e.coordsAtPos(t,t==r.to?-2:2),m=e.coordsAtPos(c,c==r.from?2:-2);p&&m&&(i=Math.min(p.top,m.top,i),o=Math.max(p.bottom,m.bottom,o),u==z.LTR?s.push(a&&n?d:p.left,a&&l?f:m.right):s.push(!a&&l?d:m.left,!a&&n?f:p.right))}let l=t??r.from,u=n??r.to;for(let r of e.visibleRanges)if(r.to>l&&r.from<u)for(let i=Math.max(r.from,l),a=Math.min(r.to,u);;){let r=e.state.doc.lineAt(i);for(let o of e.bidiSpans(r)){let e=o.from+r.from,s=o.to+r.from;if(e>=a)break;s>i&&c(Math.max(e,i),t==null&&e<=l,Math.min(s,a),n==null&&s>=u,o.dir)}if(i=r.to+1,i>=a)break}return s.length==0&&c(l,t==null,u,n==null,e.textDirection),{top:i,bottom:o,horizontal:s}}function b(e,t){let n=s.top+(t?e.top:e.bottom);return{top:n,bottom:n,horizontal:[]}}}function dl(e,t){return e.constructor==t.constructor&&e.eq(t)}var fl=class{constructor(e,t){this.view=e,this.layer=t,this.drawn=[],this.scaleX=1,this.scaleY=1,this.measureReq={read:this.measure.bind(this),write:this.draw.bind(this)},this.dom=e.scrollDOM.appendChild(document.createElement(`div`)),this.dom.classList.add(`cm-layer`),t.above&&this.dom.classList.add(`cm-layer-above`),t.class&&this.dom.classList.add(t.class),this.scale(),this.dom.setAttribute(`aria-hidden`,`true`),this.setOrder(e.state),e.requestMeasure(this.measureReq),t.mount&&t.mount(this.dom,e)}update(e){e.startState.facet(pl)!=e.state.facet(pl)&&this.setOrder(e.state),(this.layer.update(e,this.dom)||e.geometryChanged)&&(this.scale(),e.view.requestMeasure(this.measureReq))}docViewUpdate(e){this.layer.updateOnDocViewUpdate!==!1&&e.requestMeasure(this.measureReq)}setOrder(e){let t=0,n=e.facet(pl);for(;t<n.length&&n[t]!=this.layer;)t++;this.dom.style.zIndex=String((this.layer.above?150:-1)-t)}measure(){return this.layer.markers(this.view)}scale(){let{scaleX:e,scaleY:t}=this.view;(e!=this.scaleX||t!=this.scaleY)&&(this.scaleX=e,this.scaleY=t,this.dom.style.transform=`scale(${1/e}, ${1/t})`)}draw(e){if(e.length!=this.drawn.length||e.some((e,t)=>!dl(e,this.drawn[t]))){let t=this.dom.firstChild,n=0;for(let r of e)r.update&&t&&r.constructor&&this.drawn[n].constructor&&r.update(t,this.drawn[n])?(t=t.nextSibling,n++):this.dom.insertBefore(r.draw(),t);for(;t;){let e=t.nextSibling;t.remove(),t=e}this.drawn=e,F.webkit&&(this.dom.style.display=this.dom.firstChild?``:`none`)}}destroy(){this.layer.destroy&&this.layer.destroy(this.dom,this.view),this.dom.remove()}},pl=k.define();function ml(e){return[V.define(t=>new fl(t,e)),pl.of(e)]}var hl=!F.ios,gl=k.define({combine(e){return mr(e,{cursorBlinkRate:1200,drawRangeCursor:!0,iosSelectionHandles:!0},{cursorBlinkRate:(e,t)=>Math.min(e,t),drawRangeCursor:(e,t)=>e||t})}});function _l(e={}){return[gl.of(e),yl,xl,Cl,Da.of(!0)]}function vl(e){return e.startState.facet(gl)!=e.state.facet(gl)}var yl=ml({above:!0,markers(e){let{state:t}=e,n=t.facet(gl),r=[];for(let i of t.selection.ranges){let a=i==t.selection.main;if(i.empty||n.drawRangeCursor&&!(a&&F.ios&&n.iosSelectionHandles)){let t=a?`cm-cursor cm-cursor-primary`:`cm-cursor cm-cursor-secondary`,n=i.empty?i:O.cursor(i.head,i.assoc);for(let i of sl.forRange(e,t,n))r.push(i)}}return r},update(e,t){e.transactions.some(e=>e.selection)&&(t.style.animationName=t.style.animationName==`cm-blink`?`cm-blink2`:`cm-blink`);let n=vl(e);return n&&bl(e.state,t),e.docChanged||e.selectionSet||n},mount(e,t){bl(t.state,e)},class:`cm-cursorLayer`});function bl(e,t){t.style.animationDuration=e.facet(gl).cursorBlinkRate+`ms`}var xl=ml({above:!1,markers(e){let t=[],{main:n,ranges:r}=e.state.selection;for(let i of r)if(!i.empty&&(hl||i!=n))for(let n of sl.forRange(e,`cm-selectionBackground`,i))t.push(n);if(F.ios&&!n.empty&&e.state.facet(gl).iosSelectionHandles){for(let r of sl.forRange(e,`cm-selectionHandle cm-selectionHandle-start`,O.cursor(n.from,1)))t.push(r);for(let r of sl.forRange(e,`cm-selectionHandle cm-selectionHandle-end`,O.cursor(n.to,1)))t.push(r)}return t},update(e,t){return e.docChanged||e.selectionSet||e.viewportChanged||vl(e)},class:`cm-selectionLayer`}),Sl=F.gecko&&F.gecko_version==153?`#ffffff01`:`transparent`,Cl=Ln.highest(W.theme({".cm-line":{...hl?{"& ::selection, &::selection":{backgroundColor:`${Sl} !important`}}:{},caretColor:`transparent !important`},".cm-content":{caretColor:`transparent !important`,"& :focus":{caretColor:`initial !important`,...hl?{"&::selection, & ::selection":{backgroundColor:`Highlight !important`}}:{}}}})),wl=A.define({map(e,t){return e==null?null:t.mapPos(e)}}),Tl=Pn.define({create(){return null},update(e,t){return e!=null&&(e=t.changes.mapPos(e)),t.effects.reduce((e,t)=>t.is(wl)?t.value:e,e)}}),El=V.fromClass(class{constructor(e){this.view=e,this.cursor=null,this.measureReq={read:this.readPos.bind(this),write:this.drawCursor.bind(this)}}update(e){var t;let n=e.state.field(Tl);n==null?this.cursor!=null&&((t=this.cursor)==null||t.remove(),this.cursor=null):(this.cursor||(this.cursor=this.view.scrollDOM.appendChild(document.createElement(`div`)),this.cursor.className=`cm-dropCursor`),(e.startState.field(Tl)!=n||e.docChanged||e.geometryChanged)&&this.view.requestMeasure(this.measureReq))}readPos(){let{view:e}=this,t=e.state.field(Tl),n=t!=null&&e.coordsAtPos(t);if(!n)return null;let r=e.scrollDOM.getBoundingClientRect();return{left:n.left-r.left+e.scrollDOM.scrollLeft*e.scaleX,top:n.top-r.top+e.scrollDOM.scrollTop*e.scaleY,height:n.bottom-n.top}}drawCursor(e){if(this.cursor){let{scaleX:t,scaleY:n}=this.view;e?(this.cursor.style.left=e.left/t+`px`,this.cursor.style.top=e.top/n+`px`,this.cursor.style.height=e.height/n+`px`):this.cursor.style.left=`-100000px`}}destroy(){this.cursor&&this.cursor.remove()}setDropPos(e){this.view.state.field(Tl)!=e&&this.view.dispatch({effects:wl.of(e)})}},{eventObservers:{dragover(e){this.setDropPos(this.view.posAtCoords({x:e.clientX,y:e.clientY}))},dragleave(e){e.target!=this.view.contentDOM&&this.view.contentDOM.contains(e.relatedTarget)||this.setDropPos(null)},dragend(){this.setDropPos(null)},drop(){this.setDropPos(null)}}});function Dl(){return[Tl,El]}function Ol(e,t,n,r,i){t.lastIndex=0;for(let a=e.iterRange(n,r),o=n,s;!a.next().done;o+=a.value.length)if(!a.lineBreak)for(;s=t.exec(a.value);)i(o+s.index,s)}function kl(e,t){let n=e.visibleRanges;if(n.length==1&&n[0].from==e.viewport.from&&n[0].to==e.viewport.to)return n;let r=[];for(let{from:i,to:a}of n)i=Math.max(e.state.doc.lineAt(i).from,i-t),a=Math.min(e.state.doc.lineAt(a).to,a+t),r.length&&r[r.length-1].to>=i?r[r.length-1].to=a:r.push({from:i,to:a});return r}var Al=class{constructor(e){let{regexp:t,decoration:n,decorate:r,boundary:i,maxLength:a=1e3}=e;if(!t.global)throw RangeError(`The regular expression given to MatchDecorator should have its 'g' flag set`);if(this.regexp=t,r)this.addMatch=(e,t,n,i)=>r(i,n,n+e[0].length,e,t);else if(typeof n==`function`)this.addMatch=(e,t,r,i)=>{let a=n(e,t,r);a&&i(r,r+e[0].length,a)};else if(n)this.addMatch=(e,t,r,i)=>i(r,r+e[0].length,n);else throw RangeError(`Either 'decorate' or 'decoration' should be provided to MatchDecorator`);this.boundary=i,this.maxLength=a}createDeco(e){let t=new Sr,n=t.add.bind(t);for(let{from:t,to:r}of kl(e,this.maxLength))Ol(e.state.doc,this.regexp,t,r,(t,r)=>this.addMatch(r,e,t,n));return t.finish()}updateDeco(e,t){let n=1e9,r=-1;return e.docChanged&&e.changes.iterChanges((t,i,a,o)=>{o>=e.view.viewport.from&&a<=e.view.viewport.to&&(n=Math.min(a,n),r=Math.max(o,r))}),e.viewportMoved||r-n>1e3?this.createDeco(e.view):r>-1?this.updateRange(e.view,t.map(e.changes),n,r):t}updateRange(e,t,n,r){for(let i of e.visibleRanges){let a=Math.max(i.from,n),o=Math.min(i.to,r);if(o>=a){let n=e.state.doc.lineAt(a),r=n.to<o?e.state.doc.lineAt(o):n,s=Math.max(i.from,n.from),c=Math.min(i.to,r.to);if(this.boundary){for(;a>n.from;a--)if(this.boundary.test(n.text[a-1-n.from])){s=a;break}for(;o<r.to;o++)if(this.boundary.test(r.text[o-r.from])){c=o;break}}let l=[],u,d=(e,t,n)=>l.push(n.range(e,t));if(n==r)for(this.regexp.lastIndex=s-n.from;(u=this.regexp.exec(n.text))&&u.index<c-n.from;)this.addMatch(u,e,u.index+n.from,d);else Ol(e.state.doc,this.regexp,s,c,(t,n)=>this.addMatch(n,e,t,d));t=t.update({filterFrom:s,filterTo:c,filter:(e,t)=>e<s||t>c,add:l})}}return t}},jl=/x/.unicode==null?`g`:`gu`,Ml=RegExp(`[\0-\b
--­؜​‎‏\u2028\u2029‭‮⁦⁧⁩﻿￹-￼]`,jl),Nl={0:`null`,7:`bell`,8:`backspace`,10:`newline`,11:`vertical tab`,13:`carriage return`,27:`escape`,8203:`zero width space`,8204:`zero width non-joiner`,8205:`zero width joiner`,8206:`left-to-right mark`,8207:`right-to-left mark`,8232:`line separator`,8237:`left-to-right override`,8238:`right-to-left override`,8294:`left-to-right isolate`,8295:`right-to-left isolate`,8297:`pop directional isolate`,8233:`paragraph separator`,65279:`zero width no-break space`,65532:`object replacement`},Pl=null;function Fl(){if(Pl==null&&typeof document<`u`&&document.body){let e=document.body.style;Pl=(e.tabSize??e.MozTabSize)!=null}return Pl||!1}var Il=k.define({combine(e){let t=mr(e,{render:null,specialChars:Ml,addSpecialChars:null});return(t.replaceTabs=!Fl())&&(t.specialChars=RegExp(`	|`+t.specialChars.source,jl)),t.addSpecialChars&&(t.specialChars=RegExp(t.specialChars.source+`|`+t.addSpecialChars.source,jl)),t}});function Ll(e={}){return[Il.of(e),zl()]}var Rl=null;function zl(){return Rl||=V.fromClass(class{constructor(e){this.view=e,this.decorations=L.none,this.decorationCache=Object.create(null),this.decorator=this.makeDecorator(e.state.facet(Il)),this.decorations=this.decorator.createDeco(e)}makeDecorator(e){return new Al({regexp:e.specialChars,decoration:(t,n,r)=>{let{doc:i}=n.state,a=mn(t[0],0);if(a==9){let e=i.lineAt(r),t=n.state.tabSize,a=Nr(e.text,t,r-e.from);return L.replace({widget:new Ul((t-a%t)*this.view.defaultCharacterWidth/this.view.scaleX)})}return this.decorationCache[a]||(this.decorationCache[a]=L.replace({widget:new Hl(e,a)}))},boundary:e.replaceTabs?void 0:/[^]/})}update(e){let t=e.state.facet(Il);e.startState.facet(Il)==t?this.decorations=this.decorator.updateDeco(e,this.decorations):(this.decorator=this.makeDecorator(t),this.decorations=this.decorator.createDeco(e.view))}},{decorations:e=>e.decorations})}var Bl=`•`;function Vl(e){return e>=32?Bl:e==10?`␤`:String.fromCharCode(9216+e)}var Hl=class extends pi{constructor(e,t){super(),this.options=e,this.code=t}eq(e){return e.code==this.code}toDOM(e){let t=Vl(this.code),n=e.state.phrase(`Control character`)+` `+(Nl[this.code]||`0x`+this.code.toString(16)),r=this.options.render&&this.options.render(this.code,n,t);if(r)return r;let i=document.createElement(`span`);return i.textContent=t,i.title=n,i.setAttribute(`aria-label`,n),i.className=`cm-specialChar`,i}ignoreEvent(){return!1}},Ul=class extends pi{constructor(e){super(),this.width=e}eq(e){return e.width==this.width}toDOM(){let e=document.createElement(`span`);return e.textContent=`	`,e.className=`cm-tab`,e.style.width=this.width+`px`,e}ignoreEvent(){return!1}};function Wl(){return Kl}var Gl=L.line({class:`cm-activeLine`}),Kl=V.fromClass(class{constructor(e){this.decorations=this.getDeco(e)}update(e){(e.docChanged||e.selectionSet)&&(this.decorations=this.getDeco(e.view))}getDeco(e){let t=-1,n=[];for(let r of e.state.selection.ranges){let i=e.lineBlockAt(r.head);i.from>t&&(n.push(Gl.range(i.from)),t=i.from)}return L.set(n)}},{decorations:e=>e.decorations}),ql=2e3;function Jl(e,t,n){let r=Math.min(t.line,n.line),i=Math.max(t.line,n.line),a=[];if(t.off>ql||n.off>ql||t.col<0||n.col<0){let o=Math.min(t.off,n.off),s=Math.max(t.off,n.off);for(let t=r;t<=i;t++){let n=e.doc.line(t);n.length<=s&&a.push(O.range(n.from+o,n.to+s))}}else{let o=Math.min(t.col,n.col),s=Math.max(t.col,n.col);for(let t=r;t<=i;t++){let n=e.doc.line(t),r=Pr(n.text,o,e.tabSize,!0);if(r<0)a.push(O.cursor(n.to));else{let t=Pr(n.text,s,e.tabSize);a.push(O.range(n.from+r,n.from+t))}}}return a}function Yl(e,t){let n=e.coordsAtPos(e.viewport.from);return n?Math.round(Math.abs((n.left-t)/e.defaultCharacterWidth)):-1}function Xl(e,t){let n=e.posAtCoords({x:t.clientX,y:t.clientY},!1),r=e.state.doc.lineAt(n),i=n-r.from,a=i>ql?-1:i==r.length?Yl(e,t.clientX):Nr(r.text,e.state.tabSize,n-r.from);return{line:r.number,col:a,off:i}}function Zl(e,t){let n=Xl(e,t),r=e.state.selection;return n?{update(e){if(e.docChanged){let t=e.changes.mapPos(e.startState.doc.line(n.line).from),i=e.state.doc.lineAt(t);n={line:i.number,col:n.col,off:Math.min(n.off,i.length)},r=r.map(e.changes)}},get(t,i,a){let o=Xl(e,t);if(!o)return r;let s=Jl(e.state,n,o);return s.length?a?O.create(s.concat(r.ranges)):O.create(s):r}}:null}function Ql(e){let t=e?.eventFilter||(e=>e.altKey&&e.button==0);return W.mouseSelectionStyle.of((e,n)=>t(n)?Zl(e,n):null)}var $l={Alt:[18,e=>!!e.altKey],Control:[17,e=>!!e.ctrlKey],Shift:[16,e=>!!e.shiftKey],Meta:[91,e=>!!e.metaKey]},eu={style:`cursor: crosshair`};function tu(e={}){let[t,n]=$l[e.key||`Alt`],r=V.fromClass(class{constructor(e){this.view=e,this.isDown=!1}set(e){this.isDown!=e&&(this.isDown=e,this.view.update([]))}},{eventObservers:{keydown(e){this.set(e.keyCode==t||n(e))},keyup(e){e.keyCode!=t&&n(e)||this.set(!1)},mousemove(e){this.set(n(e))}}});return[r,W.contentAttributes.of(e=>e.plugin(r)?.isDown?eu:null)]}var nu=`-10000px`,ru=class{constructor(e,t,n,r){this.facet=t,this.createTooltipView=n,this.removeTooltipView=r,this.input=e.state.facet(t),this.tooltips=this.input.filter(e=>e);let i=null;this.tooltipViews=this.tooltips.map(e=>i=n(e,i))}update(e,t){var n;let r=e.state.facet(this.facet),i=r.filter(e=>e);if(r===this.input){for(let t of this.tooltipViews)t.update&&t.update(e);return!1}let a=[],o=t?[]:null;for(let n=0;n<i.length;n++){let r=i[n],s=-1;if(r){for(let e=0;e<this.tooltips.length;e++){let t=this.tooltips[e];t&&t.create==r.create&&(s=e)}if(s<0)a[n]=this.createTooltipView(r,n?a[n-1]:null),o&&(o[n]=!!r.above);else{let r=a[n]=this.tooltipViews[s];o&&(o[n]=t[s]),r.update&&r.update(e)}}}for(let e of this.tooltipViews)a.indexOf(e)<0&&(this.removeTooltipView(e),(n=e.destroy)==null||n.call(e));return t&&(o.forEach((e,n)=>t[n]=e),t.length=o.length),this.input=r,this.tooltips=i,this.tooltipViews=a,!0}};function iu(e){let t=e.dom.ownerDocument.documentElement,n=t.clientWidth,r=getComputedStyle(t);if(!/stable/.test(r.scrollbarGutter||``))return{left:0,right:n};let i=t.getBoundingClientRect(),a=e.win.scrollX;return{left:Math.max(0,i.left+a-parseFloat(r.marginLeft)),right:Math.min(n,i.right+a+parseFloat(r.marginRight))}}function au(e){let{left:t,right:n}=iu(e);return{top:0,left:t,right:n,bottom:e.dom.ownerDocument.documentElement.clientHeight}}var ou=k.define({combine:e=>({position:F.ios?`absolute`:e.find(e=>e.position)?.position||`fixed`,parent:e.find(e=>e.parent)?.parent||null,tooltipSpace:e.find(e=>e.tooltipSpace)?.tooltipSpace||au})}),su=new WeakMap,cu=V.fromClass(class{constructor(e){this.view=e,this.above=[],this.inView=!0,this.madeAbsolute=!1,this.lastTransaction=0,this.measureTimeout=-1;let t=e.state.facet(ou);this.position=t.position,this.parent=t.parent,this.classes=e.themeClasses,this.createContainer(),this.measureReq={read:this.readMeasure.bind(this),write:this.writeMeasure.bind(this),key:this},this.resizeObserver=typeof ResizeObserver==`function`?new ResizeObserver(()=>this.measureSoon()):null,this.manager=new ru(e,fu,(e,t)=>this.createTooltip(e,t),e=>{this.resizeObserver&&this.resizeObserver.unobserve(e.dom),e.dom.remove()}),this.above=this.manager.tooltips.map(e=>!!e.above),this.intersectionObserver=typeof IntersectionObserver==`function`?new IntersectionObserver(e=>{Date.now()>this.lastTransaction-50&&e.length>0&&e[e.length-1].intersectionRatio<1&&this.measureSoon()},{threshold:[1]}):null,this.observeIntersection(),e.win.addEventListener(`resize`,this.measureSoon=this.measureSoon.bind(this)),this.maybeMeasure()}createContainer(){this.parent?(this.container=document.createElement(`div`),this.container.style.position=`relative`,this.container.className=this.view.themeClasses,this.parent.appendChild(this.container)):this.container=this.view.dom}observeIntersection(){if(this.intersectionObserver){this.intersectionObserver.disconnect();for(let e of this.manager.tooltipViews)this.intersectionObserver.observe(e.dom)}}measureSoon(){this.measureTimeout<0&&(this.measureTimeout=setTimeout(()=>{this.measureTimeout=-1,this.maybeMeasure()},50))}update(e){e.transactions.length&&(this.lastTransaction=Date.now());let t=this.manager.update(e,this.above);t&&this.observeIntersection();let n=t||e.geometryChanged,r=e.state.facet(ou);if(r.position!=this.position&&!this.madeAbsolute){this.position=r.position;for(let e of this.manager.tooltipViews)e.dom.style.position=this.position;n=!0}if(r.parent!=this.parent){this.parent&&this.container.remove(),this.parent=r.parent,this.createContainer();for(let e of this.manager.tooltipViews)this.container.appendChild(e.dom);n=!0}else this.parent&&this.view.themeClasses!=this.classes&&(this.classes=this.container.className=this.view.themeClasses);n&&this.maybeMeasure()}createTooltip(e,t){let n=e.create(this.view),r=t?t.dom:null;if(n.dom.classList.add(`cm-tooltip`),e.arrow&&!n.dom.querySelector(`.cm-tooltip > .cm-tooltip-arrow`)){let e=document.createElement(`div`);e.className=`cm-tooltip-arrow`,n.dom.appendChild(e)}return n.dom.style.position=this.position,n.dom.style.top=nu,n.dom.style.left=`0px`,this.container.insertBefore(n.dom,r),n.mount&&n.mount(this.view),this.resizeObserver&&this.resizeObserver.observe(n.dom),n}destroy(){var e,t,n;this.view.win.removeEventListener(`resize`,this.measureSoon);for(let t of this.manager.tooltipViews)t.dom.remove(),(e=t.destroy)==null||e.call(t);this.parent&&this.container.remove(),(t=this.resizeObserver)==null||t.disconnect(),(n=this.intersectionObserver)==null||n.disconnect(),clearTimeout(this.measureTimeout)}readMeasure(){let e=1,t=1,n=!1,r=0;if(this.position==`fixed`&&this.manager.tooltipViews.length){let{dom:e}=this.manager.tooltipViews[0];if(F.safari){let t=e.getBoundingClientRect();n=Math.abs(t.top+1e4)>1||Math.abs(t.left)>1}else n=!!e.offsetParent&&e.offsetParent!=this.container.ownerDocument.body}if(n||this.position==`absolute`){if(this.parent){let n=this.parent.getBoundingClientRect();n.width&&n.height&&(e=n.width/this.parent.offsetWidth,t=n.height/this.parent.offsetHeight)}else({scaleX:e,scaleY:t}=this.view.viewState)}else r=iu(this.view).left;let i=this.view.scrollDOM.getBoundingClientRect(),a=qa(this.view);return{visible:{left:i.left+a.left,top:i.top+a.top,right:i.right-a.right,bottom:i.bottom-a.bottom},parent:this.parent?this.container.getBoundingClientRect():this.view.dom.getBoundingClientRect(),pos:this.manager.tooltips.map((e,t)=>{let n=this.manager.tooltipViews[t];return n.getCoords?n.getCoords(e.pos):this.view.coordsAtPos(e.pos)}),size:this.manager.tooltipViews.map(({dom:e})=>e.getBoundingClientRect()),space:this.view.state.facet(ou).tooltipSpace(this.view),scaleX:e,scaleY:t,makeAbsolute:n,fixedLeft:r}}writeMeasure(e){if(e.makeAbsolute){this.madeAbsolute=!0,this.position=`absolute`;for(let e of this.manager.tooltipViews)e.dom.style.position=`absolute`}let{visible:t,space:n,scaleX:r,scaleY:i}=e,a=[];for(let o=0;o<this.manager.tooltips.length;o++){let s=this.manager.tooltips[o],c=this.manager.tooltipViews[o],{dom:l}=c,u=e.pos[o],d=e.size[o];if(!u||s.clip!==!1&&(u.bottom<=Math.max(t.top,n.top)||u.top>=Math.min(t.bottom,n.bottom)||u.right<Math.max(t.left,n.left)-.1||u.left>Math.min(t.right,n.right)+.1)){l.style.top=nu;continue}let f=s.arrow?c.dom.querySelector(`.cm-tooltip-arrow`):null,p=f?7:0,m=d.right-d.left,h=su.get(c)??d.bottom-d.top,g=c.offset||du,_=this.view.textDirection==z.LTR,v=d.width>n.right-n.left?_?n.left:n.right-d.width:_?Math.max(n.left,Math.min(u.left-(f?14:0)+g.x,n.right-m)):Math.min(Math.max(n.left,u.left-m+(f?14:0)-g.x),n.right-m),y=this.above[o];!s.strictSide&&(y?u.top-h-p-g.y<n.top:u.bottom+h+p+g.y>n.bottom)&&y==n.bottom-u.bottom>u.top-n.top&&(y=this.above[o]=!y);let b=(y?u.top-n.top:n.bottom-u.bottom)-p;if(b<h&&c.resize!==!1){if(b<this.view.defaultLineHeight){l.style.top=nu;continue}su.set(c,h),l.style.height=(h=b)/i+`px`}else l.style.height&&(l.style.height=``);let x=y?u.top-h-p-g.y:u.bottom+p+g.y,S=v+m;if(c.overlap!==!0)for(let e of a)e.left<S&&e.right>v&&e.top<x+h&&e.bottom>x&&(x=y?e.top-h-2-p:e.bottom+p+2);if(this.position==`absolute`?(l.style.top=(x-e.parent.top)/i+`px`,lu(l,(v-e.parent.left)/r)):(l.style.top=x/i+`px`,lu(l,(v-e.fixedLeft)/r)),f){let e=u.left+(_?g.x:-g.x)-(v+14-7);f.style.left=e/r+`px`}c.overlap!==!0&&a.push({left:v,top:x,right:S,bottom:x+h}),l.classList.toggle(`cm-tooltip-above`,y),l.classList.toggle(`cm-tooltip-below`,!y),c.positioned&&c.positioned(e.space)}}maybeMeasure(){if(this.manager.tooltips.length&&(this.view.inView&&this.view.requestMeasure(this.measureReq),this.inView!=this.view.inView&&(this.inView=this.view.inView,!this.inView)))for(let e of this.manager.tooltipViews)e.dom.style.top=nu}},{eventObservers:{scroll(){this.maybeMeasure()}}});function lu(e,t){let n=parseInt(e.style.left,10);(isNaN(n)||Math.abs(t-n)>1)&&(e.style.left=t+`px`)}var uu=W.baseTheme({".cm-tooltip":{zIndex:500,boxSizing:`border-box`},"&light .cm-tooltip":{border:`1px solid #bbb`,backgroundColor:`#f5f5f5`},"&light .cm-tooltip-section:not(:first-child)":{borderTop:`1px solid #bbb`},"&dark .cm-tooltip":{backgroundColor:`#333338`,color:`white`},".cm-tooltip-arrow":{height:`7px`,width:`14px`,position:`absolute`,zIndex:-1,overflow:`hidden`,"&:before, &:after":{content:`''`,position:`absolute`,width:0,height:0,borderLeft:`7px solid transparent`,borderRight:`7px solid transparent`},".cm-tooltip-above &":{bottom:`-7px`,"&:before":{borderTop:`7px solid #bbb`},"&:after":{borderTop:`7px solid #f5f5f5`,bottom:`1px`}},".cm-tooltip-below &":{top:`-7px`,"&:before":{borderBottom:`7px solid #bbb`},"&:after":{borderBottom:`7px solid #f5f5f5`,top:`1px`}}},"&dark .cm-tooltip .cm-tooltip-arrow":{"&:before":{borderTopColor:`#333338`,borderBottomColor:`#333338`},"&:after":{borderTopColor:`transparent`,borderBottomColor:`transparent`}}}),du={x:0,y:0},fu=k.define({enables:[cu,uu]}),pu=k.define({combine:e=>e.reduce((e,t)=>e.concat(t),[])}),mu=class e{static create(t){return new e(t)}constructor(e){this.view=e,this.mounted=!1,this.dom=document.createElement(`div`),this.dom.classList.add(`cm-tooltip-hover`),this.manager=new ru(e,pu,(e,t)=>this.createHostedView(e,t),e=>e.dom.remove())}createHostedView(e,t){let n=e.create(this.view);return n.dom.classList.add(`cm-tooltip-section`),this.dom.insertBefore(n.dom,t?t.dom.nextSibling:this.dom.firstChild),this.mounted&&n.mount&&n.mount(this.view),n}mount(e){for(let t of this.manager.tooltipViews)t.mount&&t.mount(e);this.mounted=!0}positioned(e){for(let t of this.manager.tooltipViews)t.positioned&&t.positioned(e)}update(e){this.manager.update(e)}destroy(){var e;for(let t of this.manager.tooltipViews)(e=t.destroy)==null||e.call(t)}passProp(e){let t;for(let n of this.manager.tooltipViews){let r=n[e];if(r!==void 0){if(t===void 0)t=r;else if(t!==r)return}}return t}get offset(){return this.passProp(`offset`)}get getCoords(){return this.passProp(`getCoords`)}get overlap(){return this.passProp(`overlap`)}get resize(){return this.passProp(`resize`)}},hu=fu.compute([pu],e=>{let t=e.facet(pu);return t.length===0?null:{pos:Math.min(...t.map(e=>e.pos)),end:Math.max(...t.map(e=>e.end??e.pos)),create:mu.create,above:t[0].above,arrow:t.some(e=>e.arrow)}}),gu=k.define(),_u=class{constructor(e,t,n,r,i,a){this.view=e,this.source=t,this.field=n,this.locked=r,this.setHover=i,this.hoverTime=a,this.hoverTimeout=-1,this.restartTimeout=-1,this.pending=null,this.lastMove={x:0,y:0,target:e.dom,time:0},this.checkHover=this.checkHover.bind(this),e.dom.addEventListener(`mouseleave`,this.mouseleave=this.mouseleave.bind(this)),e.dom.addEventListener(`mousemove`,this.mousemove=this.mousemove.bind(this))}update(e){this.pending&&(this.pending=null,clearTimeout(this.restartTimeout),this.restartTimeout=setTimeout(()=>this.startHover(),20))}get active(){return this.view.state.field(this.field)}checkHover(){if(this.hoverTimeout=-1,this.active.length)return;let e=Date.now()-this.lastMove.time;e<this.hoverTime?this.hoverTimeout=setTimeout(this.checkHover,this.hoverTime-e):this.startHover()}startHover(){clearTimeout(this.restartTimeout);let{view:e,lastMove:t}=this,n=e.docView.tile.nearest(t.target);if(!n)return;let r,i=1;if(n.isWidget())r=n.posAtStart;else{if(r=e.posAtCoords(t),r==null)return;let n=e.coordsAtPos(r);if(!n||t.y<n.top||t.y>n.bottom||t.x<n.left-e.defaultCharacterWidth||t.x>n.right+e.defaultCharacterWidth)return;let a=e.bidiSpans(e.state.doc.lineAt(r)).find(e=>e.from<=r&&e.to>=r),o=a&&a.dir==z.RTL?-1:1;i=t.x<n.left?-o:o}this.activateHover(e,r,i)}activateHover(e,t,n,r){let i=this.source(e,t,n),a=t=>{if(t&&(!Array.isArray(t)||t.length)){let n=Array.isArray(t)?t:[t];r&&this.locked.set(n,r),e.dispatch({effects:this.setHover.of(n)})}};if(i&&`then`in i){let n=this.pending={pos:t};i.then(e=>{this.pending==n&&(this.pending=null,a(e))},t=>Ma(e.state,t,`hover tooltip`))}else a(i)}get tooltip(){let e=this.view.plugin(cu),t=e?e.manager.tooltips.findIndex(e=>e.create==mu.create):-1;return t>-1?e.manager.tooltipViews[t]:null}mousemove(e){this.lastMove={x:e.clientX,y:e.clientY,target:e.target,time:Date.now()},this.hoverTimeout<0&&(this.hoverTimeout=setTimeout(this.checkHover,this.hoverTime));let{active:t,tooltip:n}=this;if(t.length&&!this.locked.has(t)&&n&&!yu(n.dom,e)||this.pending){let{pos:n}=t[0]||this.pending,r=t[0]?.end??n;(n==r?this.view.posAtCoords(this.lastMove)!=n:!bu(this.view,n,r,e.clientX,e.clientY))&&(this.view.dispatch({effects:this.setHover.of([])}),this.pending=null)}}mouseleave(e){clearTimeout(this.hoverTimeout),this.hoverTimeout=-1;let{active:t}=this;if(t.length&&!this.locked.has(t)){let{tooltip:t}=this;t&&t.dom.contains(e.relatedTarget)?this.watchTooltipLeave(t.dom):this.view.dispatch({effects:this.setHover.of([])})}}watchTooltipLeave(e){let t=n=>{e.removeEventListener(`mouseleave`,t);let{active:r}=this;r.length&&!this.locked.has(r)&&!this.view.dom.contains(n.relatedTarget)&&this.view.dispatch({effects:this.setHover.of([])})};e.addEventListener(`mouseleave`,t)}destroy(){clearTimeout(this.hoverTimeout),clearTimeout(this.restartTimeout),this.view.dom.removeEventListener(`mouseleave`,this.mouseleave),this.view.dom.removeEventListener(`mousemove`,this.mousemove)}},vu=4;function yu(e,t){let{left:n,right:r,top:i,bottom:a}=e.getBoundingClientRect(),o;if(o=e.querySelector(`.cm-tooltip-arrow`)){let e=o.getBoundingClientRect();i=Math.min(e.top,i),a=Math.max(e.bottom,a)}return t.clientX>=n-vu&&t.clientX<=r+vu&&t.clientY>=i-vu&&t.clientY<=a+vu}function bu(e,t,n,r,i,a){let o=e.scrollDOM.getBoundingClientRect(),s=e.documentTop+e.documentPadding.top+e.contentHeight;if(o.left>r||o.right<r||o.top>i||Math.min(o.bottom,s)<i)return!1;let c=e.posAtCoords({x:r,y:i},!1);return c>=t&&c<=n}function xu(e,t={}){let n=A.define(),r=new WeakMap,i=Pn.define({create(){return[]},update(e,a){let o=r.get(e);if(e.length&&(t.hideOnChange&&(a.docChanged||a.selection)||o&&o(a)?e=[]:t.hideOn&&(e=e.filter(e=>!t.hideOn(a,e)))),a.docChanged&&e.length){let t=[];for(let n of e){let e=a.changes.mapPos(n.pos,-1,E.TrackDel);if(e!=null){let r=Object.assign(Object.create(null),n);r.pos=e,r.end!=null&&(r.end=a.changes.mapPos(r.end)),t.push(r)}}e=t}for(let t of a.effects)t.is(n)&&(e=t.value,o=void 0),(t.is(wu)&&!t.value||t.value==i)&&(e=[]);return e.length&&o&&r.set(e,o),e},provide:e=>pu.from(e)}),a=V.define(a=>new _u(a,e,i,r,n,t.hoverTime||300));return{active:i,extension:[i,a,gu.of(a),hu]}}function Su(e,t,n,r={}){let i=e.state.facet(gu).map(t=>e.plugin(t)).filter(e=>!!e);if(r.tooltip&&r.tooltip.active){let e=i.find(e=>e.field==r.tooltip.active);e&&(i=[e])}for(let a of i)a.activateHover(e,t,n,r.until??(()=>!1))}function Cu(e,t){let n=e.plugin(cu);if(!n)return null;let r=n.manager.tooltips.indexOf(t);return r<0?null:n.manager.tooltipViews[r]}var wu=A.define(),Tu=k.define({combine(e){let t,n;for(let r of e)t||=r.topContainer,n||=r.bottomContainer;return{topContainer:t,bottomContainer:n}}});function Eu(e,t){let n=e.plugin(Du),r=n?n.specs.indexOf(t):-1;return r>-1?n.panels[r]:null}var Du=V.fromClass(class{constructor(e){this.input=e.state.facet(Au),this.specs=this.input.filter(e=>e),this.panels=this.specs.map(t=>t(e));let t=e.state.facet(Tu);this.top=new Ou(e,!0,t.topContainer),this.bottom=new Ou(e,!1,t.bottomContainer),this.top.sync(this.panels.filter(e=>e.top)),this.bottom.sync(this.panels.filter(e=>!e.top));for(let e of this.panels)e.dom.classList.add(`cm-panel`),e.mount&&e.mount()}update(e){let t=e.state.facet(Tu);this.top.container!=t.topContainer&&(this.top.sync([]),this.top=new Ou(e.view,!0,t.topContainer)),this.bottom.container!=t.bottomContainer&&(this.bottom.sync([]),this.bottom=new Ou(e.view,!1,t.bottomContainer)),this.top.syncClasses(),this.bottom.syncClasses();let n=e.state.facet(Au);if(n!=this.input){let t=n.filter(e=>e),r=[],i=[],a=[],o=[];for(let n of t){let t=this.specs.indexOf(n),s;t<0?(s=n(e.view),o.push(s)):(s=this.panels[t],s.update&&s.update(e)),r.push(s),(s.top?i:a).push(s)}this.specs=t,this.panels=r,this.top.sync(i),this.bottom.sync(a);for(let e of o)e.dom.classList.add(`cm-panel`),e.mount&&e.mount()}else for(let t of this.panels)t.update&&t.update(e)}destroy(){this.top.sync([]),this.bottom.sync([])}},{provide:e=>W.scrollMargins.of(t=>{let n=t.plugin(e);return n&&{top:n.top.scrollMargin(),bottom:n.bottom.scrollMargin()}})}),Ou=class{constructor(e,t,n){this.view=e,this.top=t,this.container=n,this.dom=void 0,this.classes=``,this.panels=[],this.syncClasses()}sync(e){for(let t of this.panels)t.destroy&&e.indexOf(t)<0&&t.destroy();this.panels=e,this.syncDOM()}syncDOM(){if(this.panels.length==0){this.dom&&=(this.dom.remove(),void 0);return}if(!this.dom){this.dom=document.createElement(`div`),this.dom.className=this.top?`cm-panels cm-panels-top`:`cm-panels cm-panels-bottom`;let e=this.container||this.view.dom;e.insertBefore(this.dom,this.top?e.firstChild:null)}let e=this.dom.firstChild;for(let t of this.panels)if(t.dom.parentNode==this.dom){for(;e!=t.dom;)e=ku(e);e=e.nextSibling}else this.dom.insertBefore(t.dom,e);for(;e;)e=ku(e)}scrollMargin(){return!this.dom||this.container?0:Math.max(0,this.top?this.dom.getBoundingClientRect().bottom-Math.max(0,this.view.scrollDOM.getBoundingClientRect().top):Math.min(innerHeight,this.view.scrollDOM.getBoundingClientRect().bottom)-this.dom.getBoundingClientRect().top)}syncClasses(){if(this.container&&this.classes!=this.view.themeClasses){for(let e of this.classes.split(` `))e&&this.container.classList.remove(e);for(let e of(this.classes=this.view.themeClasses).split(` `))e&&this.container.classList.add(e)}}};function ku(e){let t=e.nextSibling;return e.remove(),t}var Au=k.define({enables:Du});function ju(e,t){let n,r=new Promise(e=>n=e),i=e=>Iu(e,t,n);e.state.field(Nu,!1)?e.dispatch({effects:Pu.of(i)}):e.dispatch({effects:A.appendConfig.of(Nu.init(()=>[i]))});let a=Fu.of(i);return{close:a,result:r.then(t=>((e.win.queueMicrotask||(t=>e.win.setTimeout(t,10)))(()=>{e.state.field(Nu).indexOf(i)>-1&&e.dispatch({effects:a})}),t))}}function Mu(e,t){let n=e.state.field(Nu,!1)||[];for(let r of n){let n=Eu(e,r);if(n&&n.dom.classList.contains(t))return n}return null}var Nu=Pn.define({create(){return[]},update(e,t){for(let n of t.effects)n.is(Pu)?e=[n.value].concat(e):n.is(Fu)&&(e=e.filter(e=>e!=n.value));return e},provide:e=>Au.computeN([e],t=>t.field(e))}),Pu=A.define(),Fu=A.define();function Iu(e,t,n){let r=t.content?t.content(e,()=>s(null)):null;if(!r){if(r=P(`form`),t.input){let e=P(`input`,t.input);/^(text|password|number|email|tel|url)$/.test(e.type)&&e.classList.add(`cm-textfield`),e.name||=`input`,r.appendChild(P(`label`,(t.label||``)+`: `,e))}else r.appendChild(document.createTextNode(t.label||``));r.appendChild(document.createTextNode(` `)),r.appendChild(P(`button`,{class:`cm-button`,type:`submit`},t.submitLabel||`OK`))}let i=r.nodeName==`FORM`?[r]:r.querySelectorAll(`form`);for(let e=0;e<i.length;e++){let t=i[e];t.addEventListener(`keydown`,e=>{e.keyCode==27?(e.preventDefault(),s(null)):e.keyCode==13&&(e.preventDefault(),s(t))}),t.addEventListener(`submit`,e=>{e.preventDefault(),s(t)})}let a=P(`div`,r,P(`button`,{onclick:()=>s(null),"aria-label":e.state.phrase(`close`),class:`cm-dialog-close`,type:`button`},[`×`]));t.class&&(a.className=t.class),a.classList.add(`cm-dialog`);let o=typeof t.focus==`string`?r.querySelector(t.focus):t.focus?r.querySelector(`input`)||r.querySelector(`button`):null;function s(t){a.contains(a.ownerDocument.activeElement)&&e.focus(),n(t)}return{dom:a,top:t.top,mount:()=>{o&&(`select`in o?o.select():`focus`in o&&o.focus())},destroy:()=>n(null)}}var Lu=class extends hr{compare(e){return this==e||this.constructor==e.constructor&&this.eq(e)}eq(e){return!1}destroy(e){}};Lu.prototype.elementClass=``,Lu.prototype.toDOM=void 0,Lu.prototype.mapMode=E.TrackBefore,Lu.prototype.startSide=Lu.prototype.endSide=-1,Lu.prototype.point=!0;var Ru=k.define(),zu=k.define(),Bu={class:``,renderEmptyElements:!1,elementStyle:``,markers:()=>N.empty,lineMarker:()=>null,widgetMarker:()=>null,lineMarkerChange:null,initialSpacer:null,updateSpacer:null,domEventHandlers:{},side:`before`},Vu=k.define();function Hu(e){return[Wu(),Vu.of({...Bu,...e})]}var Uu=k.define({combine:e=>e.some(e=>e)});function Wu(e){let t=[Gu];return e&&e.fixed===!1&&t.push(Uu.of(!0)),t}var Gu=V.fromClass(class{constructor(e){this.view=e,this.domAfter=null,this.prevViewport=e.viewport,this.dom=document.createElement(`div`),this.dom.className=`cm-gutters cm-gutters-before`,this.dom.setAttribute(`aria-hidden`,`true`),this.dom.style.minHeight=this.view.contentHeight/this.view.scaleY+`px`,this.gutters=e.state.facet(Vu).map(t=>new Yu(e,t)),this.fixed=!e.state.facet(Uu);for(let e of this.gutters)e.config.side==`after`?this.getDOMAfter().appendChild(e.dom):this.dom.appendChild(e.dom);this.fixed&&(this.dom.style.position=`sticky`),this.syncGutters(!1),e.scrollDOM.insertBefore(this.dom,e.contentDOM)}getDOMAfter(){return this.domAfter||(this.domAfter=document.createElement(`div`),this.domAfter.className=`cm-gutters cm-gutters-after`,this.domAfter.setAttribute(`aria-hidden`,`true`),this.domAfter.style.minHeight=this.view.contentHeight/this.view.scaleY+`px`,this.domAfter.style.position=this.fixed?`sticky`:``,this.view.scrollDOM.appendChild(this.domAfter)),this.domAfter}update(e){if(this.updateGutters(e)){let t=this.prevViewport,n=e.view.viewport,r=Math.min(t.to,n.to)-Math.max(t.from,n.from);this.syncGutters(r<(n.to-n.from)*.8)}if(e.geometryChanged){let e=this.view.contentHeight/this.view.scaleY+`px`;this.dom.style.minHeight=e,this.domAfter&&(this.domAfter.style.minHeight=e)}this.view.state.facet(Uu)!=!this.fixed&&(this.fixed=!this.fixed,this.dom.style.position=this.fixed?`sticky`:``,this.domAfter&&(this.domAfter.style.position=this.fixed?`sticky`:``)),this.prevViewport=e.view.viewport}syncGutters(e){let t=this.dom.nextSibling;e&&(this.dom.remove(),this.domAfter&&this.domAfter.remove());let n=N.iter(this.view.state.facet(Ru),this.view.viewport.from),r=[],i=this.gutters.map(e=>new Ju(e,this.view.viewport,-this.view.documentPadding.top));for(let e of this.view.viewportLineBlocks)if(r.length&&(r=[]),Array.isArray(e.type)){let t=!0;for(let a of e.type)if(a.type==I.Text&&t){qu(n,r,a.from);for(let e of i)e.line(this.view,a,r);t=!1}else if(a.widget)for(let e of i)e.widget(this.view,a)}else if(e.type==I.Text){qu(n,r,e.from);for(let t of i)t.line(this.view,e,r)}else if(e.widget)for(let t of i)t.widget(this.view,e);for(let e of i)e.finish();e&&(this.view.scrollDOM.insertBefore(this.dom,t),this.domAfter&&this.view.scrollDOM.appendChild(this.domAfter))}updateGutters(e){let t=e.startState.facet(Vu),n=e.state.facet(Vu),r=e.docChanged||e.heightChanged||e.viewportChanged||!N.eq(e.startState.facet(Ru),e.state.facet(Ru),e.view.viewport.from,e.view.viewport.to);if(t==n)for(let t of this.gutters)t.update(e)&&(r=!0);else{r=!0;let i=[];for(let r of n){let n=t.indexOf(r);n<0?i.push(new Yu(this.view,r)):(this.gutters[n].update(e),i.push(this.gutters[n]))}for(let e of this.gutters)e.dom.remove(),i.indexOf(e)<0&&e.destroy();for(let e of i)e.config.side==`after`?this.getDOMAfter().appendChild(e.dom):this.dom.appendChild(e.dom);this.gutters=i}return r}destroy(){for(let e of this.gutters)e.destroy();this.dom.remove(),this.domAfter&&this.domAfter.remove()}},{provide:e=>W.scrollMargins.of(t=>{let n=t.plugin(e);if(!n||n.gutters.length==0||!n.fixed)return null;let r=n.dom.offsetWidth*t.scaleX,i=n.domAfter?n.domAfter.offsetWidth*t.scaleX:0;return t.textDirection==z.LTR?{left:r,right:i}:{right:r,left:i}})});function Ku(e){return Array.isArray(e)?e:[e]}function qu(e,t,n){for(;e.value&&e.from<=n;)e.from==n&&t.push(e.value),e.next()}var Ju=class{constructor(e,t,n){this.gutter=e,this.height=n,this.i=0,this.cursor=N.iter(e.markers,t.from)}addElement(e,t,n){let{gutter:r}=this,i=(t.top-this.height)/e.scaleY,a=t.height/e.scaleY;if(this.i==r.elements.length){let t=new Xu(e,a,i,n);r.elements.push(t),r.dom.appendChild(t.dom)}else r.elements[this.i].update(e,a,i,n);this.height=t.bottom,this.i++}line(e,t,n){let r=[];qu(this.cursor,r,t.from),n.length&&(r=r.concat(n));let i=this.gutter.config.lineMarker(e,t,r);i&&r.unshift(i);let a=this.gutter;(r.length!=0||a.config.renderEmptyElements)&&this.addElement(e,t,r)}widget(e,t){let n=this.gutter.config.widgetMarker(e,t.widget,t),r=n?[n]:null;for(let n of e.state.facet(zu)){let i=n(e,t.widget,t);i&&(r||=[]).push(i)}r&&this.addElement(e,t,r)}finish(){let e=this.gutter;for(;e.elements.length>this.i;){let t=e.elements.pop();e.dom.removeChild(t.dom),t.destroy()}}},Yu=class{constructor(e,t){this.view=e,this.config=t,this.elements=[],this.spacer=null,this.dom=document.createElement(`div`),this.dom.className=`cm-gutter`+(this.config.class?` `+this.config.class:``);for(let n in t.domEventHandlers)this.dom.addEventListener(n,r=>{let i=r.target,a;if(i!=this.dom&&this.dom.contains(i)){for(;i.parentNode!=this.dom;)i=i.parentNode;let e=i.getBoundingClientRect();a=(e.top+e.bottom)/2}else a=r.clientY;let o=e.lineBlockAtHeight(a-e.documentTop);t.domEventHandlers[n](e,o,r)&&r.preventDefault()});this.markers=Ku(t.markers(e)),t.initialSpacer&&(this.spacer=new Xu(e,0,0,[t.initialSpacer(e)]),this.dom.appendChild(this.spacer.dom),this.spacer.dom.style.cssText+=`visibility: hidden; pointer-events: none`)}update(e){let t=this.markers;if(this.markers=Ku(this.config.markers(e.view)),this.spacer&&this.config.updateSpacer){let t=this.config.updateSpacer(this.spacer.markers[0],e);t!=this.spacer.markers[0]&&this.spacer.update(e.view,0,0,[t])}let n=e.view.viewport;return!N.eq(this.markers,t,n.from,n.to)||(this.config.lineMarkerChange?this.config.lineMarkerChange(e):!1)}destroy(){for(let e of this.elements)e.destroy()}},Xu=class{constructor(e,t,n,r){this.height=-1,this.above=0,this.markers=[],this.dom=document.createElement(`div`),this.dom.className=`cm-gutterElement`,this.update(e,t,n,r)}update(e,t,n,r){this.height!=t&&(this.height=t,this.dom.style.height=t+`px`),this.above!=n&&(this.dom.style.marginTop=(this.above=n)?n+`px`:``),Zu(this.markers,r)||this.setMarkers(e,r)}setMarkers(e,t){let n=`cm-gutterElement`,r=this.dom.firstChild;for(let i=0,a=0;;){let o=a,s=i<t.length?t[i++]:null,c=!1;if(s){let e=s.elementClass;e&&(n+=` `+e);for(let e=a;e<this.markers.length;e++)if(this.markers[e].compare(s)){o=e,c=!0;break}}else o=this.markers.length;for(;a<o;){let e=this.markers[a++];if(e.toDOM){e.destroy(r);let t=r.nextSibling;r.remove(),r=t}}if(!s)break;s.toDOM&&(c?r=r.nextSibling:this.dom.insertBefore(s.toDOM(e),r)),c&&a++}this.dom.className=n,this.markers=t}destroy(){this.setMarkers(null,[])}};function Zu(e,t){if(e.length!=t.length)return!1;for(let n=0;n<e.length;n++)if(!e[n].compare(t[n]))return!1;return!0}var Qu=k.define(),$u=k.define(),ed=k.define({combine(e){return mr(e,{formatNumber:String,domEventHandlers:{}},{domEventHandlers(e,t){let n=Object.assign({},e);for(let e in t){let r=n[e],i=t[e];n[e]=r?(e,t,n)=>r(e,t,n)||i(e,t,n):i}return n}})}}),td=class extends Lu{constructor(e){super(),this.number=e}eq(e){return this.number==e.number}toDOM(){return document.createTextNode(this.number)}};function nd(e,t){return e.state.facet(ed).formatNumber(t,e.state)}var rd=Vu.compute([ed],e=>({class:`cm-lineNumbers`,renderEmptyElements:!1,markers(e){return e.state.facet(Qu)},lineMarker(e,t,n){return n.some(e=>e.toDOM)?null:new td(nd(e,e.state.doc.lineAt(t.from).number))},widgetMarker:(e,t,n)=>{for(let r of e.state.facet($u)){let i=r(e,t,n);if(i)return i}return null},lineMarkerChange:e=>e.startState.facet(ed)!=e.state.facet(ed),initialSpacer(e){return new td(nd(e,ad(e.state.doc.lines)))},updateSpacer(e,t){let n=nd(t.view,ad(t.view.state.doc.lines));return n==e.number?e:new td(n)},domEventHandlers:e.facet(ed).domEventHandlers,side:`before`}));function id(e={}){return[ed.of(e),Wu(),rd]}function ad(e){let t=9;for(;t<e;)t=t*10+9;return t}var od=new class extends Lu{constructor(){super(...arguments),this.elementClass=`cm-activeLineGutter`}},sd=Ru.compute([`selection`],e=>{let t=[],n=-1;for(let r of e.selection.ranges){let i=e.doc.lineAt(r.head).from;i>n&&(n=i,t.push(od.range(i)))}return N.of(t)});function cd(){return sd}var ld=1024,ud=0,dd=class{constructor(e,t){this.from=e,this.to=t}},G=class{constructor(e={}){this.id=ud++,this.perNode=!!e.perNode,this.deserialize=e.deserialize||(()=>{throw Error(`This node type doesn't define a deserialize function`)}),this.combine=e.combine||null}add(e){if(this.perNode)throw RangeError(`Can't add per-node props to node types`);return typeof e!=`function`&&(e=md.match(e)),t=>{let n=e(t);return n===void 0?null:[this,n]}}};G.closedBy=new G({deserialize:e=>e.split(` `)}),G.openedBy=new G({deserialize:e=>e.split(` `)}),G.group=new G({deserialize:e=>e.split(` `)}),G.isolate=new G({deserialize:e=>{if(e&&e!=`rtl`&&e!=`ltr`&&e!=`auto`)throw RangeError(`Invalid value for isolate: `+e);return e||`auto`}}),G.contextHash=new G({perNode:!0}),G.lookAhead=new G({perNode:!0}),G.mounted=new G({perNode:!0});var fd=class{constructor(e,t,n,r=!1){this.tree=e,this.overlay=t,this.parser=n,this.bracketed=r}static get(e){return e&&e.props&&e.props[G.mounted.id]}},pd=Object.create(null),md=class e{constructor(e,t,n,r=0){this.name=e,this.props=t,this.id=n,this.flags=r}static define(t){let n=t.props&&t.props.length?Object.create(null):pd,r=+!!t.top|(t.skipped?2:0)|(t.error?4:0)|(t.name==null?8:0),i=new e(t.name||``,n,t.id,r);if(t.props){for(let e of t.props)if(Array.isArray(e)||(e=e(i)),e){if(e[0].perNode)throw RangeError(`Can't store a per-node prop on a node type`);n[e[0].id]=e[1]}}return i}prop(e){return this.props[e.id]}get isTop(){return(this.flags&1)>0}get isSkipped(){return(this.flags&2)>0}get isError(){return(this.flags&4)>0}get isAnonymous(){return(this.flags&8)>0}is(e){if(typeof e==`string`){if(this.name==e)return!0;let t=this.prop(G.group);return t?t.indexOf(e)>-1:!1}return this.id==e}static match(e){let t=Object.create(null);for(let n in e)for(let r of n.split(` `))t[r]=e[n];return e=>{for(let n=e.prop(G.group),r=-1;r<(n?n.length:0);r++){let i=t[r<0?e.name:n[r]];if(i)return i}}}};md.none=new md(``,Object.create(null),0,8);var hd=class e{constructor(e){this.types=e;for(let t=0;t<e.length;t++)if(e[t].id!=t)throw RangeError(`Node type ids should correspond to array positions when creating a node set`)}extend(...t){let n=[];for(let e of this.types){let r=null;for(let n of t){let t=n(e);if(t){r||=Object.assign({},e.props);let n=t[1],i=t[0];i.combine&&i.id in r&&(n=i.combine(r[i.id],n)),r[i.id]=n}}n.push(r?new md(e.name,r,e.id,e.flags):e)}return new e(n)}},gd=new WeakMap,_d=new WeakMap,K;(function(e){e[e.ExcludeBuffers=1]=`ExcludeBuffers`,e[e.IncludeAnonymous=2]=`IncludeAnonymous`,e[e.IgnoreMounts=4]=`IgnoreMounts`,e[e.IgnoreOverlays=8]=`IgnoreOverlays`,e[e.EnterBracketed=16]=`EnterBracketed`})(K||={});var q=class e{constructor(e,t,n,r,i){if(this.type=e,this.children=t,this.positions=n,this.length=r,this.props=null,i&&i.length){this.props=Object.create(null);for(let[e,t]of i)this.props[typeof e==`number`?e:e.id]=t}}toString(){let e=fd.get(this);if(e&&!e.overlay)return e.tree.toString();let t=``;for(let e of this.children){let n=e.toString();n&&(t&&(t+=`,`),t+=n)}return this.type.name?(/\W/.test(this.type.name)&&!this.type.isError?JSON.stringify(this.type.name):this.type.name)+(t.length?`(`+t+`)`:``):t}cursor(e=0){return new jd(this.topNode,e)}cursorAt(e,t=0,n=0){let r=new jd(gd.get(this)||this.topNode);return r.moveTo(e,t),gd.set(this,r._tree),r}get topNode(){return new Cd(this,0,0,null)}resolve(e,t=0){let n=xd(gd.get(this)||this.topNode,e,t,!1);return gd.set(this,n),n}resolveInner(e,t=0){let n=xd(_d.get(this)||this.topNode,e,t,!0);return _d.set(this,n),n}resolveStack(e,t=0){return Ad(this,e,t)}iterate(e){let{enter:t,leave:n,from:r=0,to:i=this.length}=e,a=e.mode||0,o=(a&K.IncludeAnonymous)>0;for(let e=this.cursor(a|K.IncludeAnonymous);;){let a=!1;if(e.from<=i&&e.to>=r&&(!o&&e.type.isAnonymous||t(e)!==!1)){if(e.firstChild())continue;a=!0}for(;a&&n&&(o||!e.type.isAnonymous)&&n(e),!e.nextSibling();){if(!e.parent())return;a=!0}}}prop(e){return e.perNode?this.props?this.props[e.id]:void 0:this.type.prop(e)}get propValues(){let e=[];if(this.props)for(let t in this.props)e.push([+t,this.props[t]]);return e}balance(t={}){return this.children.length<=8?this:Id(md.none,this.children,this.positions,0,this.children.length,0,this.length,(t,n,r)=>new e(this.type,t,n,r,this.propValues),t.makeTree||((t,n,r)=>new e(md.none,t,n,r)))}static build(e){return Nd(e)}};q.empty=new q(md.none,[],[],0);var vd=class e{constructor(e,t){this.buffer=e,this.index=t}get id(){return this.buffer[this.index-4]}get start(){return this.buffer[this.index-3]}get end(){return this.buffer[this.index-2]}get size(){return this.buffer[this.index-1]}get pos(){return this.index}next(){this.index-=4}fork(){return new e(this.buffer,this.index)}},yd=class e{constructor(e,t,n){this.buffer=e,this.length=t,this.set=n}get type(){return md.none}toString(){let e=[];for(let t=0;t<this.buffer.length;)e.push(this.childString(t)),t=this.buffer[t+3];return e.join(`,`)}childString(e){let t=this.buffer[e],n=this.buffer[e+3],r=this.set.types[t],i=r.name;if(/\W/.test(i)&&!r.isError&&(i=JSON.stringify(i)),e+=4,n==e)return i;let a=[];for(;e<n;)a.push(this.childString(e)),e=this.buffer[e+3];return i+`(`+a.join(`,`)+`)`}findChild(e,t,n,r,i){let{buffer:a}=this,o=-1;for(let s=e;s!=t&&!(bd(i,r,a[s+1],a[s+2])&&(o=s,n>0));s=a[s+3]);return o}slice(t,n,r){let i=this.buffer,a=new Uint16Array(n-t),o=0;for(let e=t,s=0;e<n;){a[s++]=i[e++],a[s++]=i[e++]-r;let n=a[s++]=i[e++]-r;a[s++]=i[e++]-t,o=Math.max(o,n)}return new e(a,o,this.set)}};function bd(e,t,n,r){switch(e){case-2:return n<t;case-1:return r>=t&&n<t;case 0:return n<t&&r>t;case 1:return n<=t&&r>t;case 2:return r>t;case 4:return!0}}function xd(e,t,n,r){for(;e.from==e.to||(n<1?e.from>=t:e.from>t)||(n>-1?e.to<=t:e.to<t);){let t=!r&&e instanceof Cd&&e.index<0?null:e.parent;if(!t)return e;e=t}let i=r?0:K.IgnoreOverlays;if(r)for(let r=e,a=r.parent;a;r=a,a=r.parent)r instanceof Cd&&r.index<0&&a.enter(t,n,i)?.from!=r.from&&(e=a);for(;;){let r=e.enter(t,n,i);if(!r)return e;e=r}}var Sd=class{cursor(e=0){return new jd(this,e)}getChild(e,t=null,n=null){let r=wd(this,e,t,n);return r.length?r[0]:null}getChildren(e,t=null,n=null){return wd(this,e,t,n)}resolve(e,t=0){return xd(this,e,t,!1)}resolveInner(e,t=0){return xd(this,e,t,!0)}matchContext(e){return Td(this.parent,e)}enterUnfinishedNodesBefore(e){let t=this.childBefore(e),n=this;for(;t;){let e=t.lastChild;if(!e||e.to!=t.to)break;e.type.isError&&e.from==e.to?(n=t,t=e.prevSibling):t=e}return n}get node(){return this}get next(){return this.parent}},Cd=class e extends Sd{constructor(e,t,n,r){super(),this._tree=e,this.from=t,this.index=n,this._parent=r}get type(){return this._tree.type}get name(){return this._tree.type.name}get to(){return this.from+this._tree.length}nextChild(t,n,r,i,a=0){for(let o=this;;){for(let{children:s,positions:c}=o._tree,l=n>0?s.length:-1;t!=l;t+=n){let l=s[t],u=c[t]+o.from,d;if(a&K.EnterBracketed&&l instanceof q&&(d=fd.get(l))&&!d.overlay&&d.bracketed&&r>=u&&r<=u+l.length||bd(i,r,u,u+l.length)){if(l instanceof yd){if(a&K.ExcludeBuffers)continue;let e=l.findChild(0,l.buffer.length,n,r-u,i);if(e>-1)return new Dd(new Ed(o,l,t,u),null,e)}else if(a&K.IncludeAnonymous||!l.type.isAnonymous||Md(l)){let s;if(!(a&K.IgnoreMounts)&&(s=fd.get(l))&&!s.overlay)return new e(s.tree,u,t,o);let c=new e(l,u,t,o);return a&K.IncludeAnonymous||!c.type.isAnonymous?c:c.nextChild(n<0?l.children.length-1:0,n,r,i,a)}}}if(a&K.IncludeAnonymous||!o.type.isAnonymous||(t=o.index>=0?o.index+n:n<0?-1:o._parent._tree.children.length,o=o._parent,!o))return null}}get firstChild(){return this.nextChild(0,1,0,4)}get lastChild(){return this.nextChild(this._tree.children.length-1,-1,0,4)}childAfter(e){return this.nextChild(0,1,e,2)}childBefore(e){return this.nextChild(this._tree.children.length-1,-1,e,-2)}prop(e){return this._tree.prop(e)}enter(t,n,r=0){let i;if(!(r&K.IgnoreOverlays)&&(i=fd.get(this._tree))&&i.overlay){let a=t-this.from,o=r&K.EnterBracketed&&i.bracketed;for(let{from:t,to:r}of i.overlay)if((n>0||o?t<=a:t<a)&&(n<0||o?r>=a:r>a))return new e(i.tree,i.overlay[0].from+this.from,-1,this)}return this.nextChild(0,1,t,n,r)}nextSignificantParent(){let e=this;for(;e.type.isAnonymous&&e._parent;)e=e._parent;return e}get parent(){return this._parent?this._parent.nextSignificantParent():null}get nextSibling(){return this._parent&&this.index>=0?this._parent.nextChild(this.index+1,1,0,4):null}get prevSibling(){return this._parent&&this.index>=0?this._parent.nextChild(this.index-1,-1,0,4):null}get tree(){return this._tree}toTree(){return this._tree}toString(){return this._tree.toString()}};function wd(e,t,n,r){let i=e.cursor(),a=[];if(!i.firstChild())return a;if(n!=null){for(let e=!1;!e;)if(e=i.type.is(n),!i.nextSibling())return a}for(;;){if(r!=null&&i.type.is(r))return a;if(i.type.is(t)&&a.push(i.node),!i.nextSibling())return r==null?a:[]}}function Td(e,t,n=t.length-1){for(let r=e;n>=0;r=r.parent){if(!r)return!1;if(!r.type.isAnonymous){if(t[n]&&t[n]!=r.name)return!1;n--}}return!0}var Ed=class{constructor(e,t,n,r){this.parent=e,this.buffer=t,this.index=n,this.start=r}},Dd=class e extends Sd{get name(){return this.type.name}get from(){return this.context.start+this.context.buffer.buffer[this.index+1]}get to(){return this.context.start+this.context.buffer.buffer[this.index+2]}constructor(e,t,n){super(),this.context=e,this._parent=t,this.index=n,this.type=e.buffer.set.types[e.buffer.buffer[n]]}child(t,n,r){let{buffer:i}=this.context,a=i.findChild(this.index+4,i.buffer[this.index+3],t,n-this.context.start,r);return a<0?null:new e(this.context,this,a)}get firstChild(){return this.child(1,0,4)}get lastChild(){return this.child(-1,0,4)}childAfter(e){return this.child(1,e,2)}childBefore(e){return this.child(-1,e,-2)}prop(e){return this.type.prop(e)}enter(t,n,r=0){if(r&K.ExcludeBuffers)return null;let{buffer:i}=this.context,a=i.findChild(this.index+4,i.buffer[this.index+3],n>0?1:-1,t-this.context.start,n);return a<0?null:new e(this.context,this,a)}get parent(){return this._parent||this.context.parent.nextSignificantParent()}externalSibling(e){return this._parent?null:this.context.parent.nextChild(this.context.index+e,e,0,4)}get nextSibling(){let{buffer:t}=this.context,n=t.buffer[this.index+3];return n<(this._parent?t.buffer[this._parent.index+3]:t.buffer.length)?new e(this.context,this._parent,n):this.externalSibling(1)}get prevSibling(){let{buffer:t}=this.context,n=this._parent?this._parent.index+4:0;return this.index==n?this.externalSibling(-1):new e(this.context,this._parent,t.findChild(n,this.index,-1,0,4))}get tree(){return null}toTree(){let e=[],t=[],{buffer:n}=this.context,r=this.index+4,i=n.buffer[this.index+3];if(i>r){let a=n.buffer[this.index+1];e.push(n.slice(r,i,a)),t.push(0)}return new q(this.type,e,t,this.to-this.from)}toString(){return this.context.buffer.childString(this.index)}};function Od(e){if(!e.length)return null;let t=0,n=e[0];for(let r=1;r<e.length;r++){let i=e[r];(i.from>n.from||i.to<n.to)&&(n=i,t=r)}let r=n instanceof Cd&&n.index<0?null:n.parent,i=e.slice();return r?i[t]=r:i.splice(t,1),new kd(i,n)}var kd=class{constructor(e,t){this.heads=e,this.node=t}get next(){return Od(this.heads)}};function Ad(e,t,n){let r=e.resolveInner(t,n),i=null;for(let e=r instanceof Cd?r:r.context.parent;e;e=e.parent)if(e.index<0){let a=e.parent;(i||=[r]).push(a.resolve(t,n)),e=a}else{let a=fd.get(e.tree);if(a&&a.overlay&&a.overlay[0].from<=t&&a.overlay[a.overlay.length-1].to>=t){let o=new Cd(a.tree,a.overlay[0].from+e.from,-1,e);(i||=[r]).push(xd(o,t,n,!1))}}return i?Od(i):r}var jd=class{get name(){return this.type.name}constructor(e,t=0){if(this.buffer=null,this.stack=[],this.index=0,this.bufferNode=null,this.mode=t&~K.EnterBracketed,e instanceof Cd)this.yieldNode(e);else{this._tree=e.context.parent,this.buffer=e.context;for(let t=e._parent;t;t=t._parent)this.stack.unshift(t.index);this.bufferNode=e,this.yieldBuf(e.index)}}yieldNode(e){return e?(this._tree=e,this.type=e.type,this.from=e.from,this.to=e.to,!0):!1}yieldBuf(e,t){this.index=e;let{start:n,buffer:r}=this.buffer;return this.type=t||r.set.types[r.buffer[e]],this.from=n+r.buffer[e+1],this.to=n+r.buffer[e+2],!0}yield(e){return e?e instanceof Cd?(this.buffer=null,this.yieldNode(e)):(this.buffer=e.context,this.yieldBuf(e.index,e.type)):!1}toString(){return this.buffer?this.buffer.buffer.childString(this.index):this._tree.toString()}enterChild(e,t,n){if(!this.buffer)return this.yield(this._tree.nextChild(e<0?this._tree._tree.children.length-1:0,e,t,n,this.mode));let{buffer:r}=this.buffer,i=r.findChild(this.index+4,r.buffer[this.index+3],e,t-this.buffer.start,n);return i<0?!1:(this.stack.push(this.index),this.yieldBuf(i))}firstChild(){return this.enterChild(1,0,4)}lastChild(){return this.enterChild(-1,0,4)}childAfter(e){return this.enterChild(1,e,2)}childBefore(e){return this.enterChild(-1,e,-2)}enter(e,t,n=this.mode){return this.buffer?n&K.ExcludeBuffers?!1:this.enterChild(1,e,t):this.yield(this._tree.enter(e,t,n))}parent(){if(!this.buffer)return this.yieldNode(this.mode&K.IncludeAnonymous?this._tree._parent:this._tree.parent);if(this.stack.length)return this.yieldBuf(this.stack.pop());let e=this.mode&K.IncludeAnonymous?this.buffer.parent:this.buffer.parent.nextSignificantParent();return this.buffer=null,this.yieldNode(e)}sibling(e){if(!this.buffer)return this._tree._parent?this.yield(this._tree.index<0?null:this._tree._parent.nextChild(this._tree.index+e,e,0,4,this.mode)):!1;let{buffer:t}=this.buffer,n=this.stack.length-1;if(e<0){let e=n<0?0:this.stack[n]+4;if(this.index!=e)return this.yieldBuf(t.findChild(e,this.index,-1,0,4))}else{let e=t.buffer[this.index+3];if(e<(n<0?t.buffer.length:t.buffer[this.stack[n]+3]))return this.yieldBuf(e)}return n<0&&this.yield(this.buffer.parent.nextChild(this.buffer.index+e,e,0,4,this.mode))}nextSibling(){return this.sibling(1)}prevSibling(){return this.sibling(-1)}atLastNode(e){let t,n,{buffer:r}=this;if(r){if(e>0){if(this.index<r.buffer.buffer.length)return!1}else for(let e=0;e<this.index;e++)if(r.buffer.buffer[e+3]<this.index)return!1;({index:t,parent:n}=r)}else({index:t,_parent:n}=this._tree);for(;n;{index:t,_parent:n}=n)if(t>-1)for(let r=t+e,i=e<0?-1:n._tree.children.length;r!=i;r+=e){let e=n._tree.children[r];if(this.mode&K.IncludeAnonymous||e instanceof yd||!e.type.isAnonymous||Md(e))return!1}return!0}move(e,t){if(t&&this.enterChild(e,0,4))return!0;for(;;){if(this.sibling(e))return!0;if(this.atLastNode(e)||!this.parent())return!1}}next(e=!0){return this.move(1,e)}prev(e=!0){return this.move(-1,e)}moveTo(e,t=0){for(;(this.from==this.to||(t<1?this.from>=e:this.from>e)||(t>-1?this.to<=e:this.to<e))&&this.parent(););for(;this.enterChild(1,e,t););return this}get node(){if(!this.buffer)return this._tree;let e=this.bufferNode,t=null,n=0;if(e&&e.context==this.buffer)scan:for(let r=this.index,i=this.stack.length;i>=0;){for(let a=e;a;a=a._parent)if(a.index==r){if(r==this.index)return a;t=a,n=i+1;break scan}r=this.stack[--i]}for(let e=n;e<this.stack.length;e++)t=new Dd(this.buffer,t,this.stack[e]);return this.bufferNode=new Dd(this.buffer,t,this.index)}get tree(){return this.buffer?null:this._tree._tree}iterate(e,t){for(let n=0;;){let r=!1;if(this.type.isAnonymous||e(this)!==!1){if(this.firstChild()){n++;continue}this.type.isAnonymous||(r=!0)}for(;;){if(r&&t&&t(this),r=this.type.isAnonymous,!n)return;if(this.nextSibling())break;this.parent(),n--,r=!0}}}matchContext(e){if(!this.buffer)return Td(this.node.parent,e);let{buffer:t}=this.buffer,{types:n}=t.set;for(let r=e.length-1,i=this.stack.length-1;r>=0;i--){if(i<0)return Td(this._tree,e,r);let a=n[t.buffer[this.stack[i]]];if(!a.isAnonymous){if(e[r]&&e[r]!=a.name)return!1;r--}}return!0}};function Md(e){return e.children.some(e=>e instanceof yd||!e.type.isAnonymous||Md(e))}function Nd(e){let{buffer:t,nodeSet:n,maxBufferLength:r=ld,reused:i=[],minRepeatType:a=n.types.length}=e,o=Array.isArray(t)?new vd(t,t.length):t,s=n.types,c=0,l=0;function u(e,t,_,v,y,b){let{id:x,start:S,end:ee,size:te}=o,ne=l,re=c;if(te<0){if(o.next(),te==-1){let t=i[x];_.push(t),v.push(S-e);return}if(te==-3){c=x;return}if(te==-4){l=x;return}throw RangeError(`Unrecognized record size: ${te}`)}let ie=s[x],ae,oe,se=S-e;if(ee-S<=r&&(oe=h(o.pos-t,y))){let t=new Uint16Array(oe.size-oe.skip),r=o.pos-oe.size,i=t.length;for(;o.pos>r;)i=g(oe.start,t,i);ae=new yd(t,ee-oe.start,n),se=oe.start-e}else{let e=o.pos-te;o.next();let t=[],s=[],c=x>=a?x:-1,h=0,g=ee,_=ne;for(;o.pos>e;)c>=0&&o.id==c&&o.size>=0?(o.end<=g-r&&(p(t,s,S,h,o.end,g,c,_,re),h=t.length,g=o.end,_=l),o.next()):b>2500?d(S,e,t,s):(c>=0&&o.size==-1&&i[o.id].type==n.types[c]&&(h<t.length&&p(t,s,S,h,o.end,g,c,_,re),h=t.length+1,g=o.start,_=l),u(S,e,t,s,c,b+1));if(c>=0&&h>0&&h<t.length&&p(t,s,S,h,S,g,c,_,re),t.reverse(),s.reverse(),c>-1&&h>0){let e=f(ie,re);ae=Id(ie,t,s,0,t.length,0,ee-S,e,e)}else ae=m(ie,t,s,ee-S,ne-ee,re)}_.push(ae),v.push(se)}function d(e,t,i,a){let s=[],c=0,l=-1;for(;o.pos>t;){let{id:e,start:t,end:n,size:i}=o;if(i>4)o.next();else if(l>-1&&t<l)break;else l<0&&(l=n-r),s.push(e,t,n),c++,o.next()}if(c){let t=new Uint16Array(c*4),r=s[s.length-2];for(let e=s.length-3,n=0;e>=0;e-=3)t[n++]=s[e],t[n++]=s[e+1]-r,t[n++]=s[e+2]-r,t[n++]=n;i.push(new yd(t,s[2]-r,n)),a.push(r-e)}}function f(e,t){return(n,r,i)=>{let a=0,o=n.length-1,s,c;if(o>=0&&(s=n[o])instanceof q){if(!o&&s.type==e&&s.length==i)return s;(c=s.prop(G.lookAhead))&&(a=r[o]+s.length+c-i)}return m(e,n,r,i,a,t)}}function p(e,t,r,i,a,o,s,c,l){let u=[],d=[];for(;e.length>i;)u.push(e.pop()),d.push(t.pop()+r-a);e.push(m(n.types[s],u,d,o-a,c-o,l)),t.push(a-r)}function m(e,t,n,r,i,a,o){if(a){let e=[G.contextHash,a];o=o?[e].concat(o):[e]}if(i>25){let e=[G.lookAhead,i];o=o?[e].concat(o):[e]}return new q(e,t,n,r,o)}function h(e,t){let n=o.fork(),i=0,s=0,c=0,l=n.end-r,u={size:0,start:0,skip:0};scan:for(let r=n.pos-e;n.pos>r;){let e=n.size;if(n.id==t&&e>=0){u.size=i,u.start=s,u.skip=c,c+=4,i+=4,n.next();continue}let o=n.pos-e;if(e<0||o<r||n.start<l)break;let d=n.id>=a?4:0,f=n.start;for(n.next();n.pos>o;){if(n.size<0){if(n.size==-3||n.size==-4)d+=4;else break scan}else n.id>=a&&(d+=4);n.next()}s=f,i+=e,c+=d}return(t<0||i==e)&&(u.size=i,u.start=s,u.skip=c),u.size>4?u:void 0}function g(e,t,n){let{id:r,start:i,end:s,size:u}=o;if(o.next(),u>=0&&r<a){let a=n;if(u>4){let r=o.pos-(u-4);for(;o.pos>r;)n=g(e,t,n)}t[--n]=a,t[--n]=s-e,t[--n]=i-e,t[--n]=r}else u==-3?c=r:u==-4&&(l=r);return n}let _=[],v=[];for(;o.pos>0;)u(e.start||0,e.bufferStart||0,_,v,-1,0);let y=e.length??(_.length?v[0]+_[0].length:0);return new q(s[e.topID],_.reverse(),v.reverse(),y)}var Pd=new WeakMap;function Fd(e,t){if(!e.isAnonymous||t instanceof yd||t.type!=e)return 1;let n=Pd.get(t);if(n==null){n=1;for(let r of t.children){if(r.type!=e||!(r instanceof q)){n=1;break}n+=Fd(e,r)}Pd.set(t,n)}return n}function Id(e,t,n,r,i,a,o,s,c){let l=0;for(let n=r;n<i;n++)l+=Fd(e,t[n]);let u=Math.ceil(l*1.5/8),d=[],f=[];function p(t,n,r,i,o){for(let s=r;s<i;){let r=s,l=n[s],m=Fd(e,t[s]);for(s++;s<i;s++){let n=Fd(e,t[s]);if(m+n>=u)break;m+=n}if(s==r+1){if(m>u){let e=t[r];p(e.children,e.positions,0,e.children.length,n[r]+o);continue}d.push(t[r])}else{let i=n[s-1]+t[s-1].length-l;d.push(Id(e,t,n,r,s,l,i,null,c))}f.push(l+o-a)}}return p(t,n,r,i,0),(s||c)(d,f,o)}var Ld=class{constructor(){this.map=new WeakMap}setBuffer(e,t,n){let r=this.map.get(e);r||this.map.set(e,r=new Map),r.set(t,n)}getBuffer(e,t){let n=this.map.get(e);return n&&n.get(t)}set(e,t){e instanceof Dd?this.setBuffer(e.context.buffer,e.index,t):e instanceof Cd&&this.map.set(e.tree,t)}get(e){return e instanceof Dd?this.getBuffer(e.context.buffer,e.index):e instanceof Cd?this.map.get(e.tree):void 0}cursorSet(e,t){e.buffer?this.setBuffer(e.buffer.buffer,e.index,t):this.map.set(e.tree,t)}cursorGet(e){return e.buffer?this.getBuffer(e.buffer.buffer,e.index):this.map.get(e.tree)}},Rd=class e{constructor(e,t,n,r,i=!1,a=!1){this.from=e,this.to=t,this.tree=n,this.offset=r,this.open=!!i|(a?2:0)}get openStart(){return(this.open&1)>0}get openEnd(){return(this.open&2)>0}static addTree(t,n=[],r=!1){let i=[new e(0,t.length,t,0,!1,r)];for(let e of n)e.to>t.length&&i.push(e);return i}static applyChanges(t,n,r=128){if(!n.length)return t;let i=[],a=1,o=t.length?t[0]:null;for(let s=0,c=0,l=0;;s++){let u=s<n.length?n[s]:null,d=u?u.fromA:1e9;if(d-c>=r)for(;o&&o.from<d;){let n=o;if(c>=n.from||d<=n.to||l){let t=Math.max(n.from,c)-l,r=Math.min(n.to,d)-l;n=t>=r?null:new e(t,r,n.tree,n.offset+l,s>0,!!u)}if(n&&i.push(n),o.to>d)break;o=a<t.length?t[a++]:null}if(!u)break;c=u.toA,l=u.toA-u.toB}return i}},zd=class{startParse(e,t,n){return typeof e==`string`&&(e=new Bd(e)),n=n?n.length?n.map(e=>new dd(e.from,e.to)):[new dd(0,0)]:[new dd(0,e.length)],this.createParse(e,t||[],n)}parse(e,t,n){let r=this.startParse(e,t,n);for(;;){let e=r.advance();if(e)return e}}},Bd=class{constructor(e){this.string=e}get length(){return this.string.length}chunk(e){return this.string.slice(e)}get lineChunks(){return!1}read(e,t){return this.string.slice(e,t)}};new G({perNode:!0});var Vd=0,Hd=class e{constructor(e,t,n,r){this.name=e,this.set=t,this.base=n,this.modified=r,this.id=Vd++}toString(){let{name:e}=this;for(let t of this.modified)t.name&&(e=`${t.name}(${e})`);return e}static define(t,n){let r=typeof t==`string`?t:`?`;if(t instanceof e&&(n=t),n?.base)throw Error(`Can not derive from a modified tag`);let i=new e(r,[],null,[]);if(i.set.push(i),n)for(let e of n.set)i.set.push(e);return i}static defineModifier(e){let t=new Wd(e);return e=>e.modified.indexOf(t)>-1?e:Wd.get(e.base||e,e.modified.concat(t).sort((e,t)=>e.id-t.id))}},Ud=0,Wd=class e{constructor(e){this.name=e,this.instances=[],this.id=Ud++}static get(t,n){if(!n.length)return t;let r=n[0].instances.find(e=>e.base==t&&Gd(n,e.modified));if(r)return r;let i=[],a=new Hd(t.name,i,t,n);for(let e of n)e.instances.push(a);let o=Kd(n);for(let n of t.set)if(!n.modified.length)for(let t of o)i.push(e.get(n,t));return a}};function Gd(e,t){return e.length==t.length&&e.every((e,n)=>e==t[n])}function Kd(e){let t=[[]];for(let n=0;n<e.length;n++)for(let r=0,i=t.length;r<i;r++)t.push(t[r].concat(e[n]));return t.sort((e,t)=>t.length-e.length)}function qd(e){let t=Object.create(null);for(let n in e){let r=e[n];Array.isArray(r)||(r=[r]);for(let e of n.split(` `))if(e){let n=[],i=2,a=e;for(let t=0;;){if(a==`...`&&t>0&&t+3==e.length){i=1;break}let r=/^"(?:[^"\\]|\\.)*?"|[^\/!]+/.exec(a);if(!r)throw RangeError(`Invalid path: `+e);if(n.push(r[0]==`*`?``:r[0][0]==`"`?JSON.parse(r[0]):r[0]),t+=r[0].length,t==e.length)break;let o=e[t++];if(t==e.length&&o==`!`){i=0;break}if(o!=`/`)throw RangeError(`Invalid path: `+e);a=e.slice(t)}let o=n.length-1,s=n[o];if(!s)throw RangeError(`Invalid path: `+e);t[s]=new Yd(r,i,o>0?n.slice(0,o):null).sort(t[s])}}return Jd.add(t)}var Jd=new G({combine(e,t){let n,r,i;for(;e||t;){if(!e||t&&e.depth<=t.depth?(i=t,t=t.next):(i=e,e=e.next),n&&n.mode==i.mode&&!i.context&&!n.context)continue;let a=new Yd(i.tags,i.mode,i.context);n?n.next=a:r=a,n=a}return r}}),Yd=class{constructor(e,t,n,r){this.tags=e,this.mode=t,this.context=n,this.next=r}get opaque(){return this.mode==0}get inherit(){return this.mode==1}sort(e){return!e||e.depth<this.depth?(this.next=e,this):(e.next=this.sort(e.next),e)}get depth(){return this.context?this.context.length:0}};Yd.empty=new Yd([],2,null);function Xd(e,t){let n=Object.create(null);for(let t of e)if(!Array.isArray(t.tag))n[t.tag.id]=t.class;else for(let e of t.tag)n[e.id]=t.class;let{scope:r,all:i=null}=t||{};return{style:e=>{let t=i;for(let r of e)for(let e of r.set){let r=n[e.id];if(r){t=t?t+` `+r:r;break}}return t},scope:r}}function Zd(e,t){let n=null;for(let r of e){let e=r.style(t);e&&(n=n?n+` `+e:e)}return n}function Qd(e,t,n,r=0,i=e.length){let a=new $d(r,Array.isArray(t)?t:[t],n);a.highlightRange(e.cursor(),r,i,``,a.highlighters),a.flush(i)}var $d=class{constructor(e,t,n){this.at=e,this.highlighters=t,this.span=n,this.class=``}startSpan(e,t){t!=this.class&&(this.flush(e),e>this.at&&(this.at=e),this.class=t)}flush(e){e>this.at&&this.class&&this.span(this.at,e,this.class)}highlightRange(e,t,n,r,i){let{type:a,from:o,to:s}=e;if(o>=n||s<=t)return;a.isTop&&(i=this.highlighters.filter(e=>!e.scope||e.scope(a)));let c=r,l=ef(e)||Yd.empty,u=Zd(i,l.tags);if(u&&(c&&(c+=` `),c+=u,l.mode==1&&(r+=(r?` `:``)+u)),this.startSpan(Math.max(t,o),c),l.opaque)return;let d=e.tree&&e.tree.prop(G.mounted);if(d&&d.overlay){let a=e.node.enter(d.overlay[0].from+o,1),l=this.highlighters.filter(e=>!e.scope||e.scope(d.tree.type)),u=e.firstChild();for(let f=0,p=o;;f++){let m=f<d.overlay.length?d.overlay[f]:null,h=m?m.from+o:s,g=Math.max(t,p),_=Math.min(n,h);if(g<_&&u)for(;e.from<_&&(this.highlightRange(e,g,_,r,i),this.startSpan(Math.min(_,e.to),c),!(e.to>=h||!e.nextSibling())););if(!m||h>n)break;p=m.to+o,p>t&&(this.highlightRange(a.cursor(),Math.max(t,m.from+o),Math.min(n,p),``,l),this.startSpan(Math.min(n,p),c))}u&&e.parent()}else if(e.firstChild()){d&&(r=``);do if(!(e.to<=t)){if(e.from>=n)break;this.highlightRange(e,t,n,r,i),this.startSpan(Math.min(n,e.to),c)}while(e.nextSibling());e.parent()}}};function ef(e){let t=e.type.prop(Jd);for(;t&&t.context&&!e.matchContext(t.context);)t=t.next;return t||null}var J=Hd.define,tf=J(),nf=J(),rf=J(nf),af=J(nf),of=J(),sf=J(of),cf=J(of),lf=J(),uf=J(lf),df=J(),ff=J(),pf=J(),mf=J(pf),hf=J(),Y={comment:tf,lineComment:J(tf),blockComment:J(tf),docComment:J(tf),name:nf,variableName:J(nf),typeName:rf,tagName:J(rf),propertyName:af,attributeName:J(af),className:J(nf),labelName:J(nf),namespace:J(nf),macroName:J(nf),literal:of,string:sf,docString:J(sf),character:J(sf),attributeValue:J(sf),number:cf,integer:J(cf),float:J(cf),bool:J(of),regexp:J(of),escape:J(of),color:J(of),url:J(of),keyword:df,self:J(df),null:J(df),atom:J(df),unit:J(df),modifier:J(df),operatorKeyword:J(df),controlKeyword:J(df),definitionKeyword:J(df),moduleKeyword:J(df),operator:ff,derefOperator:J(ff),arithmeticOperator:J(ff),logicOperator:J(ff),bitwiseOperator:J(ff),compareOperator:J(ff),updateOperator:J(ff),definitionOperator:J(ff),typeOperator:J(ff),controlOperator:J(ff),punctuation:pf,separator:J(pf),bracket:mf,angleBracket:J(mf),squareBracket:J(mf),paren:J(mf),brace:J(mf),content:lf,heading:uf,heading1:J(uf),heading2:J(uf),heading3:J(uf),heading4:J(uf),heading5:J(uf),heading6:J(uf),contentSeparator:J(lf),list:J(lf),quote:J(lf),emphasis:J(lf),strong:J(lf),link:J(lf),monospace:J(lf),strikethrough:J(lf),inserted:J(),deleted:J(),changed:J(),invalid:J(),meta:hf,documentMeta:J(hf),annotation:J(hf),processingInstruction:J(hf),definition:Hd.defineModifier(`definition`),constant:Hd.defineModifier(`constant`),function:Hd.defineModifier(`function`),standard:Hd.defineModifier(`standard`),local:Hd.defineModifier(`local`),special:Hd.defineModifier(`special`)};for(let e in Y){let t=Y[e];t instanceof Hd&&(t.name=e)}Xd([{tag:Y.link,class:`tok-link`},{tag:Y.heading,class:`tok-heading`},{tag:Y.emphasis,class:`tok-emphasis`},{tag:Y.strong,class:`tok-strong`},{tag:Y.keyword,class:`tok-keyword`},{tag:Y.atom,class:`tok-atom`},{tag:Y.bool,class:`tok-bool`},{tag:Y.url,class:`tok-url`},{tag:Y.labelName,class:`tok-labelName`},{tag:Y.inserted,class:`tok-inserted`},{tag:Y.deleted,class:`tok-deleted`},{tag:Y.literal,class:`tok-literal`},{tag:Y.string,class:`tok-string`},{tag:Y.number,class:`tok-number`},{tag:[Y.regexp,Y.escape,Y.special(Y.string)],class:`tok-string2`},{tag:Y.variableName,class:`tok-variableName`},{tag:Y.local(Y.variableName),class:`tok-variableName tok-local`},{tag:Y.definition(Y.variableName),class:`tok-variableName tok-definition`},{tag:Y.special(Y.variableName),class:`tok-variableName2`},{tag:Y.definition(Y.propertyName),class:`tok-propertyName tok-definition`},{tag:Y.typeName,class:`tok-typeName`},{tag:Y.namespace,class:`tok-namespace`},{tag:Y.className,class:`tok-className`},{tag:Y.macroName,class:`tok-macroName`},{tag:Y.propertyName,class:`tok-propertyName`},{tag:Y.operator,class:`tok-operator`},{tag:Y.comment,class:`tok-comment`},{tag:Y.meta,class:`tok-meta`},{tag:Y.invalid,class:`tok-invalid`},{tag:Y.punctuation,class:`tok-punctuation`}]);var gf=new G;function _f(e){return k.define({combine:e?t=>t.concat(e):void 0})}var vf=new G,yf=class{constructor(e,t,n=[],r=``){this.data=e,this.name=r,M.prototype.hasOwnProperty(`tree`)||Object.defineProperty(M.prototype,"tree",{get(){return X(this)}}),this.parser=t,this.extension=[Af.of(this),M.languageData.of((e,t,n)=>{let r=bf(e,t,n),i=r.type.prop(gf);if(!i)return[];let a=e.facet(i),o=r.type.prop(vf);if(o){let i=r.resolve(t-r.from,n);for(let t of o)if(t.test(i,e)){let n=e.facet(t.facet);return t.type==`replace`?n:n.concat(a)}}return a})].concat(n)}isActiveAt(e,t,n=-1){return bf(e,t,n).type.prop(gf)==this.data}findRegions(e){let t=e.facet(Af);if(t?.data==this.data)return[{from:0,to:e.doc.length}];if(!t||!t.allowsNesting)return[];let n=[],r=(e,t)=>{if(e.prop(gf)==this.data){n.push({from:t,to:t+e.length});return}let i=e.prop(G.mounted);if(i){if(i.tree.prop(gf)==this.data){if(i.overlay)for(let e of i.overlay)n.push({from:e.from+t,to:e.to+t});else n.push({from:t,to:t+e.length});return}if(i.overlay){let e=n.length;if(r(i.tree,i.overlay[0].from+t),n.length>e)return}}for(let n=0;n<e.children.length;n++){let i=e.children[n];i instanceof q&&r(i,e.positions[n]+t)}};return r(X(e),0),n}get allowsNesting(){return!0}};yf.setState=A.define();function bf(e,t,n){let r=e.facet(Af),i=X(e).topNode;if(!r||r.allowsNesting)for(let e=i;e;e=e.enter(t,n,K.ExcludeBuffers|K.EnterBracketed))e.type.isTop&&(i=e);return i}var xf=class e extends yf{constructor(e,t,n){super(e,t,[],n),this.parser=t}static define(t){let n=_f(t.languageData);return new e(n,t.parser.configure({props:[gf.add(e=>e.isTop?n:void 0)]}),t.name)}configure(t,n){return new e(this.data,this.parser.configure(t),n||this.name)}get allowsNesting(){return this.parser.hasWrappers()}};function X(e){let t=e.field(yf.state,!1);return t?t.tree:q.empty}var Sf=class{constructor(e){this.doc=e,this.cursorPos=0,this.string=``,this.cursor=e.iter()}get length(){return this.doc.length}syncTo(e){return this.string=this.cursor.next(e-this.cursorPos).value,this.cursorPos=e+this.string.length,this.cursorPos-this.string.length}chunk(e){return this.syncTo(e),this.string}get lineChunks(){return!0}read(e,t){let n=this.cursorPos-this.string.length;return e<n||t>=this.cursorPos?this.doc.sliceString(e,t):this.string.slice(e-n,t-n)}},Cf=null,wf=class e{constructor(e,t,n=[],r,i,a,o,s){this.parser=e,this.state=t,this.fragments=n,this.tree=r,this.treeLen=i,this.viewport=a,this.skipped=o,this.scheduleOn=s,this.parse=null,this.tempSkipped=[]}static create(t,n,r){return new e(t,n,[],q.empty,0,r,[],null)}startParse(){return this.parser.startParse(new Sf(this.state.doc),this.fragments)}work(e,t){return t!=null&&t>=this.state.doc.length&&(t=void 0),this.tree!=q.empty&&this.isDone(t??this.state.doc.length)?(this.takeTree(),!0):this.withContext(()=>{if(typeof e==`number`){let t=Date.now()+e;e=()=>Date.now()>t}for(this.parse||=this.startParse(),t!=null&&(this.parse.stoppedAt==null||this.parse.stoppedAt>t)&&t<this.state.doc.length&&this.parse.stopAt(t);;){let n=this.parse.advance();if(n){if(this.fragments=this.withoutTempSkipped(Rd.addTree(n,this.fragments,this.parse.stoppedAt!=null)),this.treeLen=this.parse.stoppedAt??this.state.doc.length,this.tree=n,this.parse=null,this.treeLen<(t??this.state.doc.length))this.parse=this.startParse();else return!0}if(e())return!1}})}takeTree(){let e,t;this.parse&&(e=this.parse.parsedPos)>=this.treeLen&&((this.parse.stoppedAt==null||this.parse.stoppedAt>e)&&this.parse.stopAt(e),this.withContext(()=>{for(;!(t=this.parse.advance()););}),this.treeLen=e,this.tree=t,this.fragments=this.withoutTempSkipped(Rd.addTree(this.tree,this.fragments,!0)),this.parse=null)}withContext(e){let t=Cf;Cf=this;try{return e()}finally{Cf=t}}withoutTempSkipped(e){for(let t;t=this.tempSkipped.pop();)e=Tf(e,t.from,t.to);return e}changes(t,n){let{fragments:r,tree:i,treeLen:a,viewport:o,skipped:s}=this;if(this.takeTree(),!t.empty){let e=[];if(t.iterChangedRanges((t,n,r,i)=>e.push({fromA:t,toA:n,fromB:r,toB:i})),r=Rd.applyChanges(r,e),i=q.empty,a=0,o={from:t.mapPos(o.from,-1),to:t.mapPos(o.to,1)},this.skipped.length){s=[];for(let e of this.skipped){let n=t.mapPos(e.from,1),r=t.mapPos(e.to,-1);n<r&&s.push({from:n,to:r})}}}return new e(this.parser,n,r,i,a,o,s,this.scheduleOn)}updateViewport(e){if(this.viewport.from==e.from&&this.viewport.to==e.to)return!1;this.viewport=e;let t=this.skipped.length;for(let t=0;t<this.skipped.length;t++){let{from:n,to:r}=this.skipped[t];n<e.to&&r>e.from&&(this.fragments=Tf(this.fragments,n,r),this.skipped.splice(t--,1))}return this.skipped.length>=t?!1:(this.reset(),!0)}reset(){this.parse&&=(this.takeTree(),null)}skipUntilInView(e,t){this.skipped.push({from:e,to:t})}static getSkippingParser(e){return new class extends zd{createParse(t,n,r){let i=r[0].from,a=r[r.length-1].to;return{parsedPos:i,advance(){let t=Cf;if(t){for(let e of r)t.tempSkipped.push(e);e&&(t.scheduleOn=t.scheduleOn?Promise.all([t.scheduleOn,e]):e)}return this.parsedPos=a,new q(md.none,[],[],a-i)},stoppedAt:null,stopAt(){}}}}}isDone(e){e=Math.min(e,this.state.doc.length);let t=this.fragments;return this.treeLen>=e&&t.length&&t[0].from==0&&t[0].to>=e}static get(){return Cf}};function Tf(e,t,n){return Rd.applyChanges(e,[{fromA:t,toA:n,fromB:t,toB:n}])}var Ef=class e{constructor(e){this.context=e,this.tree=e.tree}apply(t){if(!t.docChanged&&this.tree==this.context.tree)return this;let n=this.context.changes(t.changes,t.state),r=this.context.treeLen==t.startState.doc.length?void 0:Math.max(t.changes.mapPos(this.context.treeLen),n.viewport.to);return n.work(20,r)||n.takeTree(),new e(n)}static init(t){let n=Math.min(3e3,t.doc.length),r=wf.create(t.facet(Af).parser,t,{from:0,to:n});return r.work(20,n)||r.takeTree(),new e(r)}};yf.state=Pn.define({create:Ef.init,update(e,t){for(let e of t.effects)if(e.is(yf.setState))return e.value;return t.startState.facet(Af)==t.state.facet(Af)?e.apply(t):Ef.init(t.state)}});var Df=e=>{let t=setTimeout(()=>e(),500);return()=>clearTimeout(t)};typeof requestIdleCallback<`u`&&(Df=e=>{let t=-1,n=setTimeout(()=>{t=requestIdleCallback(e,{timeout:400})},100);return()=>t<0?clearTimeout(n):cancelIdleCallback(t)});var Of=typeof navigator<`u`&&navigator.scheduling?.isInputPending?()=>navigator.scheduling.isInputPending():null,kf=V.fromClass(class{constructor(e){this.view=e,this.working=null,this.workScheduled=0,this.chunkEnd=-1,this.chunkBudget=-1,this.work=this.work.bind(this),this.scheduleWork()}update(e){let t=this.view.state.field(yf.state).context;(t.updateViewport(e.view.viewport)||this.view.viewport.to>t.treeLen)&&this.scheduleWork(),(e.docChanged||e.selectionSet)&&(this.view.hasFocus&&(this.chunkBudget+=50),this.scheduleWork()),this.checkAsyncSchedule(t)}scheduleWork(){if(this.working)return;let{state:e}=this.view,t=e.field(yf.state);t.tree==t.context.tree&&t.context.isDone(e.doc.length)||(this.working=Df(this.work))}work(e){this.working=null;let t=Date.now();if(this.chunkEnd<t&&(this.chunkEnd<0||this.view.hasFocus)&&(this.chunkEnd=t+3e4,this.chunkBudget=3e3),this.chunkBudget<=0)return;let{state:n,viewport:{to:r}}=this.view,i=n.field(yf.state);if(i.tree==i.context.tree&&i.context.isDone(r+1e5))return;let a=Date.now()+Math.min(this.chunkBudget,100,e&&!Of?Math.max(25,e.timeRemaining()-5):1e9),o=i.context.treeLen<r&&n.doc.length>r+1e3,s=i.context.work(()=>Of&&Of()||Date.now()>a,r+(o?0:1e5));this.chunkBudget-=Date.now()-t,(s||this.chunkBudget<=0)&&(i.context.takeTree(),this.view.dispatch({effects:yf.setState.of(new Ef(i.context))})),this.chunkBudget>0&&(!s||o)&&this.scheduleWork(),this.checkAsyncSchedule(i.context)}checkAsyncSchedule(e){e.scheduleOn&&=(this.workScheduled++,e.scheduleOn.then(()=>this.scheduleWork()).catch(e=>Ma(this.view.state,e)).then(()=>this.workScheduled--),null)}destroy(){this.working&&this.working()}isWorking(){return!!(this.working||this.workScheduled>0)}},{eventHandlers:{focus(){this.scheduleWork()}}}),Af=k.define({combine(e){return e.length?e[0]:null},enables:e=>[yf.state,kf,W.contentAttributes.compute([e],t=>{let n=t.facet(e);return n&&n.name?{"data-language":n.name}:{}})]}),jf=class{constructor(e,t=[]){this.language=e,this.support=t,this.extension=[e,t]}},Mf=k.define(),Nf=k.define({combine:e=>{if(!e.length)return`  `;let t=e[0];if(!t||/\S/.test(t)||Array.from(t).some(e=>e!=t[0]))throw Error(`Invalid indent unit: `+JSON.stringify(e[0]));return t}});function Pf(e){let t=e.facet(Nf);return t.charCodeAt(0)==9?e.tabSize*t.length:t.length}function Ff(e,t){let n=``,r=e.tabSize,i=e.facet(Nf)[0];if(i==`	`){for(;t>=r;)n+=`	`,t-=r;i=` `}for(let e=0;e<t;e++)n+=i;return n}function If(e,t){e instanceof M&&(e=new Lf(e));for(let n of e.state.facet(Mf)){let r=n(e,t);if(r!==void 0)return r}let n=X(e.state);return n.length>=t?zf(e,n,t):null}var Lf=class{constructor(e,t={}){this.state=e,this.options=t,this.unit=Pf(e)}lineAt(e,t=1){let n=this.state.doc.lineAt(e),{simulateBreak:r,simulateDoubleBreak:i}=this.options;return r!=null&&r>=n.from&&r<=n.to?i&&r==e?{text:``,from:e}:(t<0?r<e:r<=e)?{text:n.text.slice(r-n.from),from:r}:{text:n.text.slice(0,r-n.from),from:n.from}:n}textAfterPos(e,t=1){if(this.options.simulateDoubleBreak&&e==this.options.simulateBreak)return``;let{text:n,from:r}=this.lineAt(e,t);return n.slice(e-r,Math.min(n.length,e+100-r))}column(e,t=1){let{text:n,from:r}=this.lineAt(e,t),i=this.countColumn(n,e-r),a=this.options.overrideIndentation?this.options.overrideIndentation(r):-1;return a>-1&&(i+=a-this.countColumn(n,n.search(/\S|$/))),i}countColumn(e,t=e.length){return Nr(e,this.state.tabSize,t)}lineIndent(e,t=1){let{text:n,from:r}=this.lineAt(e,t),i=this.options.overrideIndentation;if(i){let e=i(r);if(e>-1)return e}return this.countColumn(n,n.search(/\S|$/))}get simulatedBreak(){return this.options.simulateBreak||null}},Rf=new G;function zf(e,t,n){let r=t.resolveStack(n),i=t.resolveInner(n,-1).resolve(n,0).enterUnfinishedNodesBefore(n);if(i!=r.node){let e=[];for(let t=i;t&&!(t.from<r.node.from||t.to>r.node.to||t.from==r.node.from&&t.type==r.node.type);t=t.parent)e.push(t);for(let t=e.length-1;t>=0;t--)r={node:e[t],next:r}}return Bf(r,e,n)}function Bf(e,t,n){for(let r=e;r;r=r.next){let e=Hf(r.node);if(e)return e(Wf.create(t,n,r))}return 0}function Vf(e){return e.pos==e.options.simulateBreak&&e.options.simulateDoubleBreak}function Hf(e){let t=e.type.prop(Rf);if(t)return t;let n=e.firstChild,r;if(n&&(r=n.type.prop(G.closedBy))){let t=e.lastChild,n=t&&r.indexOf(t.name)>-1;return e=>Jf(e,!0,1,void 0,n&&!Vf(e)?t.from:void 0)}return e.parent==null?Uf:null}function Uf(){return 0}var Wf=class e extends Lf{constructor(e,t,n){super(e.state,e.options),this.base=e,this.pos=t,this.context=n}get node(){return this.context.node}static create(t,n,r){return new e(t,n,r)}get textAfter(){return this.textAfterPos(this.pos)}get baseIndent(){return this.baseIndentFor(this.node)}baseIndentFor(e){let t=this.state.doc.lineAt(e.from);for(;;){let n=e.resolve(t.from);for(;n.parent&&n.parent.from==n.from;)n=n.parent;if(Gf(n,e))break;t=this.state.doc.lineAt(n.from)}return this.lineIndent(t.from)}continue(){return Bf(this.context.next,this.base,this.pos)}};function Gf(e,t){for(let n=t;n;n=n.parent)if(e==n)return!0;return!1}function Kf(e){let t=e.node,n=t.childAfter(t.from),r=t.lastChild;if(!n)return null;let i=e.options.simulateBreak,a=e.state.doc.lineAt(n.from),o=i==null||i<=a.from?a.to:Math.min(a.to,i);for(let e=n.to;;){let i=t.childAfter(e);if(!i||i==r)return null;if(!i.type.isSkipped){if(i.from>=o)return null;let e=/^ */.exec(a.text.slice(n.to-a.from))[0].length;return{from:n.from,to:n.to+e}}e=i.to}}function qf({closing:e,align:t=!0,units:n=1}){return r=>Jf(r,t,n,e)}function Jf(e,t,n,r,i){let a=e.textAfter,o=a.match(/^\s*/)[0].length,s=r&&a.slice(o,o+r.length)==r||i==e.pos+o,c=t?Kf(e):null;return c?s?e.column(c.from):e.column(c.to):e.baseIndent+(s?0:e.unit*n)}var Yf=200;function Xf(){return M.transactionFilter.of(e=>{if(!e.docChanged||!e.isUserEvent(`input.type`)&&!e.isUserEvent(`input.complete`))return e;let t=e.startState.languageDataAt(`indentOnInput`,e.startState.selection.main.head);if(!t.length)return e;let n=e.newDoc,{head:r}=e.newSelection.main,i=n.lineAt(r);if(r>i.from+Yf)return e;let a=n.sliceString(i.from,r);if(!t.some(e=>e.test(a)))return e;let{state:o}=e,s=-1,c=[];for(let{head:e}of o.selection.ranges){let t=o.doc.lineAt(e);if(t.from==s)continue;s=t.from;let n=If(o,t.from);if(n==null)continue;let r=/^\s*/.exec(t.text)[0],i=Ff(o,n);r!=i&&c.push({from:t.from,to:t.from+r.length,insert:i})}return c.length?[e,{changes:c,sequential:!0}]:e})}var Zf=k.define(),Qf=new G;function $f(e){let t=e.firstChild,n=e.lastChild;return t&&t.to<n.from?{from:t.to,to:n.type.isError?e.to:n.from}:null}function ep(e,t,n){let r=X(e);if(r.length<n)return null;let i=r.resolveStack(n,1),a=null;for(let o=i;o;o=o.next){let i=o.node;if(i.to<=n||i.from>n)continue;if(a&&i.from<t)break;let s=i.type.prop(Qf);if(s&&(i.to<r.length-50||r.length==e.doc.length||!tp(i))){let r=s(i,e);r&&r.from<=n&&r.from>=t&&r.to>n&&(a=r)}}return a}function tp(e){let t=e.lastChild;return t&&t.to==e.to&&t.type.isError}function np(e,t,n){for(let r of e.facet(Zf)){let i=r(e,t,n);if(i)return i}return ep(e,t,n)}function rp(e,t){let n=t.mapPos(e.from,1),r=t.mapPos(e.to,-1);return n>=r?void 0:{from:n,to:r}}var ip=A.define({map:rp}),ap=A.define({map:rp});function op(e){let t=[];for(let{head:n}of e.state.selection.ranges)t.some(e=>e.from<=n&&e.to>=n)||t.push(e.lineBlockAt(n));return t}var sp=Pn.define({create(){return L.none},update(e,t){t.isUserEvent(`delete`)&&t.changes.iterChangedRanges((t,n)=>e=cp(e,t,n)),e=e.map(t.changes);let n=[];for(let r of t.effects)r.is(ip)&&!up(e,r.value.from,r.value.to)?n.push(r.value):r.is(ap)&&(e=e.update({filter:(e,t)=>r.value.from!=e||r.value.to!=t,filterFrom:r.value.from,filterTo:r.value.to}));if(n.length){let{preparePlaceholder:r}=t.state.facet(_p),i=n.map(e=>(r?L.replace({widget:new xp(r(t.state,e))}):bp).range(e.from,e.to));e=e.update({add:i})}return t.selection&&(e=cp(e,t.selection.main.head)),e},provide:e=>W.decorations.from(e),toJSON(e,t){let n=[];return e.between(0,t.doc.length,(e,t)=>{n.push(e,t)}),n},fromJSON(e){if(!Array.isArray(e)||e.length%2)throw RangeError(`Invalid JSON for fold state`);let t=[];for(let n=0;n<e.length;){let r=e[n++],i=e[n++];if(typeof r!=`number`||typeof i!=`number`)throw RangeError(`Invalid JSON for fold state`);t.push(bp.range(r,i))}return L.set(t,!0)}});function cp(e,t,n=t){let r=!1;return e.between(t,n,(e,i)=>{e<n&&i>t&&(r=!0)}),r?e.update({filterFrom:t,filterTo:n,filter:(e,r)=>e>=n||r<=t}):e}function lp(e,t,n){var r;let i=null;return(r=e.field(sp,!1))==null||r.between(t,n,(e,t)=>{(!i||i.from>e)&&(i={from:e,to:t})}),i}function up(e,t,n){let r=!1;return e.between(t,t,(e,i)=>{e==t&&i==n&&(r=!0)}),r}function dp(e,t){return e.field(sp,!1)?t:t.concat(A.appendConfig.of(vp()))}var fp=e=>{for(let t of op(e)){let n=np(e.state,t.from,t.to);if(n)return e.dispatch({effects:dp(e.state,[ip.of(n),mp(e,n)])}),!0}return!1},pp=e=>{if(!e.state.field(sp,!1))return!1;let t=[];for(let n of op(e)){let r=lp(e.state,n.from,n.to);r&&t.push(ap.of(r),mp(e,r,!1))}return t.length&&e.dispatch({effects:t}),t.length>0};function mp(e,t,n=!0){let r=e.state.doc.lineAt(t.from).number,i=e.state.doc.lineAt(t.to).number;return W.announce.of(`${e.state.phrase(n?`Folded lines`:`Unfolded lines`)} ${r} ${e.state.phrase(`to`)} ${i}.`)}var hp=[{key:`Ctrl-Shift-[`,mac:`Cmd-Alt-[`,run:fp},{key:`Ctrl-Shift-]`,mac:`Cmd-Alt-]`,run:pp},{key:`Ctrl-Alt-[`,run:e=>{let{state:t}=e,n=[];for(let r=0;r<t.doc.length;){let i=e.lineBlockAt(r),a=np(t,i.from,i.to);a&&n.push(ip.of(a)),r=(a?e.lineBlockAt(a.to):i).to+1}return n.length&&e.dispatch({effects:dp(e.state,n)}),!!n.length}},{key:`Ctrl-Alt-]`,run:e=>{let t=e.state.field(sp,!1);if(!t||!t.size)return!1;let n=[];return t.between(0,e.state.doc.length,(e,t)=>{n.push(ap.of({from:e,to:t}))}),e.dispatch({effects:n}),!0}}],gp={placeholderDOM:null,preparePlaceholder:null,placeholderText:`…`},_p=k.define({combine(e){return mr(e,gp)}});function vp(e){let t=[sp,Tp];return e&&t.push(_p.of(e)),t}function yp(e,t){let{state:n}=e,r=n.facet(_p),i=t=>{let n=e.lineBlockAt(e.posAtDOM(t.target)),r=lp(e.state,n.from,n.to);r&&e.dispatch({effects:ap.of(r)}),t.preventDefault()};if(r.placeholderDOM)return r.placeholderDOM(e,i,t);let a=document.createElement(`span`);return a.textContent=r.placeholderText,a.setAttribute(`aria-label`,n.phrase(`folded code`)),a.title=n.phrase(`unfold`),a.className=`cm-foldPlaceholder`,a.onclick=i,a}var bp=L.replace({widget:new class extends pi{toDOM(e){return yp(e,null)}}}),xp=class extends pi{constructor(e){super(),this.value=e}eq(e){return this.value==e.value}toDOM(e){return yp(e,this.value)}},Sp={openText:`⌄`,closedText:`›`,markerDOM:null,domEventHandlers:{},foldingChanged:()=>!1},Cp=class extends Lu{constructor(e,t){super(),this.config=e,this.open=t}eq(e){return this.config==e.config&&this.open==e.open}toDOM(e){if(this.config.markerDOM)return this.config.markerDOM(this.open);let t=document.createElement(`span`);return t.textContent=this.open?this.config.openText:this.config.closedText,t.title=e.state.phrase(this.open?`Fold line`:`Unfold line`),t}};function wp(e={}){let t={...Sp,...e},n=new Cp(t,!0),r=new Cp(t,!1),i=V.fromClass(class{constructor(e){this.from=e.viewport.from,this.markers=this.buildMarkers(e)}update(e){(e.docChanged||e.viewportChanged||e.startState.facet(Af)!=e.state.facet(Af)||e.startState.field(sp,!1)!=e.state.field(sp,!1)||X(e.startState)!=X(e.state)||t.foldingChanged(e))&&(this.markers=this.buildMarkers(e.view))}buildMarkers(e){let t=new Sr;for(let i of e.viewportLineBlocks){let a=lp(e.state,i.from,i.to)?r:np(e.state,i.from,i.to)?n:null;a&&t.add(i.from,i.from,a)}return t.finish()}}),{domEventHandlers:a}=t;return[i,Hu({class:`cm-foldGutter`,markers(e){return e.plugin(i)?.markers||N.empty},initialSpacer(){return new Cp(t,!1)},domEventHandlers:{...a,click:(e,t,n)=>{if(a.click&&a.click(e,t,n))return!0;let r=lp(e.state,t.from,t.to);if(r)return e.dispatch({effects:ap.of(r)}),!0;let i=np(e.state,t.from,t.to);return i?(e.dispatch({effects:ip.of(i)}),!0):!1}}}),vp()]}var Tp=W.baseTheme({".cm-foldPlaceholder":{backgroundColor:`#eee`,border:`1px solid #ddd`,color:`#888`,borderRadius:`.2em`,margin:`0 1px`,padding:`0 1px`,cursor:`pointer`},".cm-foldGutter span":{padding:`0 1px`,cursor:`pointer`}}),Ep=class e{constructor(e,t){this.specs=e;let n;function r(e){let t=zr.newName();return(n||=Object.create(null))[`.`+t]=e,t}let i=typeof t.all==`string`?t.all:t.all?r(t.all):void 0,a=t.scope;this.scope=a instanceof yf?e=>e.prop(gf)==a.data:a?e=>e==a:void 0,this.style=Xd(e.map(e=>({tag:e.tag,class:e.class||r(Object.assign({},e,{tag:null}))})),{all:i}).style,this.module=n?new zr(n):null,this.themeType=t.themeType}static define(t,n){return new e(t,n||{})}},Dp=k.define(),Op=k.define({combine(e){return e.length?[e[0]]:null}});function kp(e){let t=e.facet(Dp);return t.length?t:e.facet(Op)}function Ap(e,t){let n=[Mp],r;return e instanceof Ep&&(e.module&&n.push(W.styleModule.of(e.module)),r=e.themeType),t?.fallback?n.push(Op.of(e)):r?n.push(Dp.computeN([W.darkTheme],t=>t.facet(W.darkTheme)==(r==`dark`)?[e]:[])):n.push(Dp.of(e)),n}var jp=class{constructor(e){this.markCache=Object.create(null),this.tree=X(e.state),this.decorations=this.buildDeco(e,kp(e.state)),this.decoratedTo=e.viewport.to}update(e){let t=X(e.state),n=kp(e.state),r=n!=kp(e.startState),{viewport:i}=e.view,a=e.changes.mapPos(this.decoratedTo,1);t.length<i.to&&!r&&t.type==this.tree.type&&a>=i.to?(this.decorations=this.decorations.map(e.changes),this.decoratedTo=a):(t!=this.tree||e.viewportChanged||r)&&(this.tree=t,this.decorations=this.buildDeco(e.view,n),this.decoratedTo=i.to)}buildDeco(e,t){if(!t||!this.tree.length)return L.none;let n=new Sr;for(let{from:r,to:i}of e.visibleRanges)Qd(this.tree,t,(e,t,r)=>{n.add(e,t,this.markCache[r]||(this.markCache[r]=L.mark({class:r})))},r,i);return n.finish()}},Mp=Ln.high(V.fromClass(jp,{decorations:e=>e.decorations})),Np=Ep.define([{tag:Y.meta,color:`#404740`},{tag:Y.link,textDecoration:`underline`},{tag:Y.heading,textDecoration:`underline`,fontWeight:`bold`},{tag:Y.emphasis,fontStyle:`italic`},{tag:Y.strong,fontWeight:`bold`},{tag:Y.strikethrough,textDecoration:`line-through`},{tag:Y.keyword,color:`#708`},{tag:[Y.atom,Y.bool,Y.url,Y.contentSeparator,Y.labelName],color:`#219`},{tag:[Y.literal,Y.inserted],color:`#164`},{tag:[Y.string,Y.deleted],color:`#a11`},{tag:[Y.regexp,Y.escape,Y.special(Y.string)],color:`#e40`},{tag:Y.definition(Y.variableName),color:`#00f`},{tag:Y.local(Y.variableName),color:`#30a`},{tag:[Y.typeName,Y.namespace],color:`#085`},{tag:Y.className,color:`#167`},{tag:[Y.special(Y.variableName),Y.macroName],color:`#256`},{tag:Y.definition(Y.propertyName),color:`#00c`},{tag:Y.comment,color:`#940`},{tag:Y.invalid,color:`#f00`}]),Pp=W.baseTheme({"&.cm-focused .cm-matchingBracket":{backgroundColor:`#328c8252`},"&.cm-focused .cm-nonmatchingBracket":{backgroundColor:`#bb555544`}}),Fp=1e4,Ip=`()[]{}`,Lp=k.define({combine(e){return mr(e,{afterCursor:!0,brackets:Ip,maxScanDistance:Fp,renderMatch:Bp})}}),Rp=L.mark({class:`cm-matchingBracket`}),zp=L.mark({class:`cm-nonmatchingBracket`});function Bp(e){let t=[],n=e.matched?Rp:zp;return t.push(n.range(e.start.from,e.start.to)),e.end&&t.push(n.range(e.end.from,e.end.to)),t}function Vp(e){let t=[],n=e.facet(Lp);for(let r of e.selection.ranges){if(!r.empty)continue;let i=qp(e,r.head,-1,n)||r.head>0&&qp(e,r.head-1,1,n)||n.afterCursor&&(qp(e,r.head,1,n)||r.head<e.doc.length&&qp(e,r.head+1,-1,n));i&&(t=t.concat(n.renderMatch(i,e)))}return L.set(t,!0)}var Hp=[V.fromClass(class{constructor(e){this.paused=!1,this.decorations=Vp(e.state)}update(e){(e.docChanged||e.selectionSet||this.paused)&&(e.view.composing?(this.decorations=this.decorations.map(e.changes),this.paused=!0):(this.decorations=Vp(e.state),this.paused=!1))}},{decorations:e=>e.decorations}),Pp];function Up(e={}){return[Lp.of(e),Hp]}var Wp=new G;function Gp(e,t,n){let r=e.prop(t<0?G.openedBy:G.closedBy);if(r)return r;if(e.name.length==1){let r=n.indexOf(e.name);if(r>-1&&r%2==+(t<0))return[n[r+t]]}return null}function Kp(e){let t=e.type.prop(Wp);return t?t(e.node):e}function qp(e,t,n,r={}){let i=r.maxScanDistance||Fp,a=r.brackets||Ip,o=X(e),s=o.resolveInner(t,n);for(let r=s;r;r=r.parent){let i=Gp(r.type,n,a);if(i&&r.from<r.to){let o=Kp(r);if(o&&(n>0?t>=o.from&&t<o.to:t>o.from&&t<=o.to))return Jp(e,t,n,r,o,i,a)}}return Yp(e,t,n,o,s.type,i,a)}function Jp(e,t,n,r,i,a,o){let s=r.parent,c={from:i.from,to:i.to},l=0,u=s?.cursor();if(u&&(n<0?u.childBefore(r.from):u.childAfter(r.to)))do if(n<0?u.to<=r.from:u.from>=r.to){if(l==0&&a.indexOf(u.type.name)>-1&&u.from<u.to){let e=Kp(u);return{start:c,end:e?{from:e.from,to:e.to}:void 0,matched:!0}}if(Gp(u.type,n,o))l++;else if(Gp(u.type,-n,o)){if(l==0){let e=Kp(u);return{start:c,end:e&&e.from<e.to?{from:e.from,to:e.to}:void 0,matched:!1}}l--}}while(n<0?u.prevSibling():u.nextSibling());return{start:c,matched:!1}}function Yp(e,t,n,r,i,a,o){if(n<0?!t:t==e.doc.length)return null;let s=n<0?e.sliceDoc(t-1,t):e.sliceDoc(t,t+1),c=o.indexOf(s);if(c<0||c%2==0!=n>0)return null;let l={from:n<0?t-1:t,to:n>0?t+1:t},u=e.doc.iterRange(t,n>0?e.doc.length:0),d=0;for(let e=0;!u.next().done&&e<=a;){let a=u.value;n<0&&(e+=a.length);let s=t+e*n;for(let e=n>0?0:a.length-1,t=n>0?a.length:-1;e!=t;e+=n){let t=o.indexOf(a[e]);if(!(t<0||r.resolveInner(s+e,1).type!=i)){if(t%2==0==n>0)d++;else if(d==1)return{start:l,end:{from:s+e,to:s+e+1},matched:t>>1==c>>1};else d--}}n>0&&(e+=a.length)}return u.done?{start:l,matched:!1}:null}var Xp=Object.create(null),Zp=[md.none],Qp=[],$p=Object.create(null),em=Object.create(null);for(let[e,t]of[[`variable`,`variableName`],[`variable-2`,`variableName.special`],[`string-2`,`string.special`],[`def`,`variableName.definition`],[`tag`,`tagName`],[`attribute`,`attributeName`],[`type`,`typeName`],[`builtin`,`variableName.standard`],[`qualifier`,`modifier`],[`error`,`invalid`],[`header`,`heading`],[`property`,`propertyName`]])em[e]=nm(Xp,t);function tm(e,t){Qp.indexOf(e)>-1||(Qp.push(e),console.warn(t))}function nm(e,t){let n=[];for(let r of t.split(` `)){let t=[];for(let n of r.split(`.`)){let r=e[n]||Y[n];r?typeof r==`function`?t.length?t=t.map(r):tm(n,`Modifier ${n} used at start of tag`):t.length?tm(n,`Tag ${n} used as modifier`):t=Array.isArray(r)?r:[r]:tm(n,`Unknown highlighting tag ${n}`)}for(let e of t)n.push(e)}if(!n.length)return 0;let r=t.replace(/ /g,`_`),i=r+` `+n.map(e=>e.id),a=$p[i];if(a)return a.id;let o=$p[i]=md.define({id:Zp.length,name:r,props:[qd({[r]:n})]});return Zp.push(o),o.id}z.RTL,z.LTR;var rm=e=>{let{state:t}=e,n=t.doc.lineAt(t.selection.main.from),r=cm(e.state,n.from);return r.line?am(e):r.block?sm(e):!1};function im(e,t){return({state:n,dispatch:r})=>{if(n.readOnly)return!1;let i=e(t,n);return i?(r(n.update(i)),!0):!1}}var am=im(pm,0),om=im(fm,0),sm=im((e,t)=>fm(e,t,dm(t)),0);function cm(e,t){let n=e.languageDataAt(`commentTokens`,t,1);return n.length?n[0]:{}}var lm=50;function um(e,{open:t,close:n},r,i){let a=e.sliceDoc(r-lm,r),o=e.sliceDoc(i,i+lm),s=/\s*$/.exec(a)[0].length,c=/^\s*/.exec(o)[0].length,l=a.length-s;if(a.slice(l-t.length,l)==t&&o.slice(c,c+n.length)==n)return{open:{pos:r-s,margin:s&&1},close:{pos:i+c,margin:c&&1}};let u,d;i-r<=100?u=d=e.sliceDoc(r,i):(u=e.sliceDoc(r,r+lm),d=e.sliceDoc(i-lm,i));let f=/^\s*/.exec(u)[0].length,p=/\s*$/.exec(d)[0].length,m=d.length-p-n.length;return u.slice(f,f+t.length)==t&&d.slice(m,m+n.length)==n?{open:{pos:r+f+t.length,margin:+!!/\s/.test(u.charAt(f+t.length))},close:{pos:i-p-n.length,margin:+!!/\s/.test(d.charAt(m-1))}}:null}function dm(e){let t=[];for(let n of e.selection.ranges){let r=e.doc.lineAt(n.from),i=n.to<=r.to?r:e.doc.lineAt(n.to);i.from>r.from&&i.from==n.to&&(i=n.to==r.to+1?r:e.doc.lineAt(n.to-1));let a=t.length-1;a>=0&&t[a].to>r.from?t[a].to=i.to:t.push({from:r.from+/^\s*/.exec(r.text)[0].length,to:i.to})}return t}function fm(e,t,n=t.selection.ranges){let r=n.map(e=>cm(t,e.from).block);if(!r.every(e=>e))return null;let i=n.map((e,n)=>um(t,r[n],e.from,e.to));if(e!=2&&!i.every(e=>e))return{changes:t.changes(n.map((e,t)=>i[t]?[]:[{from:e.from,insert:r[t].open+` `},{from:e.to,insert:` `+r[t].close}]))};if(e!=1&&i.some(e=>e)){let e=[];for(let t=0,n;t<i.length;t++)if(n=i[t]){let i=r[t],{open:a,close:o}=n;e.push({from:a.pos-i.open.length,to:a.pos+a.margin},{from:o.pos-o.margin,to:o.pos+i.close.length})}return{changes:e}}return null}function pm(e,t,n=t.selection.ranges){let r=[],i=-1;ranges:for(let{from:e,to:a}of n){let n=r.length,o=1e9,s;for(let n=e;n<=a;){let c=t.doc.lineAt(n);if(s==null&&(s=cm(t,c.from).line,!s))continue ranges;if(c.from>i&&(e==a||a>c.from)){i=c.from;let e=/^\s*/.exec(c.text)[0].length,t=e==c.length,n=c.text.slice(e,e+s.length)==s?e:-1;e<c.text.length&&e<o&&(o=e),r.push({line:c,comment:n,token:s,indent:e,empty:t,single:!1})}n=c.to+1}if(o<1e9)for(let e=n;e<r.length;e++)r[e].indent<r[e].line.text.length&&(r[e].indent=o);r.length==n+1&&(r[n].single=!0)}if(e!=2&&r.some(e=>e.comment<0&&(!e.empty||e.single))){let e=[];for(let{line:t,token:n,indent:i,empty:a,single:o}of r)(o||!a)&&e.push({from:t.from+i,insert:n+` `});let n=t.changes(e);return{changes:n,selection:t.selection.map(n,1)}}if(e!=1&&r.some(e=>e.comment>=0)){let e=[];for(let{line:t,comment:n,token:i}of r)if(n>=0){let r=t.from+n,a=r+i.length;t.text[a-t.from]==` `&&a++,e.push({from:r,to:a})}return{changes:e}}return null}var mm=Qn.define(),hm=Qn.define(),gm=k.define(),_m=k.define({combine(e){return mr(e,{minDepth:100,newGroupDelay:500,joinToEvent:(e,t)=>t},{minDepth:Math.max,newGroupDelay:Math.min,joinToEvent:(e,t)=>(n,r)=>e(n,r)||t(n,r)})}}),vm=Pn.define({create(){return Lm.empty},update(e,t){let n=t.state.facet(_m),r=t.annotation(mm);if(r){let i=Tm.fromTransaction(t,r.selection),a=r.side,o=a==0?e.undone:e.done;return o=i?Em(o,o.length,n.minDepth,i):Mm(o,t.startState.selection),new Lm(a==0?r.rest:o,a==0?o:r.rest)}let i=t.annotation(hm);if((i==`full`||i==`before`)&&(e=e.isolate()),t.annotation(tr.addToHistory)===!1)return t.changes.empty?e:e.addMapping(t.changes.desc);let a=Tm.fromTransaction(t),o=t.annotation(tr.time),s=t.annotation(tr.userEvent);return a?e=e.addChanges(a,o,s,n,t):t.selection&&(e=e.addSelection(t.startState.selection,o,s,n.newGroupDelay)),(i==`full`||i==`after`)&&(e=e.isolate()),e},toJSON(e){return{done:e.done.map(e=>e.toJSON()),undone:e.undone.map(e=>e.toJSON())}},fromJSON(e){return new Lm(e.done.map(Tm.fromJSON),e.undone.map(Tm.fromJSON))}});function ym(e={}){return[vm,_m.of(e),W.domEventHandlers({beforeinput(e,t){let n=e.inputType==`historyUndo`?xm:e.inputType==`historyRedo`?Sm:null;return n?(e.preventDefault(),n(t)):!1}})]}function bm(e,t){return function({state:n,dispatch:r}){if(!t&&n.readOnly)return!1;let i=n.field(vm,!1);if(!i)return!1;let a=i.pop(e,n,t);return a?(r(a),!0):!1}}var xm=bm(0,!1),Sm=bm(1,!1),Cm=bm(0,!0),wm=bm(1,!0),Tm=class e{constructor(e,t,n,r,i){this.changes=e,this.effects=t,this.mapped=n,this.startSelection=r,this.selectionsAfter=i}setSelAfter(t){return new e(this.changes,this.effects,this.mapped,this.startSelection,t)}toJSON(){return{changes:this.changes?.toJSON(),mapped:this.mapped?.toJSON(),startSelection:this.startSelection?.toJSON(),selectionsAfter:this.selectionsAfter.map(e=>e.toJSON())}}static fromJSON(t){return new e(t.changes&&yn.fromJSON(t.changes),[],t.mapped&&vn.fromJSON(t.mapped),t.startSelection&&O.fromJSON(t.startSelection),t.selectionsAfter.map(O.fromJSON))}static fromTransaction(t,n){let r=Am;for(let e of t.startState.facet(gm)){let n=e(t);n.length&&(r=r.concat(n))}return!r.length&&t.changes.empty?null:new e(t.changes.invert(t.startState.doc),r,void 0,n||t.startState.selection,Am)}static selection(t){return new e(void 0,Am,void 0,void 0,t)}};function Em(e,t,n,r){let i=t+1>n+20?t-n-1:0,a=e.slice(i,t);return a.push(r),a}function Dm(e,t){let n=[],r=!1;return e.iterChangedRanges((e,t)=>n.push(e,t)),t.iterChangedRanges((e,t,i,a)=>{for(let e=0;e<n.length;){let t=n[e++],o=n[e++];a>=t&&i<=o&&(r=!0)}}),r}function Om(e,t){return e.ranges.length==t.ranges.length&&e.ranges.filter((e,n)=>e.empty!=t.ranges[n].empty).length===0}function km(e,t){return e.length?t.length?e.concat(t):e:t}var Am=[],jm=200;function Mm(e,t){if(e.length){let n=e[e.length-1],r=n.selectionsAfter.slice(Math.max(0,n.selectionsAfter.length-jm));return r.length&&r[r.length-1].eq(t)?e:(r.push(t),Em(e,e.length-1,1e9,n.setSelAfter(r)))}return[Tm.selection([t])]}function Nm(e){let t=e[e.length-1],n=e.slice();return n[e.length-1]=t.setSelAfter(t.selectionsAfter.slice(0,t.selectionsAfter.length-1)),n}function Pm(e,t){if(!e.length)return e;let n=e.length,r=Am;for(;n;){let i=Fm(e[n-1],t,r);if(i.changes&&!i.changes.empty||i.effects.length){let t=e.slice(0,n);return t[n-1]=i,t}t=i.mapped,n--,r=i.selectionsAfter}return r.length?[Tm.selection(r)]:Am}function Fm(e,t,n){let r=km(e.selectionsAfter.length?e.selectionsAfter.map(e=>e.map(t)):Am,n);if(!e.changes)return Tm.selection(r);let i=e.changes.map(t),a=t.mapDesc(e.changes,!0),o=e.mapped?e.mapped.composeDesc(a):a;return new Tm(i,A.mapEffects(e.effects,t),o,e.startSelection.map(a),r)}var Im=/^(input\.type|delete)($|\.)/,Lm=class e{constructor(e,t,n=0,r=void 0){this.done=e,this.undone=t,this.prevTime=n,this.prevUserEvent=r}isolate(){return this.prevTime?new e(this.done,this.undone):this}addChanges(t,n,r,i,a){let o=this.done,s=o[o.length-1];return o=s&&s.changes&&!s.changes.empty&&t.changes&&(!r||Im.test(r))&&(!s.selectionsAfter.length&&n-this.prevTime<i.newGroupDelay&&i.joinToEvent(a,Dm(s.changes,t.changes))||r==`input.type.compose`)?Em(o,o.length-1,i.minDepth,new Tm(t.changes.compose(s.changes),km(A.mapEffects(t.effects,s.changes),s.effects),s.mapped,s.startSelection,Am)):Em(o,o.length,i.minDepth,t),new e(o,Am,n,r)}addSelection(t,n,r,i){let a=this.done.length?this.done[this.done.length-1].selectionsAfter:Am;return a.length>0&&n-this.prevTime<i&&r==this.prevUserEvent&&r&&/^select($|\.)/.test(r)&&Om(a[a.length-1],t)?this:new e(Mm(this.done,t),this.undone,n,r)}addMapping(t){return new e(Pm(this.done,t),Pm(this.undone,t),this.prevTime,this.prevUserEvent)}pop(e,t,n){let r=e==0?this.done:this.undone;if(r.length==0)return null;let i=r[r.length-1],a=i.selectionsAfter[0]||(i.startSelection?i.startSelection.map(i.changes.invertedDesc,1):t.selection);if(n&&i.selectionsAfter.length)return t.update({selection:i.selectionsAfter[i.selectionsAfter.length-1],annotations:mm.of({side:e,rest:Nm(r),selection:a}),userEvent:e==0?`select.undo`:`select.redo`,scrollIntoView:!0});if(i.changes){let n=r.length==1?Am:r.slice(0,r.length-1);return i.mapped&&(n=Pm(n,i.mapped)),t.update({changes:i.changes,selection:i.startSelection,effects:i.effects,annotations:mm.of({side:e,rest:n,selection:a}),filter:!1,userEvent:e==0?`undo`:`redo`,scrollIntoView:!0})}return null}};Lm.empty=new Lm(Am,Am);var Rm=[{key:`Mod-z`,run:xm,preventDefault:!0},{key:`Mod-y`,mac:`Mod-Shift-z`,run:Sm,preventDefault:!0},{linux:`Ctrl-Shift-z`,run:Sm,preventDefault:!0},{key:`Mod-u`,run:Cm,preventDefault:!0},{key:`Alt-u`,mac:`Mod-Shift-u`,run:wm,preventDefault:!0}];function zm(e,t){return O.create(e.ranges.map(t),e.mainIndex)}function Bm(e,t){return e.update({selection:t,scrollIntoView:!0,userEvent:`select`})}function Vm({state:e,dispatch:t},n){let r=zm(e.selection,n);return!r.eq(e.selection,!0)&&(t(Bm(e,r)),!0)}function Hm(e,t){return O.cursor(t?e.to:e.from)}function Um(e,t){return Vm(e,n=>n.empty?e.moveByChar(n,t):Hm(n,t))}function Z(e){return e.textDirectionAt(e.state.selection.main.head)==z.LTR}var Wm=e=>Um(e,!Z(e)),Gm=e=>Um(e,Z(e));function Km(e,t){return Vm(e,n=>n.empty?e.moveByGroup(n,t):Hm(n,t))}var qm=e=>Km(e,!Z(e)),Jm=e=>Km(e,Z(e));typeof Intl<`u`&&Intl.Segmenter;function Ym(e,t,n){if(t.type.prop(n))return!0;let r=t.to-t.from;return r&&(r>2||/[^\s,.;:]/.test(e.sliceDoc(t.from,t.to)))||t.firstChild}function Xm(e,t,n){let r=X(e).resolveInner(t.head),i=n?G.closedBy:G.openedBy;for(let a=t.head;;){let t=n?r.childAfter(a):r.childBefore(a);if(!t)break;Ym(e,t,i)?r=t:a=n?t.to:t.from}let a=r.type.prop(i),o,s;return s=a&&(o=n?qp(e,r.from,1):qp(e,r.to,-1))&&o.matched?n?o.end.to:o.end.from:n?r.to:r.from,O.cursor(s,n?-1:1)}var Zm=e=>Vm(e,t=>Xm(e.state,t,!Z(e))),Qm=e=>Vm(e,t=>Xm(e.state,t,Z(e)));function $m(e,t){return Vm(e,n=>{if(!n.empty)return Hm(n,t);let r=e.moveVertically(n,t);return r.head==n.head?e.moveToLineBoundary(n,t):r})}var eh=e=>$m(e,!1),th=e=>$m(e,!0);function nh(e){let t=e.scrollDOM.clientHeight<e.scrollDOM.scrollHeight-2,n=0,r=0,i;if(t){for(let t of e.state.facet(W.scrollMargins)){let i=t(e);i?.top&&(n=Math.max(i?.top,n)),i?.bottom&&(r=Math.max(i?.bottom,r))}i=e.scrollDOM.clientHeight-n-r}else i=(e.dom.ownerDocument.defaultView||window).innerHeight;return{marginTop:n,marginBottom:r,selfScroll:t,height:Math.max(e.defaultLineHeight,i-5)}}function rh(e,t){let n=nh(e),{state:r}=e,i=zm(r.selection,r=>r.empty?e.moveVertically(r,t,n.height):Hm(r,t));if(i.eq(r.selection))return!1;let a;if(n.selfScroll){let t=e.coordsAtPos(r.selection.main.head),o=e.scrollDOM.getBoundingClientRect(),s=o.top+n.marginTop,c=o.bottom-n.marginBottom;t&&t.top>s&&t.bottom<c&&(a=W.scrollIntoView(i.main.head,{y:`start`,yMargin:t.top-s}))}return e.dispatch(Bm(r,i),{effects:a}),!0}var ih=e=>rh(e,!1),ah=e=>rh(e,!0);function oh(e,t,n){let r=e.lineBlockAt(t.head),i=e.moveToLineBoundary(t,n);if(i.head==t.head&&i.head!=(n?r.to:r.from)&&(i=e.moveToLineBoundary(t,n,!1)),!n&&i.head==r.from&&r.length){let n=/^\s*/.exec(e.state.sliceDoc(r.from,Math.min(r.from+100,r.to)))[0].length;n&&t.head!=r.from+n&&(i=O.cursor(r.from+n))}return i}var sh=e=>Vm(e,t=>oh(e,t,!0)),ch=e=>Vm(e,t=>oh(e,t,!1)),lh=e=>Vm(e,t=>oh(e,t,!Z(e))),uh=e=>Vm(e,t=>oh(e,t,Z(e))),dh=e=>Vm(e,t=>e.moveToLineBoundary(t,!1,!1)),fh=e=>Vm(e,t=>e.moveToLineBoundary(t,!0,!1));function ph(e,t,n){let r=!1,i=zm(e.selection,t=>{let i=qp(e,t.head,-1)||qp(e,t.head,1)||t.head>0&&qp(e,t.head-1,1)||t.head<e.doc.length&&qp(e,t.head+1,-1);if(!i||!i.end)return t;r=!0;let a=i.start.from==t.head?i.end.to:i.end.from;return n?O.range(t.anchor,a):O.cursor(a)});return r?(t(Bm(e,i)),!0):!1}var mh=({state:e,dispatch:t})=>ph(e,t,!1);function hh(e,t,n){let r=zm(e.state.selection,e=>{e.undirectional&&e.head>=e.anchor!=t&&(e=O.range(e.head,e.anchor));let r=n(e);return O.range(e.anchor,r.head,r.goalColumn,r.bidiLevel||void 0,r.assoc)});return!r.eq(e.state.selection)&&(e.dispatch(Bm(e.state,r)),!0)}function gh(e,t){return hh(e,t,n=>e.moveByChar(n,t))}var _h=e=>gh(e,!Z(e)),vh=e=>gh(e,Z(e));function yh(e,t){return hh(e,t,n=>e.moveByGroup(n,t))}var bh=e=>yh(e,!Z(e)),xh=e=>yh(e,Z(e)),Sh=e=>{let t=!Z(e);return hh(e,t,n=>Xm(e.state,n,t))},Ch=e=>{let t=Z(e);return hh(e,t,n=>Xm(e.state,n,t))};function wh(e,t){return hh(e,t,n=>e.moveVertically(n,t))}var Th=e=>wh(e,!1),Eh=e=>wh(e,!0);function Dh(e,t){return hh(e,t,n=>e.moveVertically(n,t,nh(e).height))}var Oh=e=>Dh(e,!1),kh=e=>Dh(e,!0),Ah=e=>hh(e,!0,t=>oh(e,t,!0)),jh=e=>hh(e,!1,t=>oh(e,t,!1)),Mh=e=>{let t=!Z(e);return hh(e,t,n=>oh(e,n,t))},Nh=e=>{let t=Z(e);return hh(e,t,n=>oh(e,n,t))},Ph=e=>hh(e,!1,t=>O.cursor(e.lineBlockAt(t.head).from)),Fh=e=>hh(e,!0,t=>O.cursor(e.lineBlockAt(t.head).to)),Ih=({state:e,dispatch:t})=>(t(Bm(e,{anchor:0})),!0),Lh=({state:e,dispatch:t})=>(t(Bm(e,{anchor:e.doc.length})),!0),Rh=({state:e,dispatch:t})=>(t(Bm(e,{anchor:e.selection.main.anchor,head:0})),!0),zh=({state:e,dispatch:t})=>(t(Bm(e,{anchor:e.selection.main.anchor,head:e.doc.length})),!0),Bh=({state:e,dispatch:t})=>(t(e.update({selection:{anchor:0,head:e.doc.length},userEvent:`select`})),!0),Vh=({state:e,dispatch:t})=>{let n=og(e).map(({from:t,to:n})=>O.undirectionalRange(t,Math.min(n+1,e.doc.length)));return t(e.update({selection:O.create(n),userEvent:`select`})),!0},Hh=({state:e,dispatch:t})=>{let n=zm(e.selection,t=>{let n=X(e),r=n.resolveStack(t.from,1);if(t.empty){let e=n.resolveStack(t.from,-1);e.node.from>=r.node.from&&e.node.to<=r.node.to&&(r=e)}for(let e=r;e;e=e.next){let{node:n}=e;if((n.from<t.from&&n.to>=t.to||n.to>t.to&&n.from<=t.from)&&e.next)return O.undirectionalRange(n.from,n.to)}return t});return!n.eq(e.selection)&&(t(Bm(e,n)),!0)};function Uh(e,t){let{state:n}=e,r=n.selection,i=n.selection.ranges.slice();for(let r of n.selection.ranges){let a=n.doc.lineAt(r.head);if(t?a.to<e.state.doc.length:a.from>0)for(let n=r;;){let r=e.moveVertically(n,t);if(r.head<a.from||r.head>a.to){i.some(e=>e.head==r.head)||i.push(r);break}if(r.head==n.head)break;n=r}}return i.length!=r.ranges.length&&(e.dispatch(Bm(n,O.create(i,i.length-1))),!0)}var Wh=e=>Uh(e,!1),Gh=e=>Uh(e,!0),Kh=({state:e,dispatch:t})=>{let n=e.selection,r=null;return n.ranges.length>1?r=O.create([n.main]):n.main.empty||(r=O.create([O.cursor(n.main.head)])),r?(t(Bm(e,r)),!0):!1};function qh(e,t){if(e.state.readOnly)return!1;let n=`delete.selection`,{state:r}=e,i=r.changeByRange(r=>{let{from:i,to:a}=r;if(i==a){let o=t(r);o<i?(n=`delete.backward`,o=Jh(e,o,!1)):o>i&&(n=`delete.forward`,o=Jh(e,o,!0)),i=Math.min(i,o),a=Math.max(a,o)}else i=Jh(e,i,!1),a=Jh(e,a,!0);return i==a?{range:r}:{changes:{from:i,to:a},range:O.cursor(i,i<r.head?-1:1)}});return!i.changes.empty&&(e.dispatch(r.update(i,{scrollIntoView:!0,userEvent:n,effects:n==`delete.selection`?W.announce.of(r.phrase(`Selection deleted`)):void 0})),!0)}function Jh(e,t,n){if(e instanceof W)for(let r of e.state.facet(W.atomicRanges).map(t=>t(e)))r.between(t,t,(e,r)=>{e<t&&r>t&&(t=n?r:e)});return t}var Yh=(e,t,n)=>qh(e,r=>{let i=r.from,{state:a}=e,o=a.doc.lineAt(i),s,c;if(n&&!t&&i>o.from&&i<o.from+200&&!/[^ \t]/.test(s=o.text.slice(0,i-o.from))){if(s[s.length-1]==`	`)return i-1;let e=Nr(s,a.tabSize)%Pf(a)||Pf(a);for(let t=0;t<e&&s[s.length-1-t]==` `;t++)i--;c=i}else c=T(o.text,i-o.from,t,t)+o.from,c==i&&o.number!=(t?a.doc.lines:1)?c+=t?1:-1:!t&&/[\ufe00-\ufe0f]/.test(o.text.slice(c-o.from,i-o.from))&&(c=T(o.text,c-o.from,!1,!1)+o.from);return c}),Xh=e=>Yh(e,!1,!0),Zh=e=>Yh(e,!0,!1),Qh=(e,t)=>qh(e,n=>{let r=n.head,{state:i}=e,a=i.doc.lineAt(r),o=i.charCategorizer(r);for(let e=null;;){if(r==(t?a.to:a.from)){r==n.head&&a.number!=(t?i.doc.lines:1)&&(r+=t?1:-1);break}let s=T(a.text,r-a.from,t)+a.from,c=a.text.slice(Math.min(r,s)-a.from,Math.max(r,s)-a.from),l=o(c);if(e!=null&&l!=e)break;(c!=` `||r!=n.head)&&(e=l),r=s}return r}),$h=e=>Qh(e,!1),eg=e=>Qh(e,!0),tg=e=>qh(e,t=>{let n=e.lineBlockAt(t.head).to;return t.head<n?n:Math.min(e.state.doc.length,t.head+1)}),ng=e=>qh(e,t=>{let n=e.moveToLineBoundary(t,!1).head;return t.head>n?n:Math.max(0,t.head-1)}),rg=e=>qh(e,t=>{let n=e.moveToLineBoundary(t,!0).head;return t.head<n?n:Math.min(e.state.doc.length,t.head+1)}),ig=({state:e,dispatch:t})=>{if(e.readOnly)return!1;let n=e.changeByRange(e=>({changes:{from:e.from,to:e.to,insert:w.of([``,``])},range:O.cursor(e.from)}));return t(e.update(n,{scrollIntoView:!0,userEvent:`input`})),!0},ag=({state:e,dispatch:t})=>{if(e.readOnly)return!1;let n=e.changeByRange(t=>{if(!t.empty||t.from==0||t.from==e.doc.length)return{range:t};let n=t.from,r=e.doc.lineAt(n),i=n==r.from?n-1:T(r.text,n-r.from,!1)+r.from,a=n==r.to?n+1:T(r.text,n-r.from,!0)+r.from;return{changes:{from:i,to:a,insert:e.doc.slice(n,a).append(e.doc.slice(i,n))},range:O.cursor(a)}});return!n.changes.empty&&(t(e.update(n,{scrollIntoView:!0,userEvent:`move.character`})),!0)};function og(e){let t=[],n=-1;for(let r of e.selection.ranges){let i=e.doc.lineAt(r.from),a=e.doc.lineAt(r.to);if(!r.empty&&r.to==a.from&&(a=e.doc.lineAt(r.to-1)),n>=i.number){let e=t[t.length-1];e.to=a.to,e.ranges.push(r)}else t.push({from:i.from,to:a.to,ranges:[r]});n=a.number+1}return t}function sg(e,t,n){if(e.readOnly)return!1;let r=[],i=[];for(let t of og(e)){if(n?t.to==e.doc.length:t.from==0)continue;let a=e.doc.lineAt(n?t.to+1:t.from-1),o=a.length+1;if(n){r.push({from:t.to,to:a.to},{from:t.from,insert:a.text+e.lineBreak});for(let n of t.ranges)i.push(O.range(Math.min(e.doc.length,n.anchor+o),Math.min(e.doc.length,n.head+o)))}else{r.push({from:a.from,to:t.from},{from:t.to,insert:e.lineBreak+a.text});for(let e of t.ranges)i.push(O.range(e.anchor-o,e.head-o))}}return r.length?(t(e.update({changes:r,scrollIntoView:!0,selection:O.create(i,e.selection.mainIndex),userEvent:`move.line`})),!0):!1}var cg=({state:e,dispatch:t})=>sg(e,t,!1),lg=({state:e,dispatch:t})=>sg(e,t,!0);function ug(e,t,n){if(e.readOnly)return!1;let r=[];for(let t of og(e))n?r.push({from:t.from,insert:e.doc.slice(t.from,t.to)+e.lineBreak}):r.push({from:t.to,insert:e.lineBreak+e.doc.slice(t.from,t.to)});let i=e.changes(r);return t(e.update({changes:i,selection:e.selection.map(i,n?1:-1),scrollIntoView:!0,userEvent:`input.copyline`})),!0}var dg=({state:e,dispatch:t})=>ug(e,t,!1),fg=({state:e,dispatch:t})=>ug(e,t,!0),pg=e=>{if(e.state.readOnly)return!1;let{state:t}=e,n=t.changes(og(t).map(({from:e,to:n})=>(e>0?e--:n<t.doc.length&&n++,{from:e,to:n}))),r=zm(t.selection,t=>{let n;if(e.lineWrapping){let r=e.lineBlockAt(t.head),i=e.coordsAtPos(t.head,t.assoc||1);i&&(n=r.bottom+e.documentTop-i.bottom+e.defaultLineHeight/2)}return e.moveVertically(t,!0,n)}).map(n);return e.dispatch({changes:n,selection:r,scrollIntoView:!0,userEvent:`delete.line`}),!0};function mg(e,t){if(/\(\)|\[\]|\{\}/.test(e.sliceDoc(t-1,t+1)))return{from:t,to:t};let n=X(e).resolveInner(t),r=n.childBefore(t),i=n.childAfter(t),a;return r&&i&&r.to<=t&&i.from>=t&&(a=r.type.prop(G.closedBy))&&a.indexOf(i.name)>-1&&e.doc.lineAt(r.to).from==e.doc.lineAt(i.from).from&&!/\S/.test(e.sliceDoc(r.to,i.from))?{from:r.to,to:i.from}:null}var hg=_g(!1),gg=_g(!0);function _g(e){return({state:t,dispatch:n})=>{if(t.readOnly)return!1;let r=t.changeByRange(n=>{let{from:r,to:i}=n,a=t.doc.lineAt(r),o=!e&&r==i&&mg(t,r);e&&(r=i=(i<=a.to?a:t.doc.lineAt(i)).to);let s=new Lf(t,{simulateBreak:r,simulateDoubleBreak:!!o}),c=If(s,r);for(c??=Nr(/^\s*/.exec(t.doc.lineAt(r).text)[0],t.tabSize);i<a.to&&/\s/.test(a.text[i-a.from]);)i++;o?{from:r,to:i}=o:r>a.from&&r<a.from+100&&!/\S/.test(a.text.slice(0,r))&&(r=a.from);let l=[``,Ff(t,c)];return o&&l.push(Ff(t,s.lineIndent(a.from,-1))),{changes:{from:r,to:i,insert:w.of(l)},range:O.cursor(r+1+l[1].length)}});return n(t.update(r,{scrollIntoView:!0,userEvent:`input`})),!0}}function vg(e,t){let n=-1;return e.changeByRange(r=>{let i=[];for(let a=r.from;a<=r.to;){let o=e.doc.lineAt(a);o.number>n&&(r.empty||r.to>o.from)&&(t(o,i,r),n=o.number),a=o.to+1}let a=e.changes(i);return{changes:i,range:O.range(a.mapPos(r.anchor,1),a.mapPos(r.head,1))}})}var yg=({state:e,dispatch:t})=>{if(e.readOnly)return!1;let n=Object.create(null),r=new Lf(e,{overrideIndentation:e=>n[e]??-1}),i=vg(e,(t,i,a)=>{let o=If(r,t.from);if(o==null)return;/\S/.test(t.text)||(o=0);let s=/^\s*/.exec(t.text)[0],c=Ff(e,o);(s!=c||a.from<t.from+s.length)&&(n[t.from]=o,i.push({from:t.from,to:t.from+s.length,insert:c}))});return i.changes.empty||t(e.update(i,{userEvent:`indent`})),!0},bg=({state:e,dispatch:t})=>!e.readOnly&&(t(e.update(vg(e,(t,n)=>{n.push({from:t.from,insert:e.facet(Nf)})}),{userEvent:`input.indent`})),!0),xg=({state:e,dispatch:t})=>!e.readOnly&&(t(e.update(vg(e,(t,n)=>{let r=/^\s*/.exec(t.text)[0];if(!r)return;let i=Nr(r,e.tabSize),a=0,o=Ff(e,Math.max(0,i-Pf(e)));for(;a<r.length&&a<o.length&&r.charCodeAt(a)==o.charCodeAt(a);)a++;n.push({from:t.from+a,to:t.from+r.length,insert:o.slice(a)})}),{userEvent:`delete.dedent`})),!0),Sg=e=>(e.setTabFocusMode(),!0),Cg=[{key:`Ctrl-b`,run:Wm,shift:_h,preventDefault:!0},{key:`Ctrl-f`,run:Gm,shift:vh},{key:`Ctrl-p`,run:eh,shift:Th},{key:`Ctrl-n`,run:th,shift:Eh},{key:`Ctrl-a`,run:dh,shift:Ph},{key:`Ctrl-e`,run:fh,shift:Fh},{key:`Ctrl-d`,run:Zh},{key:`Ctrl-h`,run:Xh},{key:`Ctrl-k`,run:tg},{key:`Ctrl-Alt-h`,run:$h},{key:`Ctrl-o`,run:ig},{key:`Ctrl-t`,run:ag},{key:`Ctrl-v`,run:ah}],wg=[{key:`ArrowLeft`,run:Wm,shift:_h,preventDefault:!0},{key:`Mod-ArrowLeft`,mac:`Alt-ArrowLeft`,run:qm,shift:bh,preventDefault:!0},{mac:`Cmd-ArrowLeft`,run:lh,shift:Mh,preventDefault:!0},{key:`ArrowRight`,run:Gm,shift:vh,preventDefault:!0},{key:`Mod-ArrowRight`,mac:`Alt-ArrowRight`,run:Jm,shift:xh,preventDefault:!0},{mac:`Cmd-ArrowRight`,run:uh,shift:Nh,preventDefault:!0},{key:`ArrowUp`,run:eh,shift:Th,preventDefault:!0},{mac:`Cmd-ArrowUp`,run:Ih,shift:Rh},{mac:`Ctrl-ArrowUp`,run:ih,shift:Oh},{key:`ArrowDown`,run:th,shift:Eh,preventDefault:!0},{mac:`Cmd-ArrowDown`,run:Lh,shift:zh},{mac:`Ctrl-ArrowDown`,run:ah,shift:kh},{key:`PageUp`,run:ih,shift:Oh},{key:`PageDown`,run:ah,shift:kh},{key:`Home`,run:ch,shift:jh,preventDefault:!0},{key:`Mod-Home`,run:Ih,shift:Rh},{key:`End`,run:sh,shift:Ah,preventDefault:!0},{key:`Mod-End`,run:Lh,shift:zh},{key:`Enter`,run:hg,shift:hg},{key:`Mod-a`,run:Bh},{key:`Backspace`,run:Xh,shift:Xh,preventDefault:!0},{key:`Delete`,run:Zh,preventDefault:!0},{key:`Mod-Backspace`,mac:`Alt-Backspace`,run:$h,preventDefault:!0},{key:`Mod-Delete`,mac:`Alt-Delete`,run:eg,preventDefault:!0},{mac:`Mod-Backspace`,run:ng,preventDefault:!0},{mac:`Mod-Delete`,run:rg,preventDefault:!0}].concat(Cg.map(e=>({mac:e.key,run:e.run,shift:e.shift}))),Tg=[{key:`Alt-ArrowLeft`,mac:`Ctrl-ArrowLeft`,run:Zm,shift:Sh},{key:`Alt-ArrowRight`,mac:`Ctrl-ArrowRight`,run:Qm,shift:Ch},{key:`Alt-ArrowUp`,run:cg},{key:`Shift-Alt-ArrowUp`,run:dg},{key:`Alt-ArrowDown`,run:lg},{key:`Shift-Alt-ArrowDown`,run:fg},{key:`Mod-Alt-ArrowUp`,run:Wh},{key:`Mod-Alt-ArrowDown`,run:Gh},{key:`Escape`,run:Kh},{key:`Mod-Enter`,run:gg},{key:`Alt-l`,mac:`Ctrl-l`,run:Vh},{key:`Mod-i`,run:Hh,preventDefault:!0},{key:`Mod-[`,run:xg},{key:`Mod-]`,run:bg},{key:`Mod-Alt-\\`,run:yg},{key:`Shift-Mod-k`,run:pg},{key:`Shift-Mod-\\`,run:mh},{key:`Mod-/`,run:rm},{key:`Alt-A`,mac:`Ctrl-A`,run:om},{key:`Ctrl-m`,mac:`Shift-Alt-m`,run:Sg}].concat(wg),Eg={key:`Tab`,run:bg,shift:xg},Dg=typeof String.prototype.normalize==`function`?e=>e.normalize(`NFKD`):e=>e,Og=class{constructor(e,t,n=0,r=e.length,i,a){this.test=a,this.value={from:0,to:0,precise:!1},this.done=!1,this.matches=[],this.buffer=``,this.bufferPos=0,this.iter=e.iterRange(n,r),this.bufferStart=n,this.normalize=i?e=>i(Dg(e)):Dg,this.query=this.normalize(t)}peek(){if(this.bufferPos==this.buffer.length){if(this.bufferStart+=this.buffer.length,this.iter.next(),this.iter.done)return-1;this.bufferPos=0,this.buffer=this.iter.value}return mn(this.buffer,this.bufferPos)}next(){for(;this.matches.length;)this.matches.pop();return this.nextOverlapping()}nextOverlapping(){for(;;){let e=this.peek();if(e<0)return this.done=!0,this;let t=hn(e),n=this.bufferStart+this.bufferPos;this.bufferPos+=gn(e);let r=this.normalize(t);if(r.length)for(let e=0,i=n,a=!0;;e++){let n=r.charCodeAt(e),o=this.match(n,i,a,this.bufferPos+this.bufferStart,e==r.length-1);if(o)return this.value=o,this;if(e==r.length-1)break;a&&e<t.length&&t.charCodeAt(e)==n?i++:a=!1}}}match(e,t,n,r,i){let a=null;for(let t=0;t<this.matches.length;){let n=this.matches[t],o=!1;this.query.charCodeAt(n.index)==e&&(n.index==this.query.length-1?a={from:n.from,to:r,precise:i&&n.precise}:(n.index++,o=!0)),o?t++:this.matches.splice(t,1)}return this.query.charCodeAt(0)==e&&(this.query.length==1?a={from:t,to:r,precise:n&&i}:this.matches.push({from:t,index:1,precise:n})),a&&this.test&&!this.test(a.from,a.to,this.buffer,this.bufferStart)&&(a=null),a}};typeof Symbol<`u`&&(Og.prototype[Symbol.iterator]=function(){return this});var kg={from:-1,to:-1,match:/.*/.exec(``),precise:!0},Ag=`gm`+(/x/.unicode==null?``:`u`),jg=class{constructor(e,t,n,r=0,i=e.length){if(this.text=e,this.to=i,this.curLine=``,this.done=!1,this.value=kg,/\\[sWDnr]|\n|\r|\[\^/.test(t))return new Pg(e,t,n,r,i);this.re=new RegExp(t,Ag+(n?.ignoreCase?`i`:``)),this.test=n?.test,this.iter=e.iter();let a=e.lineAt(r);this.curLineStart=a.from,this.matchPos=Ig(e,r),this.getLine(this.curLineStart)}getLine(e){this.iter.next(e),this.iter.lineBreak?this.curLine=``:(this.curLine=this.iter.value,this.curLineStart+this.curLine.length>this.to&&(this.curLine=this.curLine.slice(0,this.to-this.curLineStart)),this.iter.next())}nextLine(){this.curLineStart=this.curLineStart+this.curLine.length+1,this.curLineStart>this.to?this.curLine=``:this.getLine(0)}next(){for(let e=this.matchPos-this.curLineStart;;){this.re.lastIndex=e;let t=this.matchPos<=this.to&&this.re.exec(this.curLine);if(t){let n=this.curLineStart+t.index,r=n+t[0].length;if(this.matchPos=Ig(this.text,r+ +(n==r)),n==this.curLineStart+this.curLine.length&&this.nextLine(),(n<r||n>this.value.to)&&(!this.test||this.test(n,r,t)))return this.value={from:n,to:r,precise:!0,match:t},this;e=this.matchPos-this.curLineStart}else if(this.curLineStart+this.curLine.length<this.to)this.nextLine(),e=0;else return this.done=!0,this}}},Mg=new WeakMap,Ng=class e{constructor(e,t){this.from=e,this.text=t}get to(){return this.from+this.text.length}static get(t,n,r){let i=Mg.get(t);if(!i||i.from>=r||i.to<=n){let i=new e(n,t.sliceString(n,r));return Mg.set(t,i),i}if(i.from==n&&i.to==r)return i;let{text:a,from:o}=i;return o>n&&(a=t.sliceString(n,o)+a,o=n),i.to<r&&(a+=t.sliceString(i.to,r)),Mg.set(t,new e(o,a)),new e(n,a.slice(n-o,r-o))}},Pg=class{constructor(e,t,n,r,i){this.text=e,this.to=i,this.done=!1,this.value=kg,this.matchPos=Ig(e,r),this.re=new RegExp(t,Ag+(n?.ignoreCase?`i`:``)),this.test=n?.test,this.flat=Ng.get(e,r,this.chunkEnd(r+5e3))}chunkEnd(e){return e>=this.to?this.to:this.text.lineAt(e).to}next(){for(;;){let e=this.re.lastIndex=this.matchPos-this.flat.from,t=this.re.exec(this.flat.text);if(t&&!t[0]&&t.index==e&&(this.re.lastIndex=e+1,t=this.re.exec(this.flat.text)),t){let e=this.flat.from+t.index,n=e+t[0].length;if((this.flat.to>=this.to||t.index+t[0].length<=this.flat.text.length-10)&&(!this.test||this.test(e,n,t)))return this.value={from:e,to:n,precise:!0,match:t},this.matchPos=Ig(this.text,n+ +(e==n)),this}if(this.flat.to==this.to)return this.done=!0,this;this.flat=Ng.get(this.text,this.flat.from,this.chunkEnd(this.flat.from+this.flat.text.length*2))}}};typeof Symbol<`u`&&(jg.prototype[Symbol.iterator]=Pg.prototype[Symbol.iterator]=function(){return this});function Fg(e){try{return new RegExp(e,Ag),!0}catch{return!1}}function Ig(e,t){if(t>=e.length)return t;let n=e.lineAt(t),r;for(;t<n.to&&(r=n.text.charCodeAt(t-n.from))>=56320&&r<57344;)t++;return t}var Lg=e=>{let t=Mu(e,`cm-goto-line`);if(t){let e=t.dom.querySelector(`input[type=text]`);return e&&e.select(),!0}let{state:n}=e,r=String(n.doc.lineAt(e.state.selection.main.head).number),{close:i,result:a}=ju(e,{class:`cm-goto-line`,label:n.phrase(`Go to line`),input:{type:`text`,name:`line`,value:r},focus:!0,submitLabel:n.phrase(`go`)});return a.then(t=>{let r=t&&/^([+-])?(\d+)?(:\d+)?(%)?$/.exec(t.elements.line.value);if(!r){e.dispatch({effects:i});return}let a=n.doc.lineAt(n.selection.main.head),[,o,s,c,l]=r,u=c?+c.slice(1):0,d=s?+s:a.number;if(s&&l){let e=d/100;o&&(e=e*(o==`-`?-1:1)+a.number/n.doc.lines),d=Math.round(n.doc.lines*e)}else s&&o&&(d=d*(o==`-`?-1:1)+a.number);let f=n.doc.line(Math.max(1,Math.min(n.doc.lines,d))),p=O.cursor(f.from+Math.max(0,Math.min(u,f.length)));e.dispatch({effects:[i,W.scrollIntoView(p.from,{y:`center`})],selection:p})}),!0},Rg={highlightWordAroundCursor:!1,minSelectionLength:1,maxMatches:100,wholeWords:!1},zg=k.define({combine(e){return mr(e,Rg,{highlightWordAroundCursor:(e,t)=>e||t,minSelectionLength:Math.min,maxMatches:Math.min})}});function Bg(e){let t=[Kg,Gg];return e&&t.push(zg.of(e)),t}var Vg=L.mark({class:`cm-selectionMatch`}),Hg=L.mark({class:`cm-selectionMatch cm-selectionMatch-main`});function Ug(e,t,n,r){return(n==0||e(t.sliceDoc(n-1,n))!=j.Word)&&(r==t.doc.length||e(t.sliceDoc(r,r+1))!=j.Word)}function Wg(e,t,n,r){return e(t.sliceDoc(n,n+1))==j.Word&&e(t.sliceDoc(r-1,r))==j.Word}var Gg=V.fromClass(class{constructor(e){this.decorations=this.getDeco(e)}update(e){(e.selectionSet||e.docChanged||e.viewportChanged)&&(this.decorations=this.getDeco(e.view))}getDeco(e){let t=e.state.facet(zg),{state:n}=e,r=n.selection;if(r.ranges.length>1)return L.none;let i=r.main,a,o=null;if(i.empty){if(!t.highlightWordAroundCursor)return L.none;let e=n.wordAt(i.head);if(!e)return L.none;o=n.charCategorizer(i.head),a=n.sliceDoc(e.from,e.to)}else{let e=i.to-i.from;if(e<t.minSelectionLength||e>200)return L.none;if(t.wholeWords){if(a=n.sliceDoc(i.from,i.to),o=n.charCategorizer(i.head),!(Ug(o,n,i.from,i.to)&&Wg(o,n,i.from,i.to)))return L.none}else if(a=n.sliceDoc(i.from,i.to),!a)return L.none}let s=[];for(let r of e.visibleRanges){let e=new Og(n.doc,a,r.from,r.to);for(;!e.next().done;){let{from:r,to:a}=e.value;if((!o||Ug(o,n,r,a))&&(i.empty&&r<=i.from&&a>=i.to?s.push(Hg.range(r,a)):(r>=i.to||a<=i.from)&&s.push(Vg.range(r,a)),s.length>t.maxMatches))return L.none}}return L.set(s)}},{decorations:e=>e.decorations}),Kg=W.baseTheme({".cm-selectionMatch":{backgroundColor:`#99ff7780`},".cm-searchMatch .cm-selectionMatch":{backgroundColor:`transparent`}}),qg=({state:e,dispatch:t})=>{let{selection:n}=e,r=O.create(n.ranges.map(t=>e.wordAt(t.head)||O.cursor(t.head)),n.mainIndex);return!r.eq(n)&&(t(e.update({selection:r})),!0)};function Jg(e,t){let{main:n,ranges:r}=e.selection,i=e.wordAt(n.head),a=i&&i.from==n.from&&i.to==n.to;for(let n=!1,i=new Og(e.doc,t,r[r.length-1].to);;)if(i.next(),i.done){if(n)return null;i=new Og(e.doc,t,0,Math.max(0,r[r.length-1].from-1)),n=!0}else{if(n&&r.some(e=>e.from==i.value.from))continue;if(a){let t=e.wordAt(i.value.from);if(!t||t.from!=i.value.from||t.to!=i.value.to)continue}return i.value}}var Yg=({state:e,dispatch:t})=>{let{ranges:n}=e.selection;if(n.some(e=>e.from===e.to))return qg({state:e,dispatch:t});let r=e.sliceDoc(n[0].from,n[0].to);if(e.selection.ranges.some(t=>e.sliceDoc(t.from,t.to)!=r))return!1;let i=Jg(e,r);return i?(t(e.update({selection:e.selection.addRange(O.range(i.from,i.to),!1),effects:W.scrollIntoView(i.to)})),!0):!1},Xg=k.define({combine(e){return mr(e,{top:!1,caseSensitive:!1,literal:!1,regexp:!1,wholeWord:!1,createPanel:e=>new A_(e),scrollToMatch:e=>W.scrollIntoView(e)})}}),Zg=class{constructor(e){this.search=e.search,this.caseSensitive=!!e.caseSensitive,this.literal=!!e.literal,this.regexp=!!e.regexp,this.replace=e.replace||``,this.valid=!!this.search&&(!this.regexp||Fg(this.search)),this.unquoted=this.unquote(this.search),this.wholeWord=!!e.wholeWord,this.test=e.test}unquote(e){return this.literal?e:e.replace(/\\([nrt\\])/g,(e,t)=>t==`n`?`
`:t==`r`?`\r`:t==`t`?`	`:`\\`)}eq(e){return this.search==e.search&&this.replace==e.replace&&this.caseSensitive==e.caseSensitive&&this.regexp==e.regexp&&this.wholeWord==e.wholeWord&&this.test==e.test}create(){return this.regexp?new c_(this):new n_(this)}getCursor(e,t=0,n){let r=e.doc?e:M.create({doc:e});return n??=r.doc.length,this.regexp?i_(this,r,t,n):e_(this,r,t,n)}},Qg=class{constructor(e){this.spec=e}};function $g(e,t,n){return(r,i,a,o)=>n&&!n(r,i,a,o)?!1:e(r>=o&&i<=o+a.length?a.slice(r-o,i-o):t.doc.sliceString(r,i),t,r,i)}function e_(e,t,n,r){let i;return e.wholeWord&&(i=t_(t.doc,t.charCategorizer(t.selection.main.head))),e.test&&(i=$g(e.test,t,i)),new Og(t.doc,e.unquoted,n,r,e.caseSensitive?void 0:e=>e.toLowerCase(),i)}function t_(e,t){return(n,r,i,a)=>((a>n||a+i.length<r)&&(a=Math.max(0,n-2),i=e.sliceString(a,Math.min(e.length,r+2))),(t(a_(i,n-a))!=j.Word||t(o_(i,n-a))!=j.Word)&&(t(o_(i,r-a))!=j.Word||t(a_(i,r-a))!=j.Word))}var n_=class extends Qg{constructor(e){super(e)}nextMatch(e,t,n){let r=e_(this.spec,e,n,e.doc.length).nextOverlapping();if(r.done){let n=Math.min(e.doc.length,t+this.spec.unquoted.length);r=e_(this.spec,e,0,n).nextOverlapping()}return r.done||r.value.from==t&&r.value.to==n?null:r.value}prevMatchInRange(e,t,n){for(let r=n;;){let n=Math.max(t,r-1e4-this.spec.unquoted.length),i=e_(this.spec,e,n,r),a=null;for(;!i.nextOverlapping().done;)a=i.value;if(a)return a;if(n==t)return null;r-=1e4}}prevMatch(e,t,n){let r=this.prevMatchInRange(e,0,t);return r||=this.prevMatchInRange(e,Math.max(0,n-this.spec.unquoted.length),e.doc.length),r&&(r.from!=t||r.to!=n)?r:null}getReplacement(e){return this.spec.unquote(this.spec.replace)}matchAll(e,t){let n=e_(this.spec,e,0,e.doc.length),r=[];for(;!n.next().done;){if(r.length>=t)return null;r.push(n.value)}return r}highlight(e,t,n,r){let i=e_(this.spec,e,Math.max(0,t-this.spec.unquoted.length),Math.min(n+this.spec.unquoted.length,e.doc.length));for(;!i.next().done;)r(i.value.from,i.value.to)}};function r_(e,t,n){return(r,i,a)=>(!n||n(r,i,a))&&e(a[0],t,r,i)}function i_(e,t,n,r){let i;return e.wholeWord&&(i=s_(t.charCategorizer(t.selection.main.head))),e.test&&(i=r_(e.test,t,i)),new jg(t.doc,e.search,{ignoreCase:!e.caseSensitive,test:i},n,r)}function a_(e,t){return e.slice(T(e,t,!1),t)}function o_(e,t){return e.slice(t,T(e,t))}function s_(e){return(t,n,r)=>!r[0].length||(e(a_(r.input,r.index))!=j.Word||e(o_(r.input,r.index))!=j.Word)&&(e(o_(r.input,r.index+r[0].length))!=j.Word||e(a_(r.input,r.index+r[0].length))!=j.Word)}var c_=class extends Qg{nextMatch(e,t,n){let r=i_(this.spec,e,n,e.doc.length).next();return r.done&&(r=i_(this.spec,e,0,t).next()),r.done?null:r.value}prevMatchInRange(e,t,n){for(let r=1;;r++){let i=Math.max(t,n-r*1e4),a=i_(this.spec,e,i,n),o=null;for(;!a.next().done;)o=a.value;if(o&&(i==t||o.from>i+10))return o;if(i==t)return null}}prevMatch(e,t,n){return this.prevMatchInRange(e,0,t)||this.prevMatchInRange(e,n,e.doc.length)}getReplacement(e){return this.spec.unquote(this.spec.replace).replace(/\$([$&]|\d+)/g,(t,n)=>{if(n==`&`)return e.match[0];if(n==`$`)return`$`;for(let t=n.length;t>0;t--){let r=+n.slice(0,t);if(r>0&&r<e.match.length)return e.match[r]+n.slice(t)}return t})}matchAll(e,t){let n=i_(this.spec,e,0,e.doc.length),r=[];for(;!n.next().done;){if(r.length>=t)return null;r.push(n.value)}return r}highlight(e,t,n,r){let i=i_(this.spec,e,Math.max(0,t-250),Math.min(n+250,e.doc.length));for(;!i.next().done;)r(i.value.from,i.value.to)}},l_=A.define(),u_=A.define(),d_=Pn.define({create(e){return new f_(w_(e).create(),null)},update(e,t){for(let n of t.effects)n.is(l_)?e=new f_(n.value.create(),e.panel):n.is(u_)&&(e=new f_(e.query,n.value?C_:null));return e},provide:e=>Au.from(e,e=>e.panel)}),f_=class{constructor(e,t){this.query=e,this.panel=t}},p_=L.mark({class:`cm-searchMatch`}),m_=L.mark({class:`cm-searchMatch cm-searchMatch-selected`}),h_=V.fromClass(class{constructor(e){this.view=e,this.decorations=this.highlight(e.state.field(d_))}update(e){let t=e.state.field(d_);(t!=e.startState.field(d_)||e.docChanged||e.selectionSet||e.viewportChanged)&&(this.decorations=this.highlight(t))}highlight({query:e,panel:t}){if(!t||!e.spec.valid)return L.none;let{view:n}=this,r=new Sr;for(let t=0,i=n.visibleRanges,a=i.length;t<a;t++){let{from:o,to:s}=i[t];for(;t<a-1&&s>i[t+1].from-500;)s=i[++t].to;e.highlight(n.state,o,s,(e,t)=>{let i=n.state.selection.ranges.some(n=>n.from==e&&n.to==t);r.add(e,t,i?m_:p_)})}return r.finish()}},{decorations:e=>e.decorations});function g_(e){return t=>{let n=t.state.field(d_,!1);return n&&n.query.spec.valid?e(t,n):D_(t)}}var __=g_((e,{query:t})=>{let{to:n}=e.state.selection.main,r=t.nextMatch(e.state,n,n);if(!r)return!1;let i=O.single(r.from,r.to),a=e.state.facet(Xg);return e.dispatch({selection:i,effects:[P_(e,r),a.scrollToMatch(i.main,e)],userEvent:`select.search`}),E_(e),!0}),v_=g_((e,{query:t})=>{let{state:n}=e,{from:r}=n.selection.main,i=t.prevMatch(n,r,r);if(!i)return!1;let a=O.single(i.from,i.to),o=e.state.facet(Xg);return e.dispatch({selection:a,effects:[P_(e,i),o.scrollToMatch(a.main,e)],userEvent:`select.search`}),E_(e),!0}),y_=g_((e,{query:t})=>{let n=t.matchAll(e.state,1e3);return!n||!n.length?!1:(e.dispatch({selection:O.create(n.map(e=>O.range(e.from,e.to))),userEvent:`select.search.matches`}),!0)}),b_=({state:e,dispatch:t})=>{let n=e.selection;if(n.ranges.length>1||n.main.empty)return!1;let{from:r,to:i}=n.main,a=[],o=0;for(let t=new Og(e.doc,e.sliceDoc(r,i));!t.next().done;){if(a.length>1e3)return!1;t.value.from==r&&(o=a.length),a.push(O.range(t.value.from,t.value.to))}return t(e.update({selection:O.create(a,o),userEvent:`select.search.matches`})),!0},x_=g_((e,{query:t})=>{let{state:n}=e,{from:r,to:i}=n.selection.main;if(n.readOnly)return!1;let a=t.nextMatch(n,r,r);if(!a)return!1;let o=a,s=[],c,l,u=[];o.precise?o.from==r&&o.to==i&&(l=n.toText(t.getReplacement(o)),s.push({from:o.from,to:o.to,insert:l}),o=t.nextMatch(n,o.from,o.to),u.push(W.announce.of(n.phrase(`replaced match on line $`,n.doc.lineAt(r).number)+`.`))):o=t.nextMatch(n,o.from,o.to);let d=e.state.changes(s);return o&&(c=O.single(o.from,o.to).map(d),u.push(P_(e,o)),u.push(n.facet(Xg).scrollToMatch(c.main,e))),e.dispatch({changes:d,selection:c,effects:u,userEvent:`input.replace`}),!0}),S_=g_((e,{query:t})=>{if(e.state.readOnly)return!1;let n=[];for(let r of t.matchAll(e.state,1e9)){let{from:e,to:i,precise:a}=r;a&&n.push({from:e,to:i,insert:t.getReplacement(r)})}if(!n.length)return!1;let r=e.state.phrase(`replaced $ matches`,n.length)+`.`;return e.dispatch({changes:n,effects:W.announce.of(r),userEvent:`input.replace.all`}),!0});function C_(e){return e.state.facet(Xg).createPanel(e)}function w_(e,t){let n=e.selection.main,r=n.empty||n.to>n.from+100?``:e.sliceDoc(n.from,n.to);if(t&&!r)return t;let i=e.facet(Xg);return new Zg({search:t?.literal??i.literal?r:r.replace(/\n/g,`\\n`),caseSensitive:t?.caseSensitive??i.caseSensitive,literal:t?.literal??i.literal,regexp:t?.regexp??i.regexp,wholeWord:t?.wholeWord??i.wholeWord})}function T_(e){let t=Eu(e,C_);return t&&t.dom.querySelector(`[main-field]`)}function E_(e){let t=T_(e);t&&t==e.root.activeElement&&t.select()}var D_=e=>{let t=e.state.field(d_,!1);if(t&&t.panel){let n=T_(e);if(n&&n!=e.root.activeElement){let r=w_(e.state,t.query.spec);r.valid&&e.dispatch({effects:l_.of(r)}),n.focus(),n.select()}}else e.dispatch({effects:[u_.of(!0),t?l_.of(w_(e.state,t.query.spec)):A.appendConfig.of(I_)]});return!0},O_=e=>{let t=e.state.field(d_,!1);if(!t||!t.panel)return!1;let n=Eu(e,C_);return n&&n.dom.contains(e.root.activeElement)&&e.focus(),e.dispatch({effects:u_.of(!1)}),!0},k_=[{key:`Mod-f`,run:D_,scope:`editor search-panel`},{key:`F3`,run:__,shift:v_,scope:`editor search-panel`,preventDefault:!0},{key:`Mod-g`,run:__,shift:v_,scope:`editor search-panel`,preventDefault:!0},{key:`Escape`,run:O_,scope:`editor search-panel`},{key:`Mod-Shift-l`,run:b_},{key:`Mod-Alt-g`,run:Lg},{key:`Mod-d`,run:Yg,preventDefault:!0}],A_=class{constructor(e){this.view=e;let t=this.query=e.state.field(d_).query.spec;this.commit=this.commit.bind(this),this.searchField=P(`input`,{value:t.search,placeholder:j_(e,`Find`),"aria-label":j_(e,`Find`),class:`cm-textfield`,name:`search`,form:``,"main-field":`true`,onchange:this.commit,onkeyup:this.commit}),this.replaceField=P(`input`,{value:t.replace,placeholder:j_(e,`Replace`),"aria-label":j_(e,`Replace`),class:`cm-textfield`,name:`replace`,form:``,onchange:this.commit,onkeyup:this.commit}),this.caseField=P(`input`,{type:`checkbox`,name:`case`,form:``,checked:t.caseSensitive,onchange:this.commit}),this.reField=P(`input`,{type:`checkbox`,name:`re`,form:``,checked:t.regexp,onchange:this.commit}),this.wordField=P(`input`,{type:`checkbox`,name:`word`,form:``,checked:t.wholeWord,onchange:this.commit});function n(e,t,n){return P(`button`,{class:`cm-button`,name:e,onclick:t,type:`button`},n)}this.dom=P(`div`,{onkeydown:e=>this.keydown(e),class:`cm-search`},[this.searchField,n(`next`,()=>__(e),[j_(e,`next`)]),n(`prev`,()=>v_(e),[j_(e,`previous`)]),n(`select`,()=>y_(e),[j_(e,`all`)]),P(`label`,null,[this.caseField,j_(e,`match case`)]),P(`label`,null,[this.reField,j_(e,`regexp`)]),P(`label`,null,[this.wordField,j_(e,`by word`)]),...e.state.readOnly?[]:[P(`br`),this.replaceField,n(`replace`,()=>x_(e),[j_(e,`replace`)]),n(`replaceAll`,()=>S_(e),[j_(e,`replace all`)])],P(`button`,{name:`close`,onclick:()=>O_(e),"aria-label":j_(e,`close`),type:`button`},[`×`])])}commit(){let e=new Zg({search:this.searchField.value,caseSensitive:this.caseField.checked,regexp:this.reField.checked,wholeWord:this.wordField.checked,replace:this.replaceField.value});e.eq(this.query)||(this.query=e,this.view.dispatch({effects:l_.of(e)}))}keydown(e){tl(this.view,e,`search-panel`)?e.preventDefault():e.keyCode==13&&e.target==this.searchField?(e.preventDefault(),(e.shiftKey?v_:__)(this.view)):e.keyCode==13&&e.target==this.replaceField&&(e.preventDefault(),x_(this.view))}update(e){for(let t of e.transactions)for(let e of t.effects)e.is(l_)&&!e.value.eq(this.query)&&this.setQuery(e.value)}setQuery(e){this.query=e,this.searchField.value=e.search,this.replaceField.value=e.replace,this.caseField.checked=e.caseSensitive,this.reField.checked=e.regexp,this.wordField.checked=e.wholeWord}mount(){this.searchField.select()}get pos(){return 80}get top(){return this.view.state.facet(Xg).top}};function j_(e,t){return e.state.phrase(t)}var M_=30,N_=/[\s\.,:;?!]/;function P_(e,{from:t,to:n}){let r=e.state.doc.lineAt(t),i=e.state.doc.lineAt(n).to,a=Math.max(r.from,t-M_),o=Math.min(i,n+M_),s=e.state.sliceDoc(a,o);if(a!=r.from){for(let e=0;e<M_;e++)if(!N_.test(s[e+1])&&N_.test(s[e])){s=s.slice(e);break}}if(o!=i){for(let e=s.length-1;e>s.length-M_;e--)if(!N_.test(s[e-1])&&N_.test(s[e])){s=s.slice(0,e);break}}return W.announce.of(`${e.state.phrase(`current match`)}. ${s} ${e.state.phrase(`on line`)} ${r.number}.`)}var F_=W.baseTheme({".cm-panel.cm-search":{padding:`2px 6px 4px`,position:`relative`,"& [name=close]":{position:`absolute`,top:`0`,right:`4px`,backgroundColor:`inherit`,border:`none`,font:`inherit`,padding:0,margin:0},"& input, & button, & label":{margin:`.2em .6em .2em 0`},"& input[type=checkbox]":{marginRight:`.2em`},"& label":{fontSize:`80%`,whiteSpace:`pre`}},"&light .cm-searchMatch":{backgroundColor:`#ffff0054`},"&dark .cm-searchMatch":{backgroundColor:`#00ffff8a`},"&light .cm-searchMatch-selected":{backgroundColor:`#ff6a0054`},"&dark .cm-searchMatch-selected":{backgroundColor:`#ff00ff8a`}}),I_=[d_,Ln.low(h_),F_],L_=class{constructor(e,t,n,r){this.state=e,this.pos=t,this.explicit=n,this.view=r,this.abortListeners=[],this.abortOnDocChange=!1}tokenBefore(e){let t=X(this.state).resolveInner(this.pos,-1);for(;t&&e.indexOf(t.name)<0;)t=t.parent;return t?{from:t.from,to:this.pos,text:this.state.sliceDoc(t.from,this.pos),type:t.type}:null}matchBefore(e){let t=this.state.doc.lineAt(this.pos),n=Math.max(t.from,this.pos-250),r=t.text.slice(n-t.from,this.pos-t.from),i=r.search(W_(e,!1));return i<0?null:{from:n+i,to:this.pos,text:r.slice(i)}}get aborted(){return this.abortListeners==null}addEventListener(e,t,n){e==`abort`&&this.abortListeners&&(this.abortListeners.push(t),n&&n.onDocChange&&(this.abortOnDocChange=!0))}};function R_(e){let t=Object.keys(e).join(``),n=/\w/.test(t);return n&&(t=t.replace(/\w/g,``)),`[${n?`\\w`:``}${t.replace(/[^\w\s]/g,`\\$&`)}]`}function z_(e){let t=Object.create(null),n=Object.create(null);for(let{label:r}of e){t[r[0]]=!0;for(let e=1;e<r.length;e++)n[r[e]]=!0}let r=R_(t)+R_(n)+`*$`;return[RegExp(`^`+r),new RegExp(r)]}function B_(e){let t=e.map(e=>typeof e==`string`?{label:e}:e),[n,r]=t.every(e=>/^\w+$/.test(e.label))?[/\w*$/,/\w+$/]:z_(t);return e=>{let i=e.matchBefore(r);return i||e.explicit?{from:i?i.from:e.pos,options:t,validFor:n}:null}}function V_(e,t){return n=>{for(let t=X(n.state).resolveInner(n.pos,-1);t;t=t.parent){if(e.indexOf(t.name)>-1)return null;if(t.type.isTop)break}return t(n)}}var H_=class{constructor(e,t,n,r){this.completion=e,this.source=t,this.match=n,this.score=r}};function U_(e){return e.selection.main.from}function W_(e,t){let{source:n}=e,r=t&&n[0]!=`^`,i=n[n.length-1]!=`$`;return!r&&!i?e:RegExp(`${r?`^`:``}(?:${n})${i?`$`:``}`,e.flags??(e.ignoreCase?`i`:``))}var G_=Qn.define();function K_(e,t,n,r){let{main:i}=e.selection,a=n-i.from,o=r-i.from;return{...e.changeByRange(s=>{if(s!=i&&n!=r&&e.sliceDoc(s.from+a,s.from+o)!=e.sliceDoc(n,r))return{range:s};let c=e.toText(t);return{changes:{from:s.from+a,to:r==i.from?s.to:s.from+o,insert:c},range:O.cursor(s.from+a+c.length)}}),scrollIntoView:!0,userEvent:`input.complete`}}var q_=new WeakMap;function J_(e){if(!Array.isArray(e))return e;let t=q_.get(e);return t||q_.set(e,t=B_(e)),t}var Y_=A.define(),X_=A.define(),Z_=class{constructor(e){this.pattern=e,this.chars=[],this.folded=[],this.any=[],this.precise=[],this.byWord=[],this.score=0,this.matched=[];for(let t=0;t<e.length;){let n=mn(e,t),r=gn(n);this.chars.push(n);let i=e.slice(t,t+r),a=i.toUpperCase();this.folded.push(mn(a==i?i.toLowerCase():a,0)),t+=r}this.astral=e.length!=this.chars.length}ret(e,t){return this.score=e,this.matched=t,this}match(e){if(this.pattern.length==0)return this.ret(-100,[]);if(e.length<this.pattern.length)return null;let{chars:t,folded:n,any:r,precise:i,byWord:a}=this;if(t.length==1){let r=mn(e,0),i=gn(r),a=i==e.length?0:-100;if(r!=t[0]){if(r==n[0])a+=-200;else return null}return this.ret(a,[0,i])}let o=e.indexOf(this.pattern);if(o==0)return this.ret(e.length==this.pattern.length?0:-100,[0,this.pattern.length]);let s=t.length,c=0;if(o<0){for(let i=0,a=Math.min(e.length,200);i<a&&c<s;){let a=mn(e,i);(a==t[c]||a==n[c])&&(r[c++]=i),i+=gn(a)}if(c<s)return null}let l=0,u=0,d=!1,f=0,p=-1,m=-1,h=/[a-z]/.test(e),g=!0;for(let r=0,c=Math.min(e.length,200),_=0;r<c&&u<s;){let c=mn(e,r);o<0&&(l<s&&c==t[l]&&(i[l++]=r),f<s&&(c==t[f]||c==n[f]?(f==0&&(p=r),m=r+1,f++):f=0));let v,y=c<255?c>=48&&c<=57||c>=97&&c<=122?2:+(c>=65&&c<=90):(v=hn(c))==v.toLowerCase()?v==v.toUpperCase()?0:2:1;(!r||y==1&&h||_==0&&y!=0)&&(t[u]==c||n[u]==c&&(d=!0)?a[u++]=r:a.length&&(g=!1)),_=y,r+=gn(c)}return u==s&&a[0]==0&&g?this.result(-100+(d?-200:0),a,e):f==s&&p==0?this.ret(-200-e.length+(m==e.length?0:-100),[0,m]):o>-1?this.ret(-700-e.length,[o,o+this.pattern.length]):f==s?this.ret(-900-e.length,[p,m]):u==s?this.result(-100+(d?-200:0)+-700+(g?0:-1100),a,e):t.length==2?null:this.result((r[0]?-700:0)+-200+-1100,r,e)}result(e,t,n){let r=[],i=0;for(let e of t){let t=e+(this.astral?gn(mn(n,e)):1);i&&r[i-1]==e?r[i-1]=t:(r[i++]=e,r[i++]=t)}return this.ret(e-n.length,r)}},Q_=class{constructor(e){this.pattern=e,this.matched=[],this.score=0,this.folded=e.toLowerCase()}match(e){if(e.length<this.pattern.length)return null;let t=e.slice(0,this.pattern.length),n=t==this.pattern?0:t.toLowerCase()==this.folded?-200:null;return n==null?null:(this.matched=[0,t.length],this.score=n+(e.length==this.pattern.length?0:-100),this)}},Q=k.define({combine(e){return mr(e,{activateOnTyping:!0,activateOnCompletion:()=>!1,activateOnTypingDelay:100,selectOnOpen:!0,override:null,closeOnBlur:!0,maxRenderedOptions:100,defaultKeymap:!0,tooltipClass:()=>``,optionClass:()=>``,aboveCursor:!1,icons:!0,addToOptions:[],positionInfo:ev,filterStrict:!1,compareCompletions:(e,t)=>(e.sortText||e.label).localeCompare(t.sortText||t.label),interactionDelay:75,updateSyncTime:100},{defaultKeymap:(e,t)=>e&&t,closeOnBlur:(e,t)=>e&&t,icons:(e,t)=>e&&t,tooltipClass:(e,t)=>n=>$_(e(n),t(n)),optionClass:(e,t)=>n=>$_(e(n),t(n)),addToOptions:(e,t)=>e.concat(t),filterStrict:(e,t)=>e||t})}});function $_(e,t){return e?t?e+` `+t:e:t}function ev(e,t,n,r,i,a){let o=e.textDirection==z.RTL,s=o,c=!1,l=`top`,u,d,f=t.left-i.left,p=i.right-t.right,m=r.right-r.left,h=r.bottom-r.top;if(s&&f<Math.min(m,p)?s=!1:!s&&p<Math.min(m,f)&&(s=!0),m<=(s?f:p))u=Math.max(i.top,Math.min(n.top,i.bottom-h))-t.top,d=Math.min(400,s?f:p);else{c=!0,d=Math.min(400,(o?t.right:i.right-t.left)-30);let e=i.bottom-t.bottom;e>=h||e>t.top?u=n.bottom-t.top:(l=`bottom`,u=t.bottom-n.top)}let g=(t.bottom-t.top)/a.offsetHeight,_=(t.right-t.left)/a.offsetWidth;return{style:`${l}: ${u/g}px; max-width: ${d/_}px`,class:`cm-completionInfo-`+(c?o?`left-narrow`:`right-narrow`:s?`left`:`right`)}}var tv=A.define();function nv(e){let t=e.addToOptions.slice();return e.icons&&t.push({render(e){let t=document.createElement(`div`);return t.classList.add(`cm-completionIcon`),e.type&&t.classList.add(...e.type.split(/\s+/g).map(e=>`cm-completionIcon-`+e)),t.setAttribute(`aria-hidden`,`true`),t},position:20}),t.push({render(e,t,n,r){let i=document.createElement(`span`);i.className=`cm-completionLabel`;let a=e.displayLabel||e.label,o=0;for(let e=0;e<r.length;){let t=r[e++],n=r[e++];t>o&&i.appendChild(document.createTextNode(a.slice(o,t)));let s=i.appendChild(document.createElement(`span`));s.appendChild(document.createTextNode(a.slice(t,n))),s.className=`cm-completionMatchedText`,o=n}return o<a.length&&i.appendChild(document.createTextNode(a.slice(o))),i},position:50},{render(e){if(!e.detail)return null;let t=document.createElement(`span`);return t.className=`cm-completionDetail`,t.textContent=e.detail,t},position:80}),t.sort((e,t)=>e.position-t.position).map(e=>e.render)}function rv(e,t,n){if(e<=n)return{from:0,to:e};if(t<0&&(t=0),t<=e>>1){let e=Math.floor(t/n);return{from:e*n,to:(e+1)*n}}let r=Math.ceil((e-t)/n);return{from:e-r*n,to:e-(r-1)*n}}var iv=class{constructor(e,t,n){this.view=e,this.stateField=t,this.applyCompletion=n,this.info=null,this.infoDestroy=null,this.placeInfoReq={read:()=>this.measureInfo(),write:e=>this.placeInfo(e),key:this},this.space=null,this.currentClass=``;let r=e.state.field(t),{options:i,selected:a}=r.open,o=e.state.facet(Q);this.optionContent=nv(o),this.optionClass=o.optionClass,this.tooltipClass=o.tooltipClass,this.range=rv(i.length,a,o.maxRenderedOptions),this.dom=document.createElement(`div`),this.dom.className=`cm-tooltip-autocomplete`,this.updateTooltipClass(e.state),this.dom.addEventListener(`mousedown`,n=>{let{options:r}=e.state.field(t).open;for(let t=n.target,i;t&&t!=this.dom;t=t.parentNode)if(t.nodeName==`LI`&&(i=/-(\d+)$/.exec(t.id))&&+i[1]<r.length){this.applyCompletion(e,r[+i[1]]),n.preventDefault();return}if(n.target==this.list){let t=this.list.classList.contains(`cm-completionListIncompleteTop`)&&n.clientY<this.list.firstChild.getBoundingClientRect().top?this.range.from-1:this.list.classList.contains(`cm-completionListIncompleteBottom`)&&n.clientY>this.list.lastChild.getBoundingClientRect().bottom?this.range.to:null;t!=null&&(e.dispatch({effects:tv.of(t)}),n.preventDefault())}}),this.dom.addEventListener(`focusout`,t=>{let n=e.state.field(this.stateField,!1);n&&n.tooltip&&e.state.facet(Q).closeOnBlur&&t.relatedTarget!=e.contentDOM&&e.dispatch({effects:X_.of(null)})}),this.showOptions(i,r.id)}mount(){this.updateSel()}showOptions(e,t){this.list&&this.list.remove(),this.list=this.dom.appendChild(this.createListBox(e,t,this.range)),this.list.addEventListener(`scroll`,()=>{this.info&&this.view.requestMeasure(this.placeInfoReq)})}update(e){let t=e.state.field(this.stateField),n=e.startState.field(this.stateField);if(this.updateTooltipClass(e.state),t!=n){let{options:r,selected:i,disabled:a}=t.open;n.open&&n.open.options==r||(this.range=rv(r.length,i,e.state.facet(Q).maxRenderedOptions),this.showOptions(r,t.id)),this.updateSel(),a!=n.open?.disabled&&this.dom.classList.toggle(`cm-tooltip-autocomplete-disabled`,!!a)}}updateTooltipClass(e){let t=this.tooltipClass(e);if(t!=this.currentClass){for(let e of this.currentClass.split(` `))e&&this.dom.classList.remove(e);for(let e of t.split(` `))e&&this.dom.classList.add(e);this.currentClass=t}}positioned(e){this.space=e,this.info&&this.view.requestMeasure(this.placeInfoReq)}updateSel(){let e=this.view.state.field(this.stateField),t=e.open;(t.selected>-1&&t.selected<this.range.from||t.selected>=this.range.to)&&(this.range=rv(t.options.length,t.selected,this.view.state.facet(Q).maxRenderedOptions),this.showOptions(t.options,e.id));let n=this.updateSelectedOption(t.selected);if(n){this.destroyInfo();let{completion:r}=t.options[t.selected],{info:i}=r;if(!i)return;let a=typeof i==`string`?document.createTextNode(i):i(r);if(!a)return;`then`in a?a.then(t=>{t&&this.view.state.field(this.stateField,!1)==e&&this.addInfoPane(t,r)}).catch(e=>Ma(this.view.state,e,`completion info`)):(this.addInfoPane(a,r),n.setAttribute(`aria-describedby`,this.info.id))}}addInfoPane(e,t){this.destroyInfo();let n=this.info=document.createElement(`div`);if(n.className=`cm-tooltip cm-completionInfo`,n.id=`cm-completionInfo-`+Math.floor(Math.random()*65535).toString(16),e.nodeType!=null)n.appendChild(e),this.infoDestroy=null;else{let{dom:t,destroy:r}=e;n.appendChild(t),this.infoDestroy=r||null}this.dom.appendChild(n),this.view.requestMeasure(this.placeInfoReq)}updateSelectedOption(e){let t=null;for(let n=this.list.firstChild,r=this.range.from;n;n=n.nextSibling,r++)n.nodeName!=`LI`||!n.id?r--:r==e?n.hasAttribute(`aria-selected`)||(n.setAttribute(`aria-selected`,`true`),t=n):n.hasAttribute(`aria-selected`)&&(n.removeAttribute(`aria-selected`),n.removeAttribute(`aria-describedby`));return t&&ov(this.list,t),t}measureInfo(){let e=this.dom.querySelector(`[aria-selected]`);if(!e||!this.info)return null;let t=this.dom.getBoundingClientRect(),n=this.info.getBoundingClientRect(),r=e.getBoundingClientRect(),i=this.space;if(!i){let e=this.dom.ownerDocument.documentElement;i={left:0,top:0,right:e.clientWidth,bottom:e.clientHeight}}return r.top>Math.min(i.bottom,t.bottom)-10||r.bottom<Math.max(i.top,t.top)+10?null:this.view.state.facet(Q).positionInfo(this.view,t,r,n,i,this.dom)}placeInfo(e){this.info&&(e?(e.style&&(this.info.style.cssText=e.style),this.info.className=`cm-tooltip cm-completionInfo `+(e.class||``)):this.info.style.cssText=`top: -1e6px`)}createListBox(e,t,n){let r=document.createElement(`ul`);r.id=t,r.setAttribute(`role`,`listbox`),r.setAttribute(`aria-expanded`,`true`),r.setAttribute(`aria-label`,this.view.state.phrase(`Completions`)),r.addEventListener(`mousedown`,e=>{e.target==r&&e.preventDefault()});let i=null;for(let a=n.from;a<n.to;a++){let{completion:o,match:s}=e[a],{section:c}=o;if(c){let e=typeof c==`string`?c:c.name;if(e!=i&&(a>n.from||n.from==0)){if(i=e,typeof c!=`string`&&c.header)r.appendChild(c.header(c));else{let t=r.appendChild(document.createElement(`completion-section`));t.textContent=e}}}let l=r.appendChild(document.createElement(`li`));l.id=t+`-`+a,l.setAttribute(`role`,`option`);let u=this.optionClass(o);u&&(l.className=u);for(let e of this.optionContent){let t=e(o,this.view.state,this.view,s);t&&l.appendChild(t)}}return n.from&&r.classList.add(`cm-completionListIncompleteTop`),n.to<e.length&&r.classList.add(`cm-completionListIncompleteBottom`),r}destroyInfo(){this.info&&=(this.infoDestroy&&this.infoDestroy(),this.info.remove(),null)}destroy(){this.destroyInfo()}};function av(e,t){return n=>new iv(n,e,t)}function ov(e,t){let n=e.getBoundingClientRect(),r=t.getBoundingClientRect(),i=n.height/e.offsetHeight;r.top<n.top?e.scrollTop-=(n.top-r.top)/i:r.bottom>n.bottom&&(e.scrollTop+=(r.bottom-n.bottom)/i)}function sv(e){return(e.boost||0)*100+(e.apply?10:0)+(e.info?5:0)+ +!!e.type}function cv(e,t){let n=[],r=null,i=null,a=e=>{n.push(e);let{section:t}=e.completion;if(t){r||=[];let e=typeof t==`string`?t:t.name;r.some(t=>t.name==e)||r.push(typeof t==`string`?{name:e}:t)}},o=t.facet(Q);for(let r of e)if(r.hasResult()){let e=r.result.getMatch;if(r.result.filter===!1)for(let t of r.result.options)a(new H_(t,r.source,e?e(t):[],1e9-n.length));else{let n=t.sliceDoc(r.from,r.to),s,c=o.filterStrict?new Q_(n):new Z_(n);for(let t of r.result.options)if(s=c.match(t.label)){let n=t.displayLabel?e?e(t,s.matched):[]:s.matched,o=s.score+(t.boost||0);if(a(new H_(t,r.source,n,o)),typeof t.section==`object`&&t.section.rank===`dynamic`){let{name:e}=t.section;i||=Object.create(null),i[e]=Math.max(o,i[e]||-1e9)}}}}if(r){let e=Object.create(null),t=0,a=(e,t)=>(e.rank===`dynamic`&&t.rank===`dynamic`?i[t.name]-i[e.name]:0)||(typeof e.rank==`number`?e.rank:1e9)-(typeof t.rank==`number`?t.rank:1e9)||(e.name<t.name?-1:1);for(let n of r.sort(a))t-=1e5,e[n.name]=t;for(let t of n){let{section:n}=t.completion;n&&(t.score+=e[typeof n==`string`?n:n.name])}}let s=[],c=null,l=o.compareCompletions;for(let e of n.sort((e,t)=>t.score-e.score||l(e.completion,t.completion))){let t=e.completion;!c||c.label!=t.label||c.detail!=t.detail||c.type!=null&&t.type!=null&&c.type!=t.type||c.apply!=t.apply||c.boost!=t.boost?s.push(e):sv(e.completion)>sv(c)&&(s[s.length-1]=e),c=e.completion}return s}var lv=class e{constructor(e,t,n,r,i,a){this.options=e,this.attrs=t,this.tooltip=n,this.timestamp=r,this.selected=i,this.disabled=a}setSelected(t,n){return t==this.selected||t>=this.options.length?this:new e(this.options,mv(n,t),this.tooltip,this.timestamp,t,this.disabled)}static build(t,n,r,i,a,o){if(i&&!o&&t.some(e=>e.isPending))return i.setDisabled();let s=cv(t,n);if(!s.length)return i&&t.some(e=>e.isPending)?i.setDisabled():null;let c=n.facet(Q).selectOnOpen?0:-1;if(i&&i.selected!=c&&i.selected!=-1){let e=i.options[i.selected].completion;for(let t=0;t<s.length;t++)if(s[t].completion==e){c=t;break}}return new e(s,mv(r,c),{pos:t.reduce((e,t)=>t.hasResult()?Math.min(e,t.from):e,1e8),create:Cv,above:a.aboveCursor},i?i.timestamp:Date.now(),c,!1)}map(t){return new e(this.options,this.attrs,{...this.tooltip,pos:t.mapPos(this.tooltip.pos)},this.timestamp,this.selected,this.disabled)}setDisabled(){return new e(this.options,this.attrs,this.tooltip,this.timestamp,this.selected,!0)}},uv=class e{constructor(e,t,n){this.active=e,this.id=t,this.open=n}static start(){return new e(hv,`cm-ac-`+Math.floor(Math.random()*2e6).toString(36),null)}update(t){let{state:n}=t,r=n.facet(Q),i=(r.override||n.languageDataAt(`autocomplete`,U_(n)).map(J_)).map(e=>(this.active.find(t=>t.source==e)||new _v(e,+!!this.active.some(e=>e.state!=0))).update(t,r));i.length==this.active.length&&i.every((e,t)=>e==this.active[t])&&(i=this.active);let a=this.open,o=t.effects.some(e=>e.is(bv));a&&t.docChanged&&(a=a.map(t.changes)),t.selection||i.some(e=>e.hasResult()&&t.changes.touchesRange(e.from,e.to))||!dv(i,this.active)||o?a=lv.build(i,n,this.id,a,r,o):a&&a.disabled&&!i.some(e=>e.isPending)&&(a=null),!a&&i.every(e=>!e.isPending)&&i.some(e=>e.hasResult())&&(i=i.map(e=>e.hasResult()?new _v(e.source,0):e));for(let e of t.effects)e.is(tv)&&(a&&=a.setSelected(e.value,this.id));return i==this.active&&a==this.open?this:new e(i,this.id,a)}get tooltip(){return this.open?this.open.tooltip:null}get attrs(){return this.open?this.open.attrs:this.active.length?fv:pv}};function dv(e,t){if(e==t)return!0;for(let n=0,r=0;;){for(;n<e.length&&!e[n].hasResult();)n++;for(;r<t.length&&!t[r].hasResult();)r++;let i=n==e.length,a=r==t.length;if(i||a)return i==a;if(e[n++].result!=t[r++].result)return!1}}var fv={"aria-autocomplete":`list`},pv={};function mv(e,t){let n={"aria-autocomplete":`list`,"aria-haspopup":`listbox`,"aria-controls":e};return t>-1&&(n[`aria-activedescendant`]=e+`-`+t),n}var hv=[];function gv(e,t){if(e.isUserEvent(`input.complete`)){let n=e.annotation(G_);if(n&&t.activateOnCompletion(n))return 12}let n=e.isUserEvent(`input.type`);return n&&t.activateOnTyping?5:n?1:e.isUserEvent(`delete.backward`)?2:e.selection?8:e.docChanged?16:0}var _v=class e{constructor(e,t,n=!1){this.source=e,this.state=t,this.explicit=n}hasResult(){return!1}get isPending(){return this.state==1}update(t,n){let r=gv(t,n),i=this;(r&8||r&16&&this.touches(t))&&(i=new e(i.source,0)),r&4&&i.state==0&&(i=new e(this.source,1)),i=i.updateFor(t,r);for(let n of t.effects)if(n.is(Y_))i=new e(i.source,1,n.value);else if(n.is(X_))i=new e(i.source,0);else if(n.is(bv))for(let e of n.value)e.source==i.source&&(i=e);return i}updateFor(e,t){return this.map(e.changes)}map(e){return this}touches(e){return e.changes.touchesRange(U_(e.state))}},vv=class e extends _v{constructor(e,t,n,r,i,a){super(e,3,t),this.limit=n,this.result=r,this.from=i,this.to=a}hasResult(){return!0}updateFor(t,n){if(!(n&3))return this.map(t.changes);let r=this.result;r.map&&!t.changes.empty&&(r=r.map(r,t.changes));let i=t.changes.mapPos(this.from),a=t.changes.mapPos(this.to,1),o=U_(t.state);if(o>a||!r||n&2&&(U_(t.startState)==this.from||o<this.limit))return new _v(this.source,n&4?1:0);let s=t.changes.mapPos(this.limit);return yv(r.validFor,t.state,i,a)?new e(this.source,this.explicit,s,r,i,a):r.update&&(r=r.update(r,i,a,new L_(t.state,o,!1)))?new e(this.source,this.explicit,s,r,r.from,r.to??U_(t.state)):new _v(this.source,1,this.explicit)}map(t){if(t.empty)return this;let n=this.result.map?this.result.map(this.result,t):this.result;return n?new e(this.source,this.explicit,t.mapPos(this.limit),n,t.mapPos(this.from),t.mapPos(this.to,1)):new _v(this.source,0)}touches(e){return e.changes.touchesRange(this.from,this.to)}};function yv(e,t,n,r){if(!e)return!1;let i=t.sliceDoc(n,r);return typeof e==`function`?e(i,n,r,t):W_(e,!0).test(i)}var bv=A.define({map(e,t){return e.map(e=>e.map(t))}}),xv=Pn.define({create(){return uv.start()},update(e,t){return e.update(t)},provide:e=>[fu.from(e,e=>e.tooltip),W.contentAttributes.from(e,e=>e.attrs)]});function Sv(e,t){let n=t.completion.apply||t.completion.label,r=e.state.field(xv).active.find(e=>e.source==t.source);return r instanceof vv&&(typeof n==`string`?e.dispatch({...K_(e.state,n,r.from,r.to),annotations:G_.of(t.completion)}):n(e,t.completion,r.from,r.to),!0)}var Cv=av(xv,Sv);function wv(e,t=`option`){return n=>{let r=n.state.field(xv,!1);if(!r||!r.open||r.open.disabled||Date.now()-r.open.timestamp<n.state.facet(Q).interactionDelay)return!1;let i=1,a;t==`page`&&(a=Cu(n,r.open.tooltip))&&(i=Math.max(2,Math.floor(a.dom.offsetHeight/a.dom.querySelector(`li`).offsetHeight)-1));let{length:o}=r.open.options,s=r.open.selected>-1?r.open.selected+i*(e?1:-1):e?0:o-1;return s<0?s=t==`page`?0:o-1:s>=o&&(s=t==`page`?o-1:0),n.dispatch({effects:tv.of(s)}),!0}}var Tv=e=>{let t=e.state.field(xv,!1);return e.state.readOnly||!t||!t.open||t.open.selected<0||t.open.disabled||Date.now()-t.open.timestamp<e.state.facet(Q).interactionDelay?!1:Sv(e,t.open.options[t.open.selected])},Ev=e=>e.state.field(xv,!1)?(e.dispatch({effects:Y_.of(!0)}),!0):!1,Dv=e=>{let t=e.state.field(xv,!1);return!t||!t.active.some(e=>e.state!=0)?!1:(e.dispatch({effects:X_.of(null)}),!0)},Ov=class{constructor(e,t){this.active=e,this.context=t,this.time=Date.now(),this.updates=[],this.done=void 0}},kv=50,Av=1e3,jv=V.fromClass(class{constructor(e){this.view=e,this.debounceUpdate=-1,this.running=[],this.debounceAccept=-1,this.pendingStart=!1,this.composing=0;for(let t of e.state.field(xv).active)t.isPending&&this.startQuery(t)}update(e){let t=e.state.field(xv),n=e.state.facet(Q);if(!e.selectionSet&&!e.docChanged&&e.startState.field(xv)==t)return;let r=e.transactions.some(e=>{let t=gv(e,n);return t&8||(e.selection||e.docChanged)&&!(t&3)});for(let t=0;t<this.running.length;t++){let n=this.running[t];if(r||n.context.abortOnDocChange&&e.docChanged||n.updates.length+e.transactions.length>kv&&Date.now()-n.time>Av){for(let e of n.context.abortListeners)try{e()}catch(e){Ma(this.view.state,e)}n.context.abortListeners=null,this.running.splice(t--,1)}else n.updates.push(...e.transactions)}this.debounceUpdate>-1&&clearTimeout(this.debounceUpdate),e.transactions.some(e=>e.effects.some(e=>e.is(Y_)))&&(this.pendingStart=!0);let i=this.pendingStart?50:n.activateOnTypingDelay;if(this.debounceUpdate=t.active.some(e=>e.isPending&&!this.running.some(t=>t.active.source==e.source))?setTimeout(()=>this.startUpdate(),i):-1,this.composing!=0)for(let t of e.transactions)t.isUserEvent(`input.type`)?this.composing=2:this.composing==2&&t.selection&&(this.composing=3)}startUpdate(){this.debounceUpdate=-1,this.pendingStart=!1;let{state:e}=this.view,t=e.field(xv);for(let e of t.active)e.isPending&&!this.running.some(t=>t.active.source==e.source)&&this.startQuery(e);this.running.length&&t.open&&t.open.disabled&&(this.debounceAccept=setTimeout(()=>this.accept(),this.view.state.facet(Q).updateSyncTime))}startQuery(e){let{state:t}=this.view,n=new L_(t,U_(t),e.explicit,this.view),r=new Ov(e,n);this.running.push(r),Promise.resolve(e.source(n)).then(e=>{r.context.aborted||(r.done=e||null,this.scheduleAccept())},e=>{this.view.dispatch({effects:X_.of(null)}),Ma(this.view.state,e)})}scheduleAccept(){this.running.every(e=>e.done!==void 0)?this.accept():this.debounceAccept<0&&(this.debounceAccept=setTimeout(()=>this.accept(),this.view.state.facet(Q).updateSyncTime))}accept(){this.debounceAccept>-1&&clearTimeout(this.debounceAccept),this.debounceAccept=-1;let e=[],t=this.view.state.facet(Q),n=this.view.state.field(xv);for(let r=0;r<this.running.length;r++){let i=this.running[r];if(i.done===void 0)continue;if(this.running.splice(r--,1),i.done){let n=U_(i.updates.length?i.updates[0].startState:this.view.state),r=Math.min(n,i.done.from+ +!i.active.explicit),a=new vv(i.active.source,i.active.explicit,r,i.done,i.done.from,i.done.to??n);for(let e of i.updates)a=a.update(e,t);if(a.hasResult()){e.push(a);continue}}let a=n.active.find(e=>e.source==i.active.source);if(a&&a.isPending){if(i.done==null){let n=new _v(i.active.source,0);for(let e of i.updates)n=n.update(e,t);n.isPending||e.push(n)}else this.startQuery(a)}}(e.length||n.open&&n.open.disabled)&&this.view.dispatch({effects:bv.of(e)})}},{eventHandlers:{blur(e){let t=this.view.state.field(xv,!1);if(t&&t.tooltip&&this.view.state.facet(Q).closeOnBlur){let n=t.open&&Cu(this.view,t.open.tooltip);n&&n.dom.contains(e.relatedTarget)||setTimeout(()=>this.view.dispatch({effects:X_.of(null)}),10)}},compositionstart(){this.composing=1},compositionend(){this.composing==3&&setTimeout(()=>this.view.dispatch({effects:Y_.of(!1)}),20),this.composing=0}}}),Mv=typeof navigator==`object`&&/Win/.test(navigator.platform),Nv=Ln.highest(W.domEventHandlers({keydown(e,t){let n=t.state.field(xv,!1);if(!n||!n.open||n.open.disabled||n.open.selected<0||!e.key||e.key.length>1||e.ctrlKey&&!(Mv&&e.altKey)||e.metaKey)return!1;let r=n.open.options[n.open.selected],i=n.active.find(e=>e.source==r.source),a=r.completion.commitCharacters||i.result.commitCharacters;return a&&a.indexOf(e.key)>-1&&Sv(t,r),!1}})),Pv=W.baseTheme({".cm-tooltip.cm-tooltip-autocomplete":{"& > ul":{fontFamily:`monospace`,whiteSpace:`nowrap`,overflow:`hidden auto`,maxWidth_fallback:`700px`,maxWidth:`min(700px, 95vw)`,minWidth:`250px`,maxHeight:`10em`,height:`100%`,listStyle:`none`,margin:0,padding:0,"& > li, & > completion-section":{padding:`1px 3px`,lineHeight:1.2},"& > li":{overflowX:`hidden`,textOverflow:`ellipsis`,cursor:`pointer`},"& > completion-section":{display:`list-item`,borderBottom:`1px solid silver`,paddingLeft:`0.5em`,opacity:.7}}},"&light .cm-tooltip-autocomplete ul li[aria-selected]":{background:`#17c`,color:`white`},"&light .cm-tooltip-autocomplete-disabled ul li[aria-selected]":{background:`#777`},"&dark .cm-tooltip-autocomplete ul li[aria-selected]":{background:`#347`,color:`white`},"&dark .cm-tooltip-autocomplete-disabled ul li[aria-selected]":{background:`#444`},".cm-completionListIncompleteTop:before, .cm-completionListIncompleteBottom:after":{content:`"···"`,opacity:.5,display:`block`,textAlign:`center`,cursor:`pointer`},".cm-tooltip.cm-completionInfo":{position:`absolute`,padding:`3px 9px`,width:`max-content`,maxWidth:`400px`,boxSizing:`border-box`,whiteSpace:`pre-line`},".cm-completionInfo.cm-completionInfo-left":{right:`100%`},".cm-completionInfo.cm-completionInfo-right":{left:`100%`},".cm-completionInfo.cm-completionInfo-left-narrow":{right:`30px`},".cm-completionInfo.cm-completionInfo-right-narrow":{left:`30px`},"&light .cm-snippetField":{backgroundColor:`#00000022`},"&dark .cm-snippetField":{backgroundColor:`#ffffff22`},".cm-snippetFieldPosition":{verticalAlign:`text-top`,width:0,height:`1.15em`,display:`inline-block`,margin:`0 -0.7px -.7em`,borderLeft:`1.4px dotted #888`},".cm-completionMatchedText":{textDecoration:`underline`},".cm-completionDetail":{marginLeft:`0.5em`,fontStyle:`italic`},".cm-completionIcon":{fontSize:`90%`,width:`.8em`,display:`inline-block`,textAlign:`center`,paddingRight:`.6em`,opacity:`0.6`,boxSizing:`content-box`},".cm-completionIcon-function, .cm-completionIcon-method":{"&:after":{content:`'ƒ'`}},".cm-completionIcon-class":{"&:after":{content:`'○'`}},".cm-completionIcon-interface":{"&:after":{content:`'◌'`}},".cm-completionIcon-variable":{"&:after":{content:`'𝑥'`}},".cm-completionIcon-constant":{"&:after":{content:`'𝐶'`}},".cm-completionIcon-type":{"&:after":{content:`'𝑡'`}},".cm-completionIcon-enum":{"&:after":{content:`'∪'`}},".cm-completionIcon-property":{"&:after":{content:`'□'`}},".cm-completionIcon-keyword":{"&:after":{content:`'🔑︎'`}},".cm-completionIcon-namespace":{"&:after":{content:`'▢'`}},".cm-completionIcon-text":{"&:after":{content:`'abc'`,fontSize:`50%`,verticalAlign:`middle`}}}),Fv=class{constructor(e,t,n,r){this.field=e,this.line=t,this.from=n,this.to=r}},Iv=class e{constructor(e,t,n){this.field=e,this.from=t,this.to=n}map(t){let n=t.mapPos(this.from,-1,E.TrackDel),r=t.mapPos(this.to,1,E.TrackDel);return n==null||r==null?null:new e(this.field,n,r)}},Lv=class e{constructor(e,t){this.lines=e,this.fieldPositions=t}instantiate(e,t){let n=[],r=[t],i=e.doc.lineAt(t),a=/^\s*/.exec(i.text)[0];for(let i of this.lines){if(n.length){let n=a,o=/^\t*/.exec(i)[0].length;for(let t=0;t<o;t++)n+=e.facet(Nf);r.push(t+n.length-o),i=n+i.slice(o)}n.push(i),t+=i.length+1}return{text:n,ranges:this.fieldPositions.map(e=>new Iv(e.field,r[e.line]+e.from,r[e.line]+e.to))}}static parse(t){let n=[],r=[],i=[],a;for(let e of t.split(/\r\n?|\n/)){for(;a=/[#$]\{(?:(\d+)(?::([^{}]*))?|((?:\\[{}]|[^{}])*))\}/.exec(e);){let t=a[1]?+a[1]:null,o=a[2]||a[3]||``,s=-1;t===0&&(t=1e9);let c=o.replace(/\\[{}]/g,e=>e[1]);for(let e=0;e<n.length;e++)(t==null?c&&n[e].name==c:n[e].seq==t)&&(s=e);if(s<0){let e=0;for(;e<n.length&&(t==null||n[e].seq!=null&&n[e].seq<t);)e++;n.splice(e,0,{seq:t,name:c}),s=e;for(let e of i)e.field>=s&&e.field++}for(let e of i)if(e.line==r.length&&e.from>a.index){let t=a[2]?3+(a[1]||``).length:2;e.from-=t,e.to-=t}i.push(new Fv(s,r.length,a.index,a.index+c.length)),e=e.slice(0,a.index)+o+e.slice(a.index+a[0].length)}e=e.replace(/\\([{}])/g,(e,t,n)=>{for(let e of i)e.line==r.length&&e.from>n&&(e.from--,e.to--);return t}),r.push(e)}return new e(r,i)}},Rv=L.widget({widget:new class extends pi{toDOM(){let e=document.createElement(`span`);return e.className=`cm-snippetFieldPosition`,e}ignoreEvent(){return!1}}}),zv=L.mark({class:`cm-snippetField`}),Bv=class e{constructor(e,t){this.ranges=e,this.active=t,this.deco=L.set(e.map(e=>(e.from==e.to?Rv:zv).range(e.from,e.to)),!0)}map(t){let n=[];for(let e of this.ranges){let r=e.map(t);if(!r)return null;n.push(r)}return new e(n,this.active)}selectionInsideField(e){return e.ranges.every(e=>this.ranges.some(t=>t.field==this.active&&t.from<=e.from&&t.to>=e.to))}},Vv=A.define({map(e,t){return e&&e.map(t)}}),Hv=A.define(),Uv=Pn.define({create(){return null},update(e,t){for(let n of t.effects){if(n.is(Vv))return n.value;if(n.is(Hv)&&e)return new Bv(e.ranges,n.value)}return e&&t.docChanged&&(e=e.map(t.changes)),e&&t.selection&&!e.selectionInsideField(t.selection)&&(e=null),e},provide:e=>W.decorations.from(e,e=>e?e.deco:L.none)});function Wv(e,t){return O.create(e.filter(e=>e.field==t).map(e=>O.range(e.from,e.to)))}function Gv(e){let t=Lv.parse(e);return(e,n,r,i)=>{let{text:a,ranges:o}=t.instantiate(e.state,r),{main:s}=e.state.selection,c={changes:{from:r,to:i==s.from?s.to:i,insert:w.of(a)},scrollIntoView:!0,annotations:n?[G_.of(n),tr.userEvent.of(`input.complete`)]:void 0};if(o.length&&(c.selection=Wv(o,0)),o.some(e=>e.field>0)){let t=new Bv(o,0),n=c.effects=[Vv.of(t)];e.state.field(Uv,!1)===void 0&&n.push(A.appendConfig.of([Uv,Yv,Zv,Pv]))}e.dispatch(e.state.update(c))}}function Kv(e){return({state:t,dispatch:n})=>{let r=t.field(Uv,!1);if(!r||e<0&&r.active==0)return!1;let i=r.active+e,a=e>0&&!r.ranges.some(t=>t.field==i+e);return n(t.update({selection:Wv(r.ranges,i),effects:Vv.of(a?null:new Bv(r.ranges,i)),scrollIntoView:!0})),!0}}var qv=[{key:`Tab`,run:Kv(1),shift:Kv(-1)},{key:`Escape`,run:({state:e,dispatch:t})=>e.field(Uv,!1)?(t(e.update({effects:Vv.of(null)})),!0):!1}],Jv=k.define({combine(e){return e.length?e[0]:qv}}),Yv=Ln.highest(Qc.compute([Jv],e=>e.facet(Jv)));function Xv(e,t){return{...t,apply:Gv(e)}}var Zv=W.domEventHandlers({mousedown(e,t){let n=t.state.field(Uv,!1),r;if(!n||(r=t.posAtCoords({x:e.clientX,y:e.clientY}))==null)return!1;let i=n.ranges.find(e=>e.from<=r&&e.to>=r);return!i||i.field==n.active?!1:(t.dispatch({selection:Wv(n.ranges,i.field),effects:Vv.of(n.ranges.some(e=>e.field>i.field)?new Bv(n.ranges,i.field):null),scrollIntoView:!0}),!0)}}),Qv={brackets:[`(`,`[`,`{`,`'`,`"`],before:`)]}:;>`,stringPrefixes:[]},$v=A.define({map(e,t){return t.mapPos(e,-1,E.TrackAfter)??void 0}}),ey=new class extends hr{};ey.startSide=1,ey.endSide=-1;var ty=Pn.define({create(){return N.empty},update(e,t){if(e=e.map(t.changes),t.selection){let n=t.state.doc.lineAt(t.selection.main.head);e=e.update({filter:e=>e>=n.from&&e<=n.to})}for(let n of t.effects)n.is($v)&&(e=e.update({add:[ey.range(n.value,n.value+1)]}));return e}});function ny(){return[sy,ty]}var ry=`()[]{}<>«»»«［］｛｝`;function iy(e){for(let t=0;t<16;t+=2)if(ry.charCodeAt(t)==e)return ry.charAt(t+1);return hn(e<128?e:e+1)}function ay(e,t){return e.languageDataAt(`closeBrackets`,t)[0]||Qv}var oy=typeof navigator==`object`&&/Android\b/.test(navigator.userAgent),sy=W.inputHandler.of((e,t,n,r)=>{if((oy?e.composing:e.compositionStarted)||e.state.readOnly)return!1;let i=e.state.selection.main;if(r.length>2||r.length==2&&gn(mn(r,0))==1||t!=i.from||n!=i.to)return!1;let a=ly(e.state,r);return a?(e.dispatch(a),!0):!1}),cy=[{key:`Backspace`,run:({state:e,dispatch:t})=>{if(e.readOnly)return!1;let n=ay(e,e.selection.main.head).brackets||Qv.brackets,r=null,i=e.changeByRange(t=>{if(t.empty){let r=fy(e.doc,t.head);for(let i of n)if(i==r&&dy(e.doc,t.head)==iy(mn(i,0)))return{changes:{from:t.head-i.length,to:t.head+i.length},range:O.cursor(t.head-i.length)}}return{range:r=t}});return r||t(e.update(i,{scrollIntoView:!0,userEvent:`delete.backward`})),!r}}];function ly(e,t){let n=ay(e,e.selection.main.head),r=n.brackets||Qv.brackets;for(let i of r){let a=iy(mn(i,0));if(t==i)return a==i?hy(e,i,r.indexOf(i+i+i)>-1,n):py(e,i,a,n.before||Qv.before);if(t==a&&uy(e,e.selection.main.from))return my(e,i,a)}return null}function uy(e,t){let n=!1;return e.field(ty).between(0,e.doc.length,e=>{e==t&&(n=!0)}),n}function dy(e,t){let n=e.sliceString(t,t+2);return n.slice(0,gn(mn(n,0)))}function fy(e,t){let n=e.sliceString(t-2,t);return gn(mn(n,0))==n.length?n:n.slice(1)}function py(e,t,n,r){let i=null,a=e.changeByRange(a=>{if(!a.empty)return{changes:[{insert:t,from:a.from},{insert:n,from:a.to}],effects:$v.of(a.to+t.length),range:O.range(a.anchor+t.length,a.head+t.length)};let o=dy(e.doc,a.head);return!o||/\s/.test(o)||r.indexOf(o)>-1?{changes:{insert:t+n,from:a.head},effects:$v.of(a.head+t.length),range:O.cursor(a.head+t.length)}:{range:i=a}});return i?null:e.update(a,{scrollIntoView:!0,userEvent:`input.type`})}function my(e,t,n){let r=null,i=e.changeByRange(t=>t.empty&&dy(e.doc,t.head)==n?{changes:{from:t.head,to:t.head+n.length,insert:n},range:O.cursor(t.head+n.length)}:r={range:t});return r?null:e.update(i,{scrollIntoView:!0,userEvent:`input.type`})}function hy(e,t,n,r){let i=r.stringPrefixes||Qv.stringPrefixes,a=null,o=e.changeByRange(r=>{if(!r.empty)return{changes:[{insert:t,from:r.from},{insert:t,from:r.to}],effects:$v.of(r.to+t.length),range:O.range(r.anchor+t.length,r.head+t.length)};let o=r.head,s=dy(e.doc,o),c;if(s==t){if(gy(e,o))return{changes:{insert:t+t,from:o},effects:$v.of(o+t.length),range:O.cursor(o+t.length)};if(uy(e,o)){let r=n&&e.sliceDoc(o,o+t.length*3)==t+t+t?t+t+t:t;return{changes:{from:o,to:o+r.length,insert:r},range:O.cursor(o+r.length)}}}else if(n&&e.sliceDoc(o-2*t.length,o)==t+t&&(c=vy(e,o-2*t.length,i))>-1&&gy(e,c))return{changes:{insert:t+t+t+t,from:o},effects:$v.of(o+t.length),range:O.cursor(o+t.length)};else if(e.charCategorizer(o)(s)!=j.Word&&vy(e,o,i)>-1&&!_y(e,o,t,i))return{changes:{insert:t+t,from:o},effects:$v.of(o+t.length),range:O.cursor(o+t.length)};return{range:a=r}});return a?null:e.update(o,{scrollIntoView:!0,userEvent:`input.type`})}function gy(e,t){let n=X(e).resolveInner(t+1);return n.parent&&n.from==t}function _y(e,t,n,r){let i=X(e).resolveInner(t,-1),a=r.reduce((e,t)=>Math.max(e,t.length),0);for(let o=0;o<5;o++){let o=e.sliceDoc(i.from,Math.min(i.to,i.from+n.length+a)),s=o.indexOf(n);if(!s||s>-1&&r.indexOf(o.slice(0,s))>-1){let t=i.firstChild;for(;t&&t.from==i.from&&t.to-t.from>n.length+s;){if(e.sliceDoc(t.to-n.length,t.to)==n)return!1;t=t.firstChild}return!0}let c=i.to==t&&i.parent;if(!c)break;i=c}return!1}function vy(e,t,n){let r=e.charCategorizer(t);if(r(e.sliceDoc(t-1,t))!=j.Word)return t;for(let i of n){let n=t-i.length;if(e.sliceDoc(n,t)==i&&r(e.sliceDoc(n-1,n))!=j.Word)return n}return-1}function yy(e={}){return[Nv,xv,Q.of(e),jv,xy,Pv]}var by=[{key:`Ctrl-Space`,run:Ev},{mac:"Alt-`",run:Ev},{mac:`Alt-i`,run:Ev},{key:`Escape`,run:Dv},{key:`ArrowDown`,run:wv(!0)},{key:`ArrowUp`,run:wv(!1)},{key:`PageDown`,run:wv(!0,`page`)},{key:`PageUp`,run:wv(!1,`page`)},{key:`Enter`,run:Tv}],xy=Ln.highest(Qc.computeN([Q],e=>e.facet(Q).defaultKeymap?[by]:[])),Sy=class{constructor(e,t,n){this.from=e,this.to=t,this.diagnostic=n}},Cy=class e{constructor(e,t,n){this.diagnostics=e,this.panel=t,this.selected=n}static init(t,n,r){let i=r.facet(Ly).markerFilter;i&&(t=i(t,r));let a=t.slice().sort((e,t)=>e.from-t.from||e.to-t.to),o=new Sr,s=[],c=0,l=r.doc.iter(),u=0,d=r.doc.length;for(let e=0;;){let t=e==a.length?null:a[e];if(!t&&!s.length)break;let n,r;if(s.length)n=c,r=s.reduce((e,t)=>Math.min(e,t.to),t&&t.from>n?t.from:1e8);else{if(n=t.from,n>d)break;r=t.to,s.push(t),e++}for(;e<a.length;){let t=a[e];if(t.from==n&&(t.to>t.from||t.to==n))s.push(t),e++,r=Math.min(t.to,r);else{r=Math.min(t.from,r);break}}r=Math.min(r,d);let i=!1;if(s.some(e=>e.from==n&&(e.to==r||r==d))&&(i=n==r,!i&&r-n<10)){let e=n-(u+l.value.length);e>0&&(l.next(e),u=n);for(let e=n;;){if(e>=r){i=!0;break}if(!l.lineBreak&&u+l.value.length>e)break;e=u+l.value.length,u+=l.value.length,l.next()}}let f=Jy(s);if(i)o.add(n,n,L.widget({widget:new Vy(f),diagnostics:s.slice()}));else{let e=s.reduce((e,t)=>t.markClass?e+` `+t.markClass:e,``);o.add(n,r,L.mark({class:`cm-lintRange cm-lintRange-`+f+e,diagnostics:s.slice(),inclusiveEnd:s.some(e=>e.to>r)}))}if(c=r,c==d)break;for(let e=0;e<s.length;e++)s[e].to<=c&&s.splice(e--,1)}let f=o.finish();return new e(f,n,wy(f))}};function wy(e,t=null,n=0){let r=null;return e.between(n,1e9,(e,n,{spec:i})=>{if(!(t&&i.diagnostics.indexOf(t)<0)){if(!r)r=new Sy(e,n,t||i.diagnostics[0]);else if(i.diagnostics.indexOf(r.diagnostic)<0)return!1;else r=new Sy(r.from,n,r.diagnostic)}}),r}function Ty(e,t){let n=t.pos,r=t.end||n,i=e.state.facet(Ly).hideOn(e,n,r);if(i!=null)return i;let a=e.startState.doc.lineAt(t.pos);return!!(e.effects.some(e=>e.is(Dy))||e.changes.touchesRange(a.from,Math.max(a.to,r)))}function Ey(e,t){return e.field(Ay,!1)?t:t.concat(A.appendConfig.of(Xy))}var Dy=A.define(),Oy=A.define(),ky=A.define(),Ay=Pn.define({create(){return new Cy(L.none,null,null)},update(e,t){if(t.docChanged&&e.diagnostics.size){let n=e.diagnostics.map(t.changes),r=null,i=e.panel;if(e.selected){let i=t.changes.mapPos(e.selected.from,1);r=wy(n,e.selected.diagnostic,i)||wy(n,null,i)}!n.size&&i&&t.state.facet(Ly).autoPanel&&(i=null),e=new Cy(n,i,r)}for(let n of t.effects)if(n.is(Dy)){let r=t.state.facet(Ly).autoPanel?n.value.length?Uy.open:null:e.panel;e=Cy.init(n.value,r,t.state)}else n.is(Oy)?e=new Cy(e.diagnostics,n.value?Uy.open:null,e.selected):n.is(ky)&&(e=new Cy(e.diagnostics,e.panel,n.value));return e},provide:e=>[Au.from(e,e=>e.panel),W.decorations.from(e,e=>e.diagnostics)]}),jy=L.mark({class:`cm-lintRange cm-lintRange-active`});function My(e,t,n){let{diagnostics:r}=e.state.field(Ay),i,a=-1,o=-1;r.between(t-+(n<0),t+ +(n>0),(e,r,{spec:s})=>{if(t>=e&&t<=r&&(e==r||(t>e||n>0)&&(t<r||n<0)))return i=s.diagnostics,a=e,o=r,!1});let s=e.state.facet(Ly).tooltipFilter;return i&&s&&(i=s(i,e.state)),i?{pos:a,end:o,above:!0,create(){return{dom:Ny(e,i)}}}:null}function Ny(e,t){return P(`ul`,{class:`cm-tooltip-lint`},t.map(t=>By(e,t,!1)))}var Py=e=>{let t=e.state.field(Ay,!1);t&&t.panel||e.dispatch({effects:Ey(e.state,[Oy.of(!0)])});let n=Eu(e,Uy.open);return n&&n.dom.querySelector(`.cm-panel-lint ul`).focus(),!0},Fy=e=>{let t=e.state.field(Ay,!1);return!t||!t.panel?!1:(e.dispatch({effects:Oy.of(!1)}),!0)},Iy=[{key:`Mod-Shift-m`,run:Py,preventDefault:!0},{key:`F8`,run:e=>{let t=e.state.field(Ay,!1);if(!t)return!1;let n=e.state.selection.main,r=wy(t.diagnostics,null,n.to+1);return!r&&(r=wy(t.diagnostics,null,0),!r||r.from==n.from&&r.to==n.to)?!1:(e.dispatch({selection:{anchor:r.from,head:r.to},scrollIntoView:!0}),Su(e,r.from,1,{tooltip:Yy,until:e=>e.docChanged||e.newSelection.main.head<r.from||e.newSelection.main.head>r.to}),!0)}}],Ly=k.define({combine(e){return{sources:e.map(e=>e.source).filter(e=>e!=null),...mr(e.map(e=>e.config),{delay:750,markerFilter:null,tooltipFilter:null,needsRefresh:null,hideOn:()=>null},{delay:Math.max,markerFilter:Ry,tooltipFilter:Ry,needsRefresh:(e,t)=>e?t?n=>e(n)||t(n):e:t,hideOn:(e,t)=>e?t?(n,r,i)=>e(n,r,i)||t(n,r,i):e:t,autoPanel:(e,t)=>e||t})}}});function Ry(e,t){return e?t?(n,r)=>t(e(n,r),r):e:t}function zy(e){let t=[];if(e)actions:for(let{name:n}of e){for(let e=0;e<n.length;e++){let r=n[e];if(/[a-zA-Z]/.test(r)&&!t.some(e=>e.toLowerCase()==r.toLowerCase())){t.push(r);continue actions}}t.push(``)}return t}function By(e,t,n){let r=n?zy(t.actions):[];return P(`li`,{class:`cm-diagnostic cm-diagnostic-`+t.severity},P(`span`,{class:`cm-diagnosticText`},t.renderMessage?t.renderMessage(e):t.message),t.actions?.map((n,i)=>{let a=!1,o=r=>{if(r.preventDefault(),a)return;a=!0;let i=wy(e.state.field(Ay).diagnostics,t);i&&n.apply(e,i.from,i.to)},{name:s}=n,c=r[i]?s.indexOf(r[i]):-1,l=c<0?s:[s.slice(0,c),P(`u`,s.slice(c,c+1)),s.slice(c+1)];return P(`button`,{type:`button`,class:`cm-diagnosticAction`+(n.markClass?` `+n.markClass:``),onclick:o,onmousedown:o,"aria-label":` Action: ${s}${c<0?``:` (access key "${r[i]})"`}.`},l)}),t.source&&P(`div`,{class:`cm-diagnosticSource`},t.source))}var Vy=class extends pi{constructor(e){super(),this.sev=e}eq(e){return e.sev==this.sev}toDOM(){return P(`span`,{class:`cm-lintPoint cm-lintPoint-`+this.sev})}},Hy=class{constructor(e,t){this.diagnostic=t,this.id=`item_`+Math.floor(Math.random()*4294967295).toString(16),this.dom=By(e,t,!0),this.dom.id=this.id,this.dom.setAttribute(`role`,`option`)}},Uy=class e{constructor(e){this.view=e,this.items=[];let t=t=>{if(!(t.ctrlKey||t.altKey||t.metaKey)){if(t.keyCode==27)Fy(this.view),this.view.focus();else if(t.keyCode==38||t.keyCode==33)this.moveSelection((this.selectedIndex-1+this.items.length)%this.items.length);else if(t.keyCode==40||t.keyCode==34)this.moveSelection((this.selectedIndex+1)%this.items.length);else if(t.keyCode==36)this.moveSelection(0);else if(t.keyCode==35)this.moveSelection(this.items.length-1);else if(t.keyCode==13)this.view.focus();else if(t.keyCode>=65&&t.keyCode<=90&&this.selectedIndex>=0){let{diagnostic:n}=this.items[this.selectedIndex],r=zy(n.actions);for(let i=0;i<r.length;i++)if(r[i].toUpperCase().charCodeAt(0)==t.keyCode){let t=wy(this.view.state.field(Ay).diagnostics,n);t&&n.actions[i].apply(e,t.from,t.to)}}else return;t.preventDefault()}},n=e=>{for(let t=0;t<this.items.length;t++)this.items[t].dom.contains(e.target)&&this.moveSelection(t)};this.list=P(`ul`,{tabIndex:0,role:`listbox`,"aria-label":this.view.state.phrase(`Diagnostics`),onkeydown:t,onclick:n}),this.dom=P(`div`,{class:`cm-panel-lint`},this.list,P(`button`,{type:`button`,name:`close`,"aria-label":this.view.state.phrase(`close`),onclick:()=>Fy(this.view)},`×`)),this.update()}get selectedIndex(){let e=this.view.state.field(Ay).selected;if(!e)return-1;for(let t=0;t<this.items.length;t++)if(this.items[t].diagnostic==e.diagnostic)return t;return-1}update(){let{diagnostics:e,selected:t}=this.view.state.field(Ay),n=0,r=!1,i=null,a=new Set;for(e.between(0,this.view.state.doc.length,(e,o,{spec:s})=>{for(let e of s.diagnostics){if(a.has(e))continue;a.add(e);let o=-1,s;for(let t=n;t<this.items.length;t++)if(this.items[t].diagnostic==e){o=t;break}o<0?(s=new Hy(this.view,e),this.items.splice(n,0,s),r=!0):(s=this.items[o],o>n&&(this.items.splice(n,o-n),r=!0)),t&&s.diagnostic==t.diagnostic?s.dom.hasAttribute(`aria-selected`)||(s.dom.setAttribute(`aria-selected`,`true`),i=s):s.dom.hasAttribute(`aria-selected`)&&s.dom.removeAttribute(`aria-selected`),n++}});n<this.items.length&&!(this.items.length==1&&this.items[0].diagnostic.from<0);)r=!0,this.items.pop();this.items.length==0&&(this.items.push(new Hy(this.view,{from:-1,to:-1,severity:`info`,message:this.view.state.phrase(`No diagnostics`)})),r=!0),i?(this.list.setAttribute(`aria-activedescendant`,i.id),this.view.requestMeasure({key:this,read:()=>({sel:i.dom.getBoundingClientRect(),panel:this.list.getBoundingClientRect()}),write:({sel:e,panel:t})=>{let n=t.height/this.list.offsetHeight;e.top<t.top?this.list.scrollTop-=(t.top-e.top)/n:e.bottom>t.bottom&&(this.list.scrollTop+=(e.bottom-t.bottom)/n)}})):this.selectedIndex<0&&this.list.removeAttribute(`aria-activedescendant`),r&&this.sync()}sync(){let e=this.list.firstChild;function t(){let t=e;e=t.nextSibling,t.remove()}for(let n of this.items)if(n.dom.parentNode==this.list){for(;e!=n.dom;)t();e=n.dom.nextSibling}else this.list.insertBefore(n.dom,e);for(;e;)t()}moveSelection(e){if(this.selectedIndex<0)return;let t=wy(this.view.state.field(Ay).diagnostics,this.items[e].diagnostic);t&&this.view.dispatch({selection:{anchor:t.from,head:t.to},scrollIntoView:!0,effects:ky.of(t)})}static open(t){return new e(t)}};function Wy(e,t=`viewBox="0 0 40 40"`){return`url('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" ${t}>${encodeURIComponent(e)}</svg>')`}function Gy(e){return Wy(`<path d="m0 2.5 l2 -1.5 l1 0 l2 1.5 l1 0" stroke="${e}" fill="none" stroke-width=".7"/>`,`width="6" height="3"`)}var Ky=W.baseTheme({".cm-diagnostic":{padding:`3px 6px 3px 8px`,marginLeft:`-1px`,display:`block`,whiteSpace:`pre-wrap`},".cm-diagnostic-error":{borderLeft:`5px solid #d11`},".cm-diagnostic-warning":{borderLeft:`5px solid orange`},".cm-diagnostic-info":{borderLeft:`5px solid #999`},".cm-diagnostic-hint":{borderLeft:`5px solid #66d`},".cm-diagnosticAction":{font:`inherit`,border:`none`,padding:`2px 4px`,backgroundColor:`#444`,color:`white`,borderRadius:`3px`,marginLeft:`8px`,cursor:`pointer`},".cm-diagnosticSource":{fontSize:`70%`,opacity:.7},".cm-lintRange":{backgroundPosition:`left bottom`,backgroundRepeat:`repeat-x`,paddingBottom:`0.7px`},".cm-lintRange-error":{backgroundImage:Gy(`#f11`)},".cm-lintRange-warning":{backgroundImage:Gy(`orange`)},".cm-lintRange-info":{backgroundImage:Gy(`#999`)},".cm-lintRange-hint":{backgroundImage:Gy(`#66d`)},".cm-lintRange-active":{backgroundColor:`#ffdd9980`},".cm-tooltip-lint":{padding:0,margin:0},".cm-lintPoint":{position:`relative`,"&:after":{content:`""`,position:`absolute`,bottom:0,left:`-2px`,borderLeft:`3px solid transparent`,borderRight:`3px solid transparent`,borderBottom:`4px solid #d11`}},".cm-lintPoint-warning":{"&:after":{borderBottomColor:`orange`}},".cm-lintPoint-info":{"&:after":{borderBottomColor:`#999`}},".cm-lintPoint-hint":{"&:after":{borderBottomColor:`#66d`}},".cm-panel.cm-panel-lint":{position:`relative`,"& ul":{maxHeight:`100px`,overflowY:`auto`,"& [aria-selected]":{backgroundColor:`#ddd`,"& u":{textDecoration:`underline`}},"&:focus [aria-selected]":{background_fallback:`#bdf`,backgroundColor:`Highlight`,color_fallback:`white`,color:`HighlightText`},"& u":{textDecoration:`none`},padding:0,margin:0},"& [name=close]":{position:`absolute`,top:`0`,right:`2px`,background:`inherit`,border:`none`,font:`inherit`,padding:0,margin:0}},"&dark .cm-lintRange-active":{backgroundColor:`#86714a80`},"&dark .cm-panel.cm-panel-lint ul":{"& [aria-selected]":{backgroundColor:`#2e343e`}}});function qy(e){return e==`error`?4:e==`warning`?3:e==`info`?2:1}function Jy(e){let t=`hint`,n=1;for(let r of e){let e=qy(r.severity);e>n&&(n=e,t=r.severity)}return t}var Yy=xu(My,{hideOn:Ty}),Xy=[Ay,W.decorations.compute([Ay],e=>{let{selected:t,panel:n}=e.field(Ay);return!t||!n||t.from==t.to?L.none:L.set([jy.range(t.from,t.to)])}),Yy,Ky],Zy=[id(),cd(),Ll(),ym(),wp(),_l(),Dl(),M.allowMultipleSelections.of(!0),Xf(),Ap(Np,{fallback:!0}),Up(),ny(),yy(),Ql(),tu(),Wl(),Bg(),Qc.of([...cy,...Tg,...k_,...Rm,...hp,...by,...Iy])],Qy=class e{constructor(e,t,n,r,i,a,o,s,c,l=0,u){this.p=e,this.stack=t,this.state=n,this.reducePos=r,this.pos=i,this.score=a,this.buffer=o,this.bufferBase=s,this.curContext=c,this.lookAhead=l,this.parent=u}toString(){return`[${this.stack.filter((e,t)=>t%3==0).concat(this.state)}]@${this.pos}${this.score?`!`+this.score:``}`}static start(t,n,r=0){let i=t.parser.context;return new e(t,[],n,r,r,0,[],0,i?new $y(i,i.start):null,0,null)}get context(){return this.curContext?this.curContext.context:null}pushState(e,t){this.stack.push(this.state,t,this.bufferBase+this.buffer.length),this.state=e}reduce(e){let t=e>>19,n=e&65535,{parser:r}=this.p,i=this.reducePos<this.pos-25&&this.setLookAhead(this.pos),a=r.dynamicPrecedence(n);if(a&&(this.score+=a),t==0){n<r.minRepeatTerm&&this.reducePos<this.pos&&(this.reducePos=this.pos),this.pushState(r.getGoto(this.state,n,!0),this.reducePos),n<r.minRepeatTerm&&this.storeNode(n,this.reducePos,this.reducePos,i?8:4,!0),this.reduceContext(n,this.reducePos);return}let o=this.stack.length-(t-1)*3-(e&262144?6:0),s=o?this.stack[o-2]:this.p.ranges[0].from;n<r.minRepeatTerm&&s==this.reducePos&&this.reducePos<this.pos&&(this.reducePos=this.pos);let c=this.reducePos-s;c>=2e3&&!this.p.parser.nodeSet.types[n]?.isAnonymous&&(s==this.p.lastBigReductionStart?(this.p.bigReductionCount++,this.p.lastBigReductionSize=c):this.p.lastBigReductionSize<c&&(this.p.bigReductionCount=1,this.p.lastBigReductionStart=s,this.p.lastBigReductionSize=c));let l=o?this.stack[o-1]:0,u=this.bufferBase+this.buffer.length-l;if(n<r.minRepeatTerm||e&131072){let e=r.stateFlag(this.state,1)?this.pos:this.reducePos;this.storeNode(n,s,e,u+4,!0)}if(e&262144)this.state=this.stack[o];else{let e=this.stack[o-3];this.state=r.getGoto(e,n,!0)}for(;this.stack.length>o;)this.stack.pop();this.reduceContext(n,s)}storeNode(e,t,n,r=4,i=!1){if(e==0&&(!this.stack.length||this.stack[this.stack.length-1]<this.buffer.length+this.bufferBase)){let e=this.buffer.length;if(e>0&&this.buffer[e-4]==0&&this.buffer[e-1]>-1){if(t==n)return;if(this.buffer[e-2]>=t){this.buffer[e-2]=n;return}}}if(!i||this.pos==n)this.buffer.push(e,t,n,r);else{let i=this.buffer.length;if(i>0&&(this.buffer[i-4]!=0||this.buffer[i-1]<0)){let e=!1;for(let t=i;t>0&&this.buffer[t-2]>n;t-=4)if(this.buffer[t-1]>=0){e=!0;break}if(e)for(;i>0&&this.buffer[i-2]>n;)this.buffer[i]=this.buffer[i-4],this.buffer[i+1]=this.buffer[i-3],this.buffer[i+2]=this.buffer[i-2],this.buffer[i+3]=this.buffer[i-1],i-=4,r>4&&(r-=4)}this.buffer[i]=e,this.buffer[i+1]=t,this.buffer[i+2]=n,this.buffer[i+3]=r}}shift(e,t,n,r){if(e&131072)this.pushState(e&65535,this.pos);else if(e&262144)this.pos=r,this.shiftContext(t,n),t<=this.p.parser.maxNode&&this.buffer.push(t,n,r,4);else{let i=e,{parser:a}=this.p;this.pos=r;let o=a.stateFlag(i,1);!o&&(r>n||t<=a.maxNode)&&(this.reducePos=r),this.pushState(i,o?n:Math.min(n,this.reducePos)),this.shiftContext(t,n),t<=a.maxNode&&this.buffer.push(t,n,r,4)}}apply(e,t,n,r){e&65536?this.reduce(e):this.shift(e,t,n,r)}useNode(e,t,n){let r=this.p.reused.length-1;(r<0||this.p.reused[r]!=e)&&(this.p.reused.push(e),r++);let i=this.reducePos=this.pos=n+e.length;this.pushState(t,n),this.buffer.push(r,n,i,-1),this.curContext&&this.updateContext(this.curContext.tracker.reuse(this.curContext.context,e,this,this.p.stream.reset(this.pos-e.length)))}split(){let t=this,n=t.buffer.length;for(n&&t.buffer[n-4]==0&&(n-=4);n>0&&t.buffer[n-2]>t.reducePos;)n-=4;let r=t.buffer.slice(n),i=t.bufferBase+n;for(;t&&i==t.bufferBase;)t=t.parent;return new e(this.p,this.stack.slice(),this.state,this.reducePos,this.pos,this.score,r,i,this.curContext,this.lookAhead,t)}recoverByDelete(e,t){let n=e<=this.p.parser.maxNode;n&&this.storeNode(e,this.pos,t,4),this.storeNode(0,this.pos,t,n?8:4),this.pos=this.reducePos=t,this.score-=190}canShift(e){for(let t=new eb(this);;){let n=this.p.parser.stateSlot(t.state,4)||this.p.parser.hasAction(t.state,e);if(n==0)return!1;if(!(n&65536))return!0;t.reduce(n)}}recoverByInsert(e){if(this.stack.length>=300)return[];let t=this.p.parser.nextStates(this.state);if(t.length>8||this.stack.length>=120){let n=[];for(let r=0,i;r<t.length;r+=2)(i=t[r+1])!=this.state&&this.p.parser.hasAction(i,e)&&n.push(t[r],i);if(this.stack.length<120)for(let e=0;n.length<8&&e<t.length;e+=2){let r=t[e+1];n.some((e,t)=>t&1&&e==r)||n.push(t[e],r)}t=n}let n=[];for(let e=0;e<t.length&&n.length<4;e+=2){let r=t[e+1];if(r==this.state)continue;let i=this.split();i.pushState(r,this.pos),i.storeNode(0,i.pos,i.pos,4,!0),i.shiftContext(t[e],this.pos),i.reducePos=this.pos,i.score-=200,n.push(i)}return n}forceReduce(){let{parser:e}=this.p,t=e.stateSlot(this.state,5);if(!(t&65536))return!1;if(!e.validAction(this.state,t)){let n=t>>19,r=t&65535,i=this.stack.length-n*3;if(i<0||e.getGoto(this.stack[i],r,!1)<0){let e=this.findForcedReduction();if(e==null)return!1;t=e}this.storeNode(0,this.pos,this.pos,4,!0),this.score-=100}return this.reducePos=this.pos,this.reduce(t),!0}findForcedReduction(){let{parser:e}=this.p,t=[],n=(r,i)=>{if(!t.includes(r))return t.push(r),e.allActions(r,t=>{if(!(t&393216)){if(t&65536){let n=(t>>19)-i;if(n>1){let r=t&65535,i=this.stack.length-n*3;if(i>=0&&e.getGoto(this.stack[i],r,!1)>=0)return n<<19|65536|r}}else{let e=n(t,i+1);if(e!=null)return e}}})};return n(this.state,0)}forceAll(){for(;!this.p.parser.stateFlag(this.state,2);)if(!this.forceReduce()){this.storeNode(0,this.pos,this.pos,4,!0);break}return this}get deadEnd(){if(this.stack.length!=3)return!1;let{parser:e}=this.p;return e.data[e.stateSlot(this.state,1)]==65535&&!e.stateSlot(this.state,4)}restart(){this.storeNode(0,this.pos,this.pos,4,!0),this.state=this.stack[0],this.stack.length=0}sameState(e){if(this.state!=e.state||this.stack.length!=e.stack.length)return!1;for(let t=0;t<this.stack.length;t+=3)if(this.stack[t]!=e.stack[t])return!1;return!0}get parser(){return this.p.parser}dialectEnabled(e){return this.p.parser.dialect.flags[e]}shiftContext(e,t){this.curContext&&this.updateContext(this.curContext.tracker.shift(this.curContext.context,e,this,this.p.stream.reset(t)))}reduceContext(e,t){this.curContext&&this.updateContext(this.curContext.tracker.reduce(this.curContext.context,e,this,this.p.stream.reset(t)))}emitContext(){let e=this.buffer.length-1;(e<0||this.buffer[e]!=-3)&&this.storeNode(this.curContext.hash,this.reducePos,this.reducePos,-3,!0)}emitLookAhead(){let e=this.buffer.length-1;(e<0||this.buffer[e]!=-4)&&this.buffer.push(this.lookAhead,this.pos,this.pos,-4)}updateContext(e){if(e!=this.curContext.context){let t=new $y(this.curContext.tracker,e);t.hash!=this.curContext.hash&&this.emitContext(),this.curContext=t}}setLookAhead(e){return e<=this.lookAhead?!1:(this.emitLookAhead(),this.lookAhead=e,!0)}close(){this.curContext&&this.curContext.tracker.strict&&this.emitContext(),this.lookAhead>0&&this.emitLookAhead()}},$y=class{constructor(e,t){this.tracker=e,this.context=t,this.hash=e.strict?e.hash(t):0}},eb=class{constructor(e){this.start=e,this.state=e.state,this.stack=e.stack,this.base=this.stack.length}reduce(e){let t=e&65535,n=e>>19;n==0?(this.stack==this.start.stack&&(this.stack=this.stack.slice()),this.stack.push(this.state,0,0),this.base+=3):this.base-=(n-1)*3;let r=this.start.p.parser.getGoto(this.stack[this.base-3],t,!0);this.state=r}},tb=class e{constructor(e,t,n){this.stack=e,this.pos=t,this.index=n,this.buffer=e.buffer,this.index==0&&this.maybeNext()}static create(t,n=t.bufferBase+t.buffer.length){return new e(t,n,n-t.bufferBase)}maybeNext(){let e=this.stack.parent;e!=null&&(this.index=this.stack.bufferBase-e.bufferBase,this.stack=e,this.buffer=e.buffer)}get id(){return this.buffer[this.index-4]}get start(){return this.buffer[this.index-3]}get end(){return this.buffer[this.index-2]}get size(){return this.buffer[this.index-1]}next(){this.index-=4,this.pos-=4,this.index==0&&this.maybeNext()}fork(){return new e(this.stack,this.pos,this.index)}};function nb(e,t=Uint16Array){if(typeof e!=`string`)return e;let n=null;for(let r=0,i=0;r<e.length;){let a=0;for(;;){let t=e.charCodeAt(r++),n=!1;if(t==126){a=65535;break}t>=92&&t--,t>=34&&t--;let i=t-32;if(i>=46&&(i-=46,n=!0),a+=i,n)break;a*=46}n?n[i++]=a:n=new t(a)}return n}var rb=class{constructor(){this.start=-1,this.value=-1,this.end=-1,this.extended=-1,this.lookAhead=0,this.mask=0,this.context=0}},ib=new rb,ab=class{constructor(e,t){this.input=e,this.ranges=t,this.chunk=``,this.chunkOff=0,this.chunk2=``,this.chunk2Pos=0,this.next=-1,this.token=ib,this.rangeIndex=0,this.pos=this.chunkPos=t[0].from,this.range=t[0],this.end=t[t.length-1].to,this.readNext()}resolveOffset(e,t){let n=this.range,r=this.rangeIndex,i=this.pos+e;for(;i<n.from;){if(!r)return null;let e=this.ranges[--r];i-=n.from-e.to,n=e}for(;t<0?i>n.to:i>=n.to;){if(r==this.ranges.length-1)return null;let e=this.ranges[++r];i+=e.from-n.to,n=e}return i}clipPos(e){if(e>=this.range.from&&e<this.range.to)return e;for(let t of this.ranges)if(t.to>e)return Math.max(e,t.from);return this.end}peek(e){let t=this.chunkOff+e,n,r;if(t>=0&&t<this.chunk.length)n=this.pos+e,r=this.chunk.charCodeAt(t);else{let t=this.resolveOffset(e,1);if(t==null)return-1;if(n=t,n>=this.chunk2Pos&&n<this.chunk2Pos+this.chunk2.length)r=this.chunk2.charCodeAt(n-this.chunk2Pos);else{let e=this.rangeIndex,t=this.range;for(;t.to<=n;)t=this.ranges[++e];this.chunk2=this.input.chunk(this.chunk2Pos=n),n+this.chunk2.length>t.to&&(this.chunk2=this.chunk2.slice(0,t.to-n)),r=this.chunk2.charCodeAt(0)}}return n>=this.token.lookAhead&&(this.token.lookAhead=n+1),r}acceptToken(e,t=0){let n=t?this.resolveOffset(t,-1):this.pos;if(n==null||n<this.token.start)throw RangeError(`Token end out of bounds`);this.token.value=e,this.token.end=n}acceptTokenTo(e,t){this.token.value=e,this.token.end=t}getChunk(){if(this.pos>=this.chunk2Pos&&this.pos<this.chunk2Pos+this.chunk2.length){let{chunk:e,chunkPos:t}=this;this.chunk=this.chunk2,this.chunkPos=this.chunk2Pos,this.chunk2=e,this.chunk2Pos=t,this.chunkOff=this.pos-this.chunkPos}else{this.chunk2=this.chunk,this.chunk2Pos=this.chunkPos;let e=this.input.chunk(this.pos),t=this.pos+e.length;this.chunk=t>this.range.to?e.slice(0,this.range.to-this.pos):e,this.chunkPos=this.pos,this.chunkOff=0}}readNext(){return this.next=this.chunkOff>=this.chunk.length&&(this.getChunk(),this.chunkOff==this.chunk.length)?-1:this.chunk.charCodeAt(this.chunkOff)}advance(e=1){for(this.chunkOff+=e;this.pos+e>=this.range.to;){if(this.rangeIndex==this.ranges.length-1)return this.setDone();e-=this.range.to-this.pos,this.range=this.ranges[++this.rangeIndex],this.pos=this.range.from}return this.pos+=e,this.pos>=this.token.lookAhead&&(this.token.lookAhead=this.pos+1),this.readNext()}setDone(){return this.pos=this.chunkPos=this.end,this.range=this.ranges[this.rangeIndex=this.ranges.length-1],this.chunk=``,this.next=-1}reset(e,t){if(t?(this.token=t,t.start=e,t.lookAhead=e+1,t.value=t.extended=-1):this.token=ib,this.pos!=e){if(this.pos=e,e==this.end)return this.setDone(),this;for(;e<this.range.from;)this.range=this.ranges[--this.rangeIndex];for(;e>=this.range.to;)this.range=this.ranges[++this.rangeIndex];e>=this.chunkPos&&e<this.chunkPos+this.chunk.length?this.chunkOff=e-this.chunkPos:(this.chunk=``,this.chunkOff=0),this.readNext()}return this}read(e,t){if(e>=this.chunkPos&&t<=this.chunkPos+this.chunk.length)return this.chunk.slice(e-this.chunkPos,t-this.chunkPos);if(e>=this.chunk2Pos&&t<=this.chunk2Pos+this.chunk2.length)return this.chunk2.slice(e-this.chunk2Pos,t-this.chunk2Pos);if(e>=this.range.from&&t<=this.range.to)return this.input.read(e,t);let n=``;for(let r of this.ranges){if(r.from>=t)break;r.to>e&&(n+=this.input.read(Math.max(r.from,e),Math.min(r.to,t)))}return n}},ob=class{constructor(e,t){this.data=e,this.id=t}token(e,t){let{parser:n}=t.p;lb(this.data,e,t,this.id,n.data,n.tokenPrecTable)}};ob.prototype.contextual=ob.prototype.fallback=ob.prototype.extend=!1;var sb=class{constructor(e,t,n){this.precTable=t,this.elseToken=n,this.data=typeof e==`string`?nb(e):e}token(e,t){let n=e.pos,r=0;for(;;){let n=e.next<0,i=e.resolveOffset(1,1);if(lb(this.data,e,t,0,this.data,this.precTable),e.token.value>-1)break;if(this.elseToken==null)return;if(n||r++,i==null)break;e.reset(i,e.token)}r&&(e.reset(n,e.token),e.acceptToken(this.elseToken,r))}};sb.prototype.contextual=ob.prototype.fallback=ob.prototype.extend=!1;var cb=class{constructor(e,t={}){this.token=e,this.contextual=!!t.contextual,this.fallback=!!t.fallback,this.extend=!!t.extend}};function lb(e,t,n,r,i,a){let o=0,s=1<<r,{dialect:c}=n.p.parser;scan:for(;(s&e[o])!=0;){let n=e[o+1];for(let r=o+3;r<n;r+=2)if((e[r+1]&s)>0){let n=e[r];if(c.allows(n)&&(t.token.value==-1||t.token.value==n||db(n,t.token.value,i,a))){t.acceptToken(n);break}}let r=t.next,l=0,u=e[o+2];if(t.next<0&&u>l&&e[n+u*3-3]==65535){o=e[n+u*3-1];continue scan}for(;l<u;){let i=l+u>>1,a=n+i+(i<<1),s=e[a],c=e[a+1]||65536;if(r<s)u=i;else if(r>=c)l=i+1;else{o=e[a+2],t.advance();continue scan}}break}}function ub(e,t,n){for(let r=t,i;(i=e[r])!=65535;r++)if(i==n)return r-t;return-1}function db(e,t,n,r){let i=ub(n,r,t);return i<0||ub(n,r,e)<i}var fb=typeof process<`u`&&/\bparse\b/.test({}.LOG),pb=null;function mb(e,t,n){let r=e.cursor(K.IncludeAnonymous);for(r.moveTo(t);;)if(!(n<0?r.childBefore(t):r.childAfter(t)))for(;;){if((n<0?r.to<t:r.from>t)&&!r.type.isError)return n<0?Math.max(0,Math.min(r.to-1,t-25)):Math.min(e.length,Math.max(r.from+1,t+25));if(n<0?r.prevSibling():r.nextSibling())break;if(!r.parent())return n<0?0:e.length}}var hb=class{constructor(e,t){this.fragments=e,this.minRepeat=t,this.i=0,this.fragment=null,this.safeFrom=-1,this.safeTo=-1,this.trees=[],this.start=[],this.index=[],this.lastRepeat=null,this.lastRepeatPos=-1,this.nextFragment()}nextFragment(){let e=this.fragment=this.i==this.fragments.length?null:this.fragments[this.i++];if(e){for(this.safeFrom=e.openStart?mb(e.tree,e.from+e.offset,1)-e.offset:e.from,this.safeTo=e.openEnd?mb(e.tree,e.to+e.offset,-1)-e.offset:e.to;this.trees.length;)this.trees.pop(),this.start.pop(),this.index.pop();this.trees.push(e.tree),this.start.push(-e.offset),this.index.push(0),this.nextStart=this.safeFrom}else this.nextStart=1e9}nodeAt(e){if(e<this.nextStart)return null;for(;this.fragment&&this.safeTo<=e;)this.nextFragment();if(!this.fragment)return null;for(;;){let t=this.trees.length-1;if(t<0)return this.nextFragment(),null;if(e<this.safeFrom)return null;let n=this.trees[t],r=this.index[t];if(r==n.children.length){this.trees.pop(),this.start.pop(),this.index.pop();continue}let i=n.children[r],a=this.start[t]+n.positions[r];if(a>e)return this.nextStart=a,null;if(i instanceof q){let n=a>this.lastRepeatPos&&i.type.id>=this.minRepeat;if(a==e||n){let t=a+i.length,r;if(a>=this.safeFrom&&t<=this.safeTo&&(!(r=i.prop(G.lookAhead))||t+r<this.fragment.to)&&(n&&(this.lastRepeat=i,this.lastRepeatPos=a),a==e))return i}this.index[t]++,a+i.length>=Math.max(this.safeFrom,e)&&(this.trees.push(i),this.start.push(a),this.index.push(0))}else this.index[t]++,this.nextStart=a+i.length}}},gb=class{constructor(e,t){this.stream=t,this.tokens=[],this.mainToken=null,this.actions=[],this.tokens=e.tokenizers.map(e=>new rb)}getActions(e){let t=0,n=null,{parser:r}=e.p,{tokenizers:i}=r,a=r.stateSlot(e.state,3),o=e.curContext?e.curContext.hash:0,s=0;for(let r=0;r<i.length;r++){if(!(1<<r&a))continue;let c=i[r],l=this.tokens[r];if((!n||c.fallback)&&((c.contextual||l.start!=e.pos||l.mask!=a||l.context!=o)&&(this.updateCachedToken(l,c,e),l.mask=a,l.context=o),l.lookAhead>l.end+25&&(s=Math.max(l.lookAhead,s)),l.value!=0)){let r=t;if(l.extended>-1&&(t=this.addActions(e,l.extended,l.end,t)),t=this.addActions(e,l.value,l.end,t),!c.extend&&(n=l,t>r))break}}for(;this.actions.length>t;)this.actions.pop();return s&&e.setLookAhead(s),!n&&e.pos==this.stream.end&&(n=new rb,n.value=e.p.parser.eofTerm,n.start=n.end=e.pos,t=this.addActions(e,n.value,n.end,t)),this.mainToken=n,this.actions}getMainToken(e){if(this.mainToken)return this.mainToken;let t=new rb,{pos:n,p:r}=e;return t.start=n,t.end=Math.min(n+1,r.stream.end),t.value=n==r.stream.end?r.parser.eofTerm:0,t}updateCachedToken(e,t,n){let r=this.stream.clipPos(n.pos);if(t.token(this.stream.reset(r,e),n),e.value>-1){let{parser:t}=n.p;for(let r=0;r<t.specialized.length;r++)if(t.specialized[r]==e.value){let i=t.specializers[r](this.stream.read(e.start,e.end),n);if(i>=0&&n.p.parser.dialect.allows(i>>1)){i&1?e.extended=i>>1:e.value=i>>1;break}}}else e.value=0,e.end=this.stream.clipPos(r+1)}putAction(e,t,n,r){for(let t=0;t<r;t+=3)if(this.actions[t]==e)return r;return this.actions[r++]=e,this.actions[r++]=t,this.actions[r++]=n,r}addActions(e,t,n,r){let{state:i}=e,{parser:a}=e.p,{data:o}=a;for(let e=0;e<2;e++)for(let s=a.stateSlot(i,e?2:1);;s+=3){if(o[s]==65535){if(o[s+1]==1)s=Cb(o,s+2);else{r==0&&o[s+1]==2&&(r=this.putAction(Cb(o,s+2),t,n,r));break}}o[s]==t&&(r=this.putAction(Cb(o,s+1),t,n,r))}return r}},_b=class{constructor(e,t,n,r){this.parser=e,this.input=t,this.ranges=r,this.recovering=0,this.nextStackID=9812,this.minStackPos=0,this.reused=[],this.stoppedAt=null,this.lastBigReductionStart=-1,this.lastBigReductionSize=0,this.bigReductionCount=0,this.stream=new ab(t,r),this.tokens=new gb(e,this.stream),this.topTerm=e.top[1];let{from:i}=r[0];this.stacks=[Qy.start(this,e.top[0],i)],this.fragments=n.length&&this.stream.end-i>e.bufferLength*4?new hb(n,e.minRepeatTerm):null}get parsedPos(){return this.minStackPos}advance(){let e=this.stacks,t=this.minStackPos,n=this.stacks=[],r,i;if(this.bigReductionCount>300&&e.length==1){let[t]=e;for(;t.forceReduce()&&t.stack.length&&t.stack[t.stack.length-2]>=this.lastBigReductionStart;);this.bigReductionCount=this.lastBigReductionSize=0}for(let a=0;a<e.length;a++){let o=e[a];for(;;){if(this.tokens.mainToken=null,o.pos>t)n.push(o);else if(this.advanceStack(o,n,e))continue;else{r||(r=[],i=[]),r.push(o);let e=this.tokens.getMainToken(o);i.push(e.value,e.end)}break}}if(!n.length){let e=r&&wb(r);if(e)return fb&&console.log(`Finish with `+this.stackID(e)),this.stackToTree(e);if(this.parser.strict)throw fb&&r&&console.log(`Stuck with token `+(this.tokens.mainToken?this.parser.getName(this.tokens.mainToken.value):`none`)),SyntaxError(`No parse at `+t);this.recovering||=5}if(this.recovering&&r){let e=this.stoppedAt!=null&&r[0].pos>this.stoppedAt?r[0]:this.runRecovery(r,i,n);if(e)return fb&&console.log(`Force-finish `+this.stackID(e)),this.stackToTree(e.forceAll())}if(this.recovering){let e=this.recovering==1?1:this.recovering*3;if(n.length>e)for(n.sort((e,t)=>t.score-e.score);n.length>e;)n.pop();n.some(e=>e.reducePos>t)&&this.recovering--}else if(n.length>1){outer:for(let e=0;e<n.length-1;e++){let t=n[e];for(let r=e+1;r<n.length;r++){let i=n[r];if(t.sameState(i)||t.buffer.length>500&&i.buffer.length>500){if((t.score-i.score||t.buffer.length-i.buffer.length)>0)n.splice(r--,1);else{n.splice(e--,1);continue outer}}}}n.length>12&&(n.sort((e,t)=>t.score-e.score),n.splice(12,n.length-12))}this.minStackPos=n[0].pos;for(let e=1;e<n.length;e++)n[e].pos<this.minStackPos&&(this.minStackPos=n[e].pos);return null}stopAt(e){if(this.stoppedAt!=null&&this.stoppedAt<e)throw RangeError(`Can't move stoppedAt forward`);this.stoppedAt=e}tryReuse(e,t,n,r){if(!n)return null;let i=e.curContext&&e.curContext.tracker.strict,a=i?e.curContext.hash:0;for(;n;){let o=this.parser.nodeSet.types[n.type.id]==n.type?this.parser.getGoto(e.state,n.type.id):-1;if(o>-1&&n.length&&(!i||(n.prop(G.contextHash)||0)==a))return e.useNode(n,o,t),n;if(n.children.length==0||n.positions[0]>0)break;let s=n.children[0];if(s instanceof q&&(!r||s.type.id>=this.parser.minRepeatTerm))n=s;else break}return null}advanceStack(e,t,n){let r=e.pos,{parser:i}=this,a=fb?this.stackID(e)+` -> `:``;if(this.stoppedAt!=null&&r>this.stoppedAt)return e.forceReduce()?e:null;if(this.fragments){let t=e.reducePos<r&&e.buffer.length&&e.buffer[e.buffer.length-2]<=e.reducePos&&this.fragments.lastRepeatPos==e.reducePos&&this.tryReuse(e,e.reducePos,this.fragments.lastRepeat,!0)||this.tryReuse(e,r,this.fragments.nodeAt(r),!1);if(t)return fb&&console.log(a+this.stackID(e)+` (via reuse of ${i.getName(t.type.id)})`),!0}let o=i.stateSlot(e.state,4);if(o>0)return e.reduce(o),fb&&console.log(a+this.stackID(e)+` (via always-reduce ${i.getName(o&65535)})`),!0;if(e.stack.length>=8400)for(;e.stack.length>6e3&&e.forceReduce(););let s=this.tokens.getActions(e);for(let o=0;o<s.length;){let c=s[o++],l=s[o++],u=s[o++],d=o==s.length||!n,f=d?e:e.split(),p=this.tokens.mainToken;if(f.apply(c,l,p?p.start:f.pos,u),fb&&console.log(a+this.stackID(f)+` (via ${c&65536?`reduce of ${i.getName(c&65535)}`:`shift`} for ${i.getName(l)} @ ${r}${f==e?``:`, split`})`),d)return!0;f.pos>r?t.push(f):n.push(f)}return!1}advanceFully(e,t){let n=e.pos;for(;;){if(!this.advanceStack(e,null,null))return!1;if(e.pos>n)return vb(e,t),!0}}runRecovery(e,t,n){let r=null,i=!1;for(let a=0;a<e.length;a++){let o=e[a],s=t[a<<1],c=t[(a<<1)+1],l=fb?this.stackID(o)+` -> `:``;if(o.deadEnd&&(i||(i=!0,o.restart(),fb&&console.log(l+this.stackID(o)+` (restarted)`),this.advanceFully(o,n))))continue;let u=o.split(),d=l;for(let e=0;e<10&&u.forceReduce()&&(fb&&console.log(d+this.stackID(u)+` (via force-reduce)`),!this.advanceFully(u,n));e++)fb&&(d=this.stackID(u)+` -> `);for(let e of o.recoverByInsert(s))fb&&console.log(l+this.stackID(e)+` (via recover-insert)`),this.advanceFully(e,n);this.stream.end>o.pos?(c==o.pos&&(c++,s=0),o.recoverByDelete(s,c),fb&&console.log(l+this.stackID(o)+` (via recover-delete ${this.parser.getName(s)})`),vb(o,n)):(!r||r.score<u.score)&&(r=u)}return r}stackToTree(e){return e.close(),q.build({buffer:tb.create(e),nodeSet:this.parser.nodeSet,topID:this.topTerm,maxBufferLength:this.parser.bufferLength,reused:this.reused,start:this.ranges[0].from,length:e.pos-this.ranges[0].from,minRepeatType:this.parser.minRepeatTerm})}stackID(e){let t=(pb||=new WeakMap).get(e);return t||pb.set(e,t=String.fromCodePoint(this.nextStackID++)),t+e}};function vb(e,t){for(let n=0;n<t.length;n++){let r=t[n];if(r.pos==e.pos&&r.sameState(e)){t[n].score<e.score&&(t[n]=e);return}}t.push(e)}var yb=class{constructor(e,t,n){this.source=e,this.flags=t,this.disabled=n}allows(e){return!this.disabled||this.disabled[e]==0}},bb=e=>e,xb=class{constructor(e){this.start=e.start,this.shift=e.shift||bb,this.reduce=e.reduce||bb,this.reuse=e.reuse||bb,this.hash=e.hash||(()=>0),this.strict=e.strict!==!1}},Sb=class e extends zd{constructor(e){if(super(),this.wrappers=[],e.version!=14)throw RangeError(`Parser version (${e.version}) doesn't match runtime version (14)`);let t=e.nodeNames.split(` `);this.minRepeatTerm=t.length;for(let n=0;n<e.repeatNodeCount;n++)t.push(``);let n=Object.keys(e.topRules).map(t=>e.topRules[t][1]),r=[];for(let e=0;e<t.length;e++)r.push([]);function i(e,t,n){r[e].push([t,t.deserialize(String(n))])}if(e.nodeProps)for(let t of e.nodeProps){let e=t[0];typeof e==`string`&&(e=G[e]);for(let n=1;n<t.length;){let r=t[n++];if(r>=0)i(r,e,t[n++]);else{let a=t[n+-r];for(let o=-r;o>0;o--)i(t[n++],e,a);n++}}}this.nodeSet=new hd(t.map((t,i)=>md.define({name:i>=this.minRepeatTerm?void 0:t,id:i,props:r[i],top:n.indexOf(i)>-1,error:i==0,skipped:e.skippedNodes&&e.skippedNodes.indexOf(i)>-1}))),e.propSources&&(this.nodeSet=this.nodeSet.extend(...e.propSources)),this.strict=!1,this.bufferLength=ld;let a=nb(e.tokenData);this.context=e.context,this.specializerSpecs=e.specialized||[],this.specialized=new Uint16Array(this.specializerSpecs.length);for(let e=0;e<this.specializerSpecs.length;e++)this.specialized[e]=this.specializerSpecs[e].term;this.specializers=this.specializerSpecs.map(Tb),this.states=nb(e.states,Uint32Array),this.data=nb(e.stateData),this.goto=nb(e.goto),this.maxTerm=e.maxTerm,this.tokenizers=e.tokenizers.map(e=>typeof e==`number`?new ob(a,e):e),this.topRules=e.topRules,this.dialects=e.dialects||{},this.dynamicPrecedences=e.dynamicPrecedences||null,this.tokenPrecTable=e.tokenPrec,this.termNames=e.termNames||null,this.maxNode=this.nodeSet.types.length-1,this.dialect=this.parseDialect(),this.top=this.topRules[Object.keys(this.topRules)[0]]}createParse(e,t,n){let r=new _b(this,e,t,n);for(let i of this.wrappers)r=i(r,e,t,n);return r}getGoto(e,t,n=!1){let r=this.goto;if(t>=r[0])return-1;for(let i=r[t+1];;){let t=r[i++],a=t&1,o=r[i++];if(a&&n)return o;for(let n=i+(t>>1);i<n;i++)if(r[i]==e)return o;if(a)return-1}}hasAction(e,t){let n=this.data;for(let r=0;r<2;r++)for(let i=this.stateSlot(e,r?2:1),a;;i+=3){if((a=n[i])==65535){if(n[i+1]==1)a=n[i=Cb(n,i+2)];else if(n[i+1]==2)return Cb(n,i+2);else break}if(a==t||a==0)return Cb(n,i+1)}return 0}stateSlot(e,t){return this.states[e*6+t]}stateFlag(e,t){return(this.stateSlot(e,0)&t)>0}validAction(e,t){return!!this.allActions(e,e=>e==t||null)}allActions(e,t){let n=this.stateSlot(e,4),r=n?t(n):void 0;for(let n=this.stateSlot(e,1);r==null;n+=3){if(this.data[n]==65535){if(this.data[n+1]==1)n=Cb(this.data,n+2);else break}r=t(Cb(this.data,n+1))}return r}nextStates(e){let t=[];for(let n=this.stateSlot(e,1);;n+=3){if(this.data[n]==65535){if(this.data[n+1]==1)n=Cb(this.data,n+2);else break}if(!(this.data[n+2]&1)){let e=this.data[n+1];t.some((t,n)=>n&1&&t==e)||t.push(this.data[n],e)}}return t}configure(t){let n=Object.assign(Object.create(e.prototype),this);if(t.props&&(n.nodeSet=this.nodeSet.extend(...t.props)),t.top){let e=this.topRules[t.top];if(!e)throw RangeError(`Invalid top rule name ${t.top}`);n.top=e}return t.tokenizers&&(n.tokenizers=this.tokenizers.map(e=>{let n=t.tokenizers.find(t=>t.from==e);return n?n.to:e})),t.specializers&&(n.specializers=this.specializers.slice(),n.specializerSpecs=this.specializerSpecs.map((e,r)=>{let i=t.specializers.find(t=>t.from==e.external);if(!i)return e;let a=Object.assign(Object.assign({},e),{external:i.to});return n.specializers[r]=Tb(a),a})),t.contextTracker&&(n.context=t.contextTracker),t.dialect&&(n.dialect=this.parseDialect(t.dialect)),t.strict!=null&&(n.strict=t.strict),t.wrap&&(n.wrappers=n.wrappers.concat(t.wrap)),t.bufferLength!=null&&(n.bufferLength=t.bufferLength),n}hasWrappers(){return this.wrappers.length>0}getName(e){return this.termNames?this.termNames[e]:String(e<=this.maxNode&&this.nodeSet.types[e].name||e)}get eofTerm(){return this.maxNode+1}get topNode(){return this.nodeSet.types[this.top[1]]}dynamicPrecedence(e){let t=this.dynamicPrecedences;return t==null?0:t[e]||0}parseDialect(e){let t=Object.keys(this.dialects),n=t.map(()=>!1);if(e)for(let r of e.split(` `)){let e=t.indexOf(r);e>=0&&(n[e]=!0)}let r=null;for(let e=0;e<t.length;e++)if(!n[e])for(let n=this.dialects[t[e]],i;(i=this.data[n++])!=65535;)(r||=new Uint8Array(this.maxTerm+1))[i]=1;return new yb(e,n,r)}static deserialize(t){return new e(t)}};function Cb(e,t){return e[t]|e[t+1]<<16}function wb(e){let t=null;for(let n of e){let e=n.p.stoppedAt;(n.pos==n.p.stream.end||e!=null&&n.pos>e)&&n.p.parser.stateFlag(n.state,2)&&(!t||t.score<n.score)&&(t=n)}return t}function Tb(e){if(e.external){let t=+!!e.extend;return(n,r)=>e.external(n,r)<<1|t}return e.get}var Eb=1,Db=194,Ob=195,kb=196,Ab=197,jb=198,Mb=199,Nb=200,Pb=2,Fb=3,Ib=201,Lb=24,Rb=25,zb=49,Bb=50,Vb=55,Hb=56,Ub=57,Wb=59,Gb=60,Kb=61,qb=62,Jb=63,Yb=65,Xb=238,Zb=71,Qb=241,$b=242,ex=243,tx=244,nx=245,rx=246,ix=247,ax=248,ox=72,sx=249,cx=250,lx=251,ux=252,dx=253,fx=254,px=255,mx=256,hx=73,gx=77,_x=263,vx=112,yx=130,bx=151,xx=152,Sx=155,Cx=10,wx=13,Tx=32,Ex=9,Dx=35,Ox=40,kx=46,Ax=123,jx=125,Mx=39,Nx=34,Px=92,Fx=111,Ix=120,Lx=78,Rx=117,zx=85,Bx=new Set([Rb,zb,Bb,_x,Yb,yx,Hb,Ub,Xb,qb,Jb,ox,hx,gx,Gb,Kb,bx,xx,Sx,vx]);function Vx(e){return e==Cx||e==wx}function Hx(e){return e>=48&&e<=57||e>=65&&e<=70||e>=97&&e<=102}var Ux=new cb((e,t)=>{let n;if(e.next<0)e.acceptToken(Mb);else if(t.context.flags&Gx)Vx(e.next)&&e.acceptToken(jb,1);else if(((n=e.peek(-1))<0||Vx(n))&&t.canShift(Ab)){let t=0;for(;e.next==Tx||e.next==Ex;)e.advance(),t++;(e.next==Cx||e.next==wx||e.next==Dx)&&e.acceptToken(Ab,-t)}else Vx(e.next)&&e.acceptToken(kb,1)},{contextual:!0}),Wx=new cb((e,t)=>{let n=t.context;if(n.flags)return;let r=e.peek(-1);if(r==Cx||r==wx){let t=0,r=0;for(;;){if(e.next==Tx)t++;else if(e.next==Ex)t+=8-t%8;else break;e.advance(),r++}t!=n.indent&&e.next!=Cx&&e.next!=wx&&e.next!=Dx&&(t<n.indent?e.acceptToken(Ob,-r):e.acceptToken(Db))}}),Gx=1,Kx=2,qx=4,Jx=8,Yx=16,Xx=32;function Zx(e,t,n){this.parent=e,this.indent=t,this.flags=n,this.hash=(e?e.hash+e.hash<<8:0)+t+(t<<4)+n+(n<<6)}var Qx=new Zx(null,0,0);function $x(e){let t=0;for(let n=0;n<e.length;n++)t+=e.charCodeAt(n)==Ex?8-t%8:1;return t}var eS=new Map([[Qb,0],[$b,qx],[ex,Jx],[tx,12],[nx,Yx],[rx,20],[ix,24],[ax,28],[sx,Xx],[cx,36],[lx,40],[ux,44],[dx,48],[fx,52],[px,56],[mx,60]].map(([e,t])=>[e,t|Kx])),tS=new xb({start:Qx,reduce(e,t,n,r){return e.flags&Gx&&Bx.has(t)||(t==Zb||t==ox)&&e.flags&Kx?e.parent:e},shift(e,t,n,r){return t==Db?new Zx(e,$x(r.read(r.pos,n.pos)),0):t==Ob?e.parent:t==Lb||t==Vb||t==Wb||t==Fb?new Zx(e,0,Gx):eS.has(t)?new Zx(e,0,eS.get(t)|e.flags&Gx):e},hash(e){return e.hash}}),nS=new cb(e=>{for(let t=0;t<5;t++){if(e.next!=`print`.charCodeAt(t))return;e.advance()}if(!/\w/.test(String.fromCharCode(e.next)))for(let t=0;;t++){let n=e.peek(t);if(n!=Tx&&n!=Ex){n!=Ox&&n!=kx&&n!=Cx&&n!=wx&&n!=Dx&&e.acceptToken(Eb);return}}}),rS=new cb((e,t)=>{let{flags:n}=t.context,r=n&qx?Nx:Mx,i=(n&Jx)>0,a=!(n&Yx),o=(n&Xx)>0,s=e.pos;for(;!(e.next<0);)if(o&&e.next==Ax){if(e.peek(1)==Ax)e.advance(2);else{if(e.pos==s){e.acceptToken(Fb,1);return}break}}else if(a&&e.next==Px){if(e.pos==s){e.advance();let t=e.next;t>=0&&(e.advance(),iS(e,t)),e.acceptToken(Pb);return}break}else if(e.next==Px&&!a&&e.peek(1)>-1)e.advance(2);else if(e.next==r&&(!i||e.peek(1)==r&&e.peek(2)==r)){if(e.pos==s){e.acceptToken(Ib,i?3:1);return}break}else if(e.next==Cx){if(i)e.advance();else if(e.pos==s){e.acceptToken(Ib);return}break}else e.advance();e.pos>s&&e.acceptToken(Nb)});function iS(e,t){if(t==Fx)for(let t=0;t<2&&e.next>=48&&e.next<=55;t++)e.advance();else if(t==Ix)for(let t=0;t<2&&Hx(e.next);t++)e.advance();else if(t==Rx)for(let t=0;t<4&&Hx(e.next);t++)e.advance();else if(t==zx)for(let t=0;t<8&&Hx(e.next);t++)e.advance();else if(t==Lx&&e.next==Ax){for(e.advance();e.next>=0&&e.next!=jx&&e.next!=Mx&&e.next!=Nx&&e.next!=Cx;)e.advance();e.next==jx&&e.advance()}}var aS=qd({'async "*" "**" FormatConversion FormatSpec':Y.modifier,"for while if elif else try except finally return raise break continue with pass assert await yield match case":Y.controlKeyword,"in not and or is del":Y.operatorKeyword,"from def class global nonlocal lambda":Y.definitionKeyword,import:Y.moduleKeyword,"with as print":Y.keyword,Boolean:Y.bool,None:Y.null,VariableName:Y.variableName,"CallExpression/VariableName":Y.function(Y.variableName),"FunctionDefinition/VariableName":Y.function(Y.definition(Y.variableName)),"ClassDefinition/VariableName":Y.definition(Y.className),PropertyName:Y.propertyName,"CallExpression/MemberExpression/PropertyName":Y.function(Y.propertyName),Comment:Y.lineComment,Number:Y.number,String:Y.string,FormatString:Y.special(Y.string),Escape:Y.escape,UpdateOp:Y.updateOperator,"ArithOp!":Y.arithmeticOperator,BitOp:Y.bitwiseOperator,CompareOp:Y.compareOperator,AssignOp:Y.definitionOperator,Ellipsis:Y.punctuation,At:Y.meta,"( )":Y.paren,"[ ]":Y.squareBracket,"{ }":Y.brace,".":Y.derefOperator,", ;":Y.separator}),oS={__proto__:null,await:44,or:54,and:56,in:60,not:62,is:64,if:70,else:72,lambda:76,yield:94,from:96,async:102,for:104,None:162,True:164,False:164,del:178,pass:182,break:186,continue:190,return:194,raise:202,import:206,as:208,global:212,nonlocal:214,assert:218,type:223,elif:236,while:240,try:246,except:248,finally:250,with:254,def:258,class:268,match:279,case:285},sS=Sb.deserialize({version:14,states:"##jQ`QeOOP$}OSOOO&WQtO'#HUOOQS'#Co'#CoOOQS'#Cp'#CpO'vQdO'#CnO*UQtO'#HTOOQS'#HU'#HUOOQS'#DU'#DUOOQS'#HT'#HTO*rQdO'#D_O+VQdO'#DfO+gQdO'#DjO+zOWO'#DuO,VOWO'#DvO.[QtO'#GuOOQS'#Gu'#GuO'vQdO'#GtO0ZQtO'#GtOOQS'#Eb'#EbO0rQdO'#EcOOQS'#Gs'#GsO0|QdO'#GrOOQV'#Gr'#GrO1XQdO'#FYOOQS'#G^'#G^O1^QdO'#FXOOQV'#IS'#ISOOQV'#Gq'#GqOOQV'#Fq'#FqQ`QeOOO'vQdO'#CqO1lQdO'#C}O1sQdO'#DRO2RQdO'#HYO2cQtO'#EVO'vQdO'#EWOOQS'#EY'#EYOOQS'#E['#E[OOQS'#E^'#E^O2wQdO'#E`O3_QdO'#EdO3rQdO'#EfO3zQtO'#EfO1XQdO'#EiO0rQdO'#ElO1XQdO'#EnO0rQdO'#EtO0rQdO'#EwO4VQdO'#EyO4^QdO'#FOO4iQdO'#EzO0rQdO'#FOO1XQdO'#FQO1XQdO'#FVO4nQdO'#F[P4uOdO'#GpPOOO)CBd)CBdOOQS'#Ce'#CeOOQS'#Cf'#CfOOQS'#Cg'#CgOOQS'#Ch'#ChOOQS'#Ci'#CiOOQS'#Cj'#CjOOQS'#Cl'#ClO'vQdO,59OO'vQdO,59OO'vQdO,59OO'vQdO,59OO'vQdO,59OO'vQdO,59OO5TQdO'#DoOOQS,5:Y,5:YO5hQdO'#HdOOQS,5:],5:]O5uQ!fO,5:]O5zQtO,59YO1lQdO,59bO1lQdO,59bO1lQdO,59bO8jQdO,59bO8oQdO,59bO8vQdO,59jO8}QdO'#HTO:TQdO'#HSOOQS'#HS'#HSOOQS'#D['#D[O:lQdO,59aO'vQdO,59aO:zQdO,59aOOQS,59y,59yO;PQdO,5:RO'vQdO,5:ROOQS,5:Q,5:QO;_QdO,5:QO;dQdO,5:XO'vQdO,5:XO'vQdO,5:VOOQS,5:U,5:UO;uQdO,5:UO;zQdO,5:WOOOW'#Fy'#FyO<POWO,5:aOOQS,5:a,5:aO<[QdO'#HwOOOW'#Dw'#DwOOOW'#Fz'#FzO<lOWO,5:bOOQS,5:b,5:bOOQS'#F}'#F}O<zQtO,5:iO?lQtO,5=`O@VQ#xO,5=`O@vQtO,5=`OOQS,5:},5:}OA_QeO'#GWOBqQdO,5;^OOQV,5=^,5=^OB|QtO'#IPOCkQdO,5;tOOQS-E:[-E:[OOQV,5;s,5;sO4dQdO'#FQOOQV-E9o-E9oOCsQtO,59]OEzQtO,59iOFeQdO'#HVOFpQdO'#HVO1XQdO'#HVOF{QdO'#DTOGTQdO,59mOGYQdO'#HZO'vQdO'#HZO0rQdO,5=tOOQS,5=t,5=tO0rQdO'#EROOQS'#ES'#ESOGwQdO'#GPOHXQdO,58|OHXQdO,58|O*xQdO,5:oOHgQtO'#H]OOQS,5:r,5:rOOQS,5:z,5:zOHzQdO,5;OOI]QdO'#IOO1XQdO'#H}OOQS,5;Q,5;QOOQS'#GT'#GTOIqQtO,5;QOJPQdO,5;QOJUQdO'#IQOOQS,5;T,5;TOJdQdO'#H|OOQS,5;W,5;WOJuQdO,5;YO4iQdO,5;`O4iQdO,5;cOJ}QtO'#ITO'vQdO'#ITOKXQdO,5;eO4VQdO,5;eO0rQdO,5;jO1XQdO,5;lOK^QeO'#EuOLjQgO,5;fO!!kQdO'#IUO4iQdO,5;jO!!vQdO,5;lO!#OQdO,5;qO!#ZQtO,5;vO'vQdO,5;vPOOO,5=[,5=[P!#bOSO,5=[P!#jOdO,5=[O!&bQtO1G.jO!&iQtO1G.jO!)YQtO1G.jO!)dQtO1G.jO!+}QtO1G.jO!,bQtO1G.jO!,uQdO'#HcO!-TQtO'#GuO0rQdO'#HcO!-_QdO'#HbOOQS,5:Z,5:ZO!-gQdO,5:ZO!-lQdO'#HeO!-wQdO'#HeO!.[QdO,5>OOOQS'#Ds'#DsOOQS1G/w1G/wOOQS1G.|1G.|O!/[QtO1G.|O!/cQtO1G.|O1lQdO1G.|O!0OQdO1G/UOOQS'#DZ'#DZO0rQdO,59tOOQS1G.{1G.{O!0VQdO1G/eO!0gQdO1G/eO!0oQdO1G/fO'vQdO'#H[O!0tQdO'#H[O!0yQtO1G.{O!1ZQdO,59iO!2aQdO,5=zO!2qQdO,5=zO!2yQdO1G/mO!3OQtO1G/mOOQS1G/l1G/lO!3`QdO,5=uO!4VQdO,5=uO0rQdO1G/qO!4tQdO1G/sO!4yQtO1G/sO!5ZQtO1G/qOOQS1G/p1G/pOOQS1G/r1G/rOOOW-E9w-E9wOOQS1G/{1G/{O!5kQdO'#HxO0rQdO'#HxO!5|QdO,5>cOOOW-E9x-E9xOOQS1G/|1G/|OOQS-E9{-E9{O!6[Q#xO1G2zO!6{QtO1G2zO'vQdO,5<jOOQS,5<j,5<jOOQS-E9|-E9|OOQS,5<r,5<rOOQS-E:U-E:UOOQV1G0x1G0xO1XQdO'#GRO!7dQtO,5>kOOQS1G1`1G1`O!8RQdO1G1`OOQS'#DV'#DVO0rQdO,5=qOOQS,5=q,5=qO!8WQdO'#FrO!8cQdO,59oO!8kQdO1G/XO!8uQtO,5=uOOQS1G3`1G3`OOQS,5:m,5:mO!9fQdO'#GtOOQS,5<k,5<kOOQS-E9}-E9}O!9wQdO1G.hOOQS1G0Z1G0ZO!:VQdO,5=wO!:gQdO,5=wO0rQdO1G0jO0rQdO1G0jO!:xQdO,5>jO!;ZQdO,5>jO1XQdO,5>jO!;lQdO,5>iOOQS-E:R-E:RO!;qQdO1G0lO!;|QdO1G0lO!<RQdO,5>lO!<aQdO,5>lO!<oQdO,5>hO!=VQdO,5>hO!=hQdO'#EpO0rQdO1G0tO!=sQdO1G0tO!=xQgO1G0zO!AvQgO1G0}O!EqQdO,5>oO!E{QdO,5>oO!FTQtO,5>oO0rQdO1G1PO!F_QdO1G1PO4iQdO1G1UO!!vQdO1G1WOOQV,5;a,5;aO!FdQfO,5;aO!FiQgO1G1QO!JjQdO'#GZO4iQdO1G1QO4iQdO1G1QO!JzQdO,5>pO!KXQdO,5>pO1XQdO,5>pOOQV1G1U1G1UO!KaQdO'#FSO!KrQ!fO1G1WO!KzQdO1G1WOOQV1G1]1G1]O4iQdO1G1]O!LPQdO1G1]O!LXQdO'#F^OOQV1G1b1G1bO!#ZQtO1G1bPOOO1G2v1G2vP!L^OSO1G2vOOQS,5=},5=}OOQS'#Dp'#DpO0rQdO,5=}O!LfQdO,5=|O!LyQdO,5=|OOQS1G/u1G/uO!MRQdO,5>PO!McQdO,5>PO!MkQdO,5>PO!NOQdO,5>PO!N`QdO,5>POOQS1G3j1G3jOOQS7+$h7+$hO!8kQdO7+$pO#!RQdO1G.|O#!YQdO1G.|OOQS1G/`1G/`OOQS,5<`,5<`O'vQdO,5<`OOQS7+%P7+%PO#!aQdO7+%POOQS-E9r-E9rOOQS7+%Q7+%QO#!qQdO,5=vO'vQdO,5=vOOQS7+$g7+$gO#!vQdO7+%PO##OQdO7+%QO##TQdO1G3fOOQS7+%X7+%XO##eQdO1G3fO##mQdO7+%XOOQS,5<_,5<_O'vQdO,5<_O##rQdO1G3aOOQS-E9q-E9qO#$iQdO7+%]OOQS7+%_7+%_O#$wQdO1G3aO#%fQdO7+%_O#%kQdO1G3gO#%{QdO1G3gO#&TQdO7+%]O#&YQdO,5>dO#&sQdO,5>dO#&sQdO,5>dOOQS'#Dx'#DxO#'UO&jO'#DzO#'aO`O'#HyOOOW1G3}1G3}O#'fQdO1G3}O#'nQdO1G3}O#'yQ#xO7+(fO#(jQtO1G2UP#)TQdO'#GOOOQS,5<m,5<mOOQS-E:P-E:POOQS7+&z7+&zOOQS1G3]1G3]OOQS,5<^,5<^OOQS-E9p-E9pOOQS7+$s7+$sO#)bQdO,5=`O#){QdO,5=`O#*^QtO,5<aO#*qQdO1G3cOOQS-E9s-E9sOOQS7+&U7+&UO#+RQdO7+&UO#+aQdO,5<nO#+uQdO1G4UOOQS-E:Q-E:QO#,WQdO1G4UOOQS1G4T1G4TOOQS7+&W7+&WO#,iQdO7+&WOOQS,5<p,5<pO#,tQdO1G4WOOQS-E:S-E:SOOQS,5<l,5<lO#-SQdO1G4SOOQS-E:O-E:OO1XQdO'#EqO#-jQdO'#EqO#-uQdO'#IRO#-}QdO,5;[OOQS7+&`7+&`O0rQdO7+&`O#.SQgO7+&fO!JmQdO'#GXO4iQdO7+&fO4iQdO7+&iO#2QQtO,5<tO'vQdO,5<tO#2[QdO1G4ZOOQS-E:W-E:WO#2fQdO1G4ZO4iQdO7+&kO0rQdO7+&kOOQV7+&p7+&pO!KrQ!fO7+&rO!KzQdO7+&rO`QeO1G0{OOQV-E:X-E:XO4iQdO7+&lO4iQdO7+&lOOQV,5<u,5<uO#2nQdO,5<uO!JmQdO,5<uOOQV7+&l7+&lO#2yQgO7+&lO#6tQdO,5<vO#7PQdO1G4[OOQS-E:Y-E:YO#7^QdO1G4[O#7fQdO'#IWO#7tQdO'#IWO1XQdO'#IWOOQS'#IW'#IWO#8PQdO'#IVOOQS,5;n,5;nO#8XQdO,5;nO0rQdO'#FUOOQV7+&r7+&rO4iQdO7+&rOOQV7+&w7+&wO4iQdO7+&wO#8^QfO,5;xOOQV7+&|7+&|POOO7+(b7+(bO#8cQdO1G3iOOQS,5<c,5<cO#8qQdO1G3hOOQS-E9u-E9uO#9UQdO,5<dO#9aQdO,5<dO#9tQdO1G3kOOQS-E9v-E9vO#:UQdO1G3kO#:^QdO1G3kO#:nQdO1G3kO#:UQdO1G3kOOQS<<H[<<H[O#:yQtO1G1zOOQS<<Hk<<HkP#;WQdO'#FtO8vQdO1G3bO#;eQdO1G3bO#;jQdO<<HkOOQS<<Hl<<HlO#;zQdO7+)QOOQS<<Hs<<HsO#<[QtO1G1yP#<{QdO'#FsO#=YQdO7+)RO#=jQdO7+)RO#=rQdO<<HwO#=wQdO7+({OOQS<<Hy<<HyO#>nQdO,5<bO'vQdO,5<bOOQS-E9t-E9tOOQS<<Hw<<HwOOQS,5<g,5<gO0rQdO,5<gO#>sQdO1G4OOOQS-E9y-E9yO#?^QdO1G4OO<[QdO'#H{OOOO'#D{'#D{OOOO'#F|'#F|O#?oO&jO,5:fOOOW,5>e,5>eOOOW7+)i7+)iO#?zQdO7+)iO#@SQdO1G2zO#@mQdO1G2zP'vQdO'#FuO0rQdO<<IpO1XQdO1G2YP1XQdO'#GSO#AOQdO7+)pO#AaQdO7+)pOOQS<<Ir<<IrP1XQdO'#GUP0rQdO'#GQOOQS,5;],5;]O#ArQdO,5>mO#BQQdO,5>mOOQS1G0v1G0vOOQS<<Iz<<IzOOQV-E:V-E:VO4iQdO<<JQOOQV,5<s,5<sO4iQdO,5<sOOQV<<JQ<<JQOOQV<<JT<<JTO#BYQtO1G2`P#BdQdO'#GYO#BkQdO7+)uO#BuQgO<<JVO4iQdO<<JVOOQV<<J^<<J^O4iQdO<<J^O!KrQ!fO<<J^O#FpQgO7+&gOOQV<<JW<<JWO#FzQgO<<JWOOQV1G2a1G2aO1XQdO1G2aO#JuQdO1G2aO4iQdO<<JWO1XQdO1G2bP0rQdO'#G[O#KQQdO7+)vO#K_QdO7+)vOOQS'#FT'#FTO0rQdO,5>rO#KgQdO,5>rO#KrQdO,5>rO#K}QdO,5>qO#L`QdO,5>qOOQS1G1Y1G1YOOQS,5;p,5;pOOQV<<Jc<<JcO#LhQdO1G1dOOQS7+)T7+)TP#LmQdO'#FwO#L}QdO1G2OO#MbQdO1G2OO#MrQdO1G2OP#M}QdO'#FxO#N[QdO7+)VO#NlQdO7+)VO#NlQdO7+)VO#NtQdO7+)VO$ UQdO7+(|O8vQdO7+(|OOQSAN>VAN>VO$ oQdO<<LmOOQSAN>cAN>cO0rQdO1G1|O$!PQtO1G1|P$!ZQdO'#FvOOQS1G2R1G2RP$!hQdO'#F{O$!uQdO7+)jO$#`QdO,5>gOOOO-E9z-E9zOOOW<<MT<<MTO$#nQdO7+(fOOQSAN?[AN?[OOQS7+'t7+'tO$$XQdO<<M[OOQS,5<q,5<qO$$jQdO1G4XOOQS-E:T-E:TOOQVAN?lAN?lOOQV1G2_1G2_O4iQdOAN?qO$$xQgOAN?qOOQVAN?xAN?xO4iQdOAN?xOOQV<<JR<<JRO4iQdOAN?rO4iQdO7+'{OOQV7+'{7+'{O1XQdO7+'{OOQVAN?rAN?rOOQS7+'|7+'|O$(sQdO<<MbOOQS1G4^1G4^O0rQdO1G4^OOQS,5<w,5<wO$)QQdO1G4]OOQS-E:Z-E:ZOOQU'#G_'#G_O$)cQfO7+'OO$)nQdO'#F_O$*uQdO7+'jO$+VQdO7+'jOOQS7+'j7+'jO$+bQdO<<LqO$+rQdO<<LqO$+rQdO<<LqO$+zQdO'#H^OOQS<<Lh<<LhO$,UQdO<<LhOOQS7+'h7+'hOOQS'#D|'#D|OOOO1G4R1G4RO$,oQdO1G4RO$,wQdO1G4RP!=hQdO'#GVOOQVG25]G25]O4iQdOG25]OOQVG25dG25dOOQVG25^G25^OOQV<<Kg<<KgO4iQdO<<KgOOQS7+)x7+)xP$-SQdO'#G]OOQU-E:]-E:]OOQV<<Jj<<JjO$-vQtO'#FaOOQS'#Fc'#FcO$.WQdO'#FbO$.xQdO'#FbOOQS'#Fb'#FbO$.}QdO'#IYO$)nQdO'#FiO$)nQdO'#FiO$/fQdO'#FjO$)nQdO'#FkO$/mQdO'#IZOOQS'#IZ'#IZO$0[QdO,5;yOOQS<<KU<<KUO$0dQdO<<KUO$0tQdOANB]O$1UQdOANB]O$1^QdO'#H_OOQS'#H_'#H_O1sQdO'#DcO$1wQdO,5=xOOQSANBSANBSOOOO7+)m7+)mO$2`QdO7+)mOOQVLD*wLD*wOOQVANARANARO5uQ!fO'#GaO$2hQtO,5<SO$)nQdO'#FmOOQS,5<W,5<WOOQS'#Fd'#FdO$3YQdO,5;|O$3_QdO,5;|OOQS'#Fg'#FgO$)nQdO'#G`O$4PQdO,5<QO$4kQdO,5>tO$4{QdO,5>tO1XQdO,5<PO$5^QdO,5<TO$5cQdO,5<TO$)nQdO'#I[O$5hQdO'#I[O$5mQdO,5<UOOQS,5<V,5<VO0rQdO'#FpOOQU1G1e1G1eO4iQdO1G1eOOQSAN@pAN@pO$5rQdOG27wO$6SQdO,59}OOQS1G3d1G3dOOOO<<MX<<MXOOQS,5<{,5<{OOQS-E:_-E:_O$6XQtO'#FaO$6`QdO'#I]O$6nQdO'#I]O$6vQdO,5<XOOQS1G1h1G1hO$6{QdO1G1hO$7QQdO,5<zOOQS-E:^-E:^O$7lQdO,5=OO$8TQdO1G4`OOQS-E:b-E:bOOQS1G1k1G1kOOQS1G1o1G1oO$8eQdO,5>vO$)nQdO,5>vOOQS1G1p1G1pOOQS,5<[,5<[OOQU7+'P7+'PO$+zQdO1G/iO$)nQdO,5<YO$8sQdO,5>wO$8zQdO,5>wOOQS1G1s1G1sOOQS7+'S7+'SP$)nQdO'#GdO$9SQdO1G4bO$9^QdO1G4bO$9fQdO1G4bOOQS7+%T7+%TO$9tQdO1G1tO$:SQtO'#FaO$:ZQdO,5<}OOQS,5<},5<}O$:iQdO1G4cOOQS-E:a-E:aO$)nQdO,5<|O$:pQdO,5<|O$:uQdO7+)|OOQS-E:`-E:`O$;PQdO7+)|O$)nQdO,5<ZP$)nQdO'#GcO$;XQdO1G2hO$)nQdO1G2hP$;gQdO'#GbO$;nQdO<<MhO$;xQdO1G1uO$<WQdO7+(SO8vQdO'#C}O8vQdO,59bO8vQdO,59bO8vQdO,59bO$<fQtO,5=`O8vQdO1G.|O0rQdO1G/XO0rQdO7+$pP$<yQdO'#GOO'vQdO'#GtO$=WQdO,59bO$=]QdO,59bO$=dQdO,59mO$=iQdO1G/UO1sQdO'#DRO8vQdO,59j",stateData:"$>S~O%cOS%^OSSOS%]PQ~OPdOVaOfoOhYOopOs!POvqO!PrO!Q{O!T!SO!U!RO!XZO!][O!h`O!r`O!s`O!t`O!{tO!}uO#PvO#RwO#TxO#XyO#ZzO#^|O#_|O#a}O#c!OO#l!QO#o!TO#s!UO#u!VO#z!WO#}hO$P!XO%oRO%pRO%tSO%uWO&Z]O&[]O&]]O&^]O&_]O&`]O&a]O&b]O&c^O&d^O&e^O&f^O&g^O&h^O&i^O&j^O~O%]!YO~OV!aO_!aOa!bOh!iO!X!kO!f!mO%j![O%k!]O%l!^O%m!_O%n!_O%o!`O%p!`O%q!aO%r!aO%s!aO~Ok%xXl%xXm%xXn%xXo%xXp%xXs%xXz%xX{%xX!x%xX#g%xX%[%xX%_%xX%z%xXg%xX!T%xX!U%xX%{%xX!W%xX![%xX!Q%xX#[%xXt%xX!m%xX~P%SOfoOhYO!XZO!][O!h`O!r`O!s`O!t`O%oRO%pRO%tSO%uWO&Z]O&[]O&]]O&^]O&_]O&`]O&a]O&b]O&c^O&d^O&e^O&f^O&g^O&h^O&i^O&j^O~Oz%wX{%wX#g%wX%[%wX%_%wX%z%wX~Ok!pOl!qOm!oOn!oOo!rOp!sOs!tO!x%wX~P)pOV!zOg!|Oo0cOv0qO!PrO~P'vOV#OOo0cOv0qO!W#PO~P'vOV#SOa#TOo0cOv0qO![#UO~P'vOQ#XO%`#XO%a#ZO~OQ#^OR#[O%`#^O%a#`O~OV%iX_%iXa%iXh%iXk%iXl%iXm%iXn%iXo%iXp%iXs%iXz%iX!X%iX!f%iX%j%iX%k%iX%l%iX%m%iX%n%iX%o%iX%p%iX%q%iX%r%iX%s%iXg%iX!T%iX!U%iX~O&Z]O&[]O&]]O&^]O&_]O&`]O&a]O&b]O&c^O&d^O&e^O&f^O&g^O&h^O&i^O&j^O{%iX!x%iX#g%iX%[%iX%_%iX%z%iX%{%iX!W%iX![%iX!Q%iX#[%iXt%iX!m%iX~P,eOz#dO{%hX!x%hX#g%hX%[%hX%_%hX%z%hX~Oo0cOv0qO~P'vO#g#gO%[#iO%_#iO~O%uWO~O!T#nO#u!VO#z!WO#}hO~OopO~P'vOV#sOa#tO%uWO{wP~OV#xOo0cOv0qO!Q#yO~P'vO{#{O!x$QO%z#|O#g!yX%[!yX%_!yX~OV#xOo0cOv0qO#g#SX%[#SX%_#SX~P'vOo0cOv0qO#g#WX%[#WX%_#WX~P'vOh$WO%uWO~O!f$YO!r$YO%uWO~OV$eO~P'vO!U$gO#s$hO#u$iO~O{$jO~OV$qO~P'vOS$sO%[$rO%_$rO%c$tO~OV$}Oa$}Og%POo0cOv0qO~P'vOo0cOv0qO{%SO~P'vO&Y%UO~Oa!bOh!iO!X!kO!f!mOVba_bakbalbambanbaobapbasbazba{ba!xba#gba%[ba%_ba%jba%kba%lba%mba%nba%oba%pba%qba%rba%sba%zbagba!Tba!Uba%{ba!Wba![ba!Qba#[batba!mba~On%ZO~Oo%ZO~P'vOo0cO~P'vOk0eOl0fOm0dOn0dOo0mOp0nOs0rOg%wX!T%wX!U%wX%{%wX!W%wX![%wX!Q%wX#[%wX!m%wX~P)pO%{%]Og%vXz%vX!T%vX!U%vX!W%vX{%vX~Og%_Oz%`O!T%dO!U%cO~Og%_O~Oz%gO!T%dO!U%cO!W&SX~O!W%kO~Oz%lO{%nO!T%dO!U%cO![%}X~O![%rO~O![%sO~OQ#XO%`#XO%a%uO~OV%wOo0cOv0qO!PrO~P'vOQ#^OR#[O%`#^O%a%zO~OV!qa_!qaa!qah!qak!qal!qam!qan!qao!qap!qas!qaz!qa{!qa!X!qa!f!qa!x!qa#g!qa%[!qa%_!qa%j!qa%k!qa%l!qa%m!qa%n!qa%o!qa%p!qa%q!qa%r!qa%s!qa%z!qag!qa!T!qa!U!qa%{!qa!W!qa![!qa!Q!qa#[!qat!qa!m!qa~P#yOz%|O{%ha!x%ha#g%ha%[%ha%_%ha%z%ha~P%SOV&OOopOvqO{%ha!x%ha#g%ha%[%ha%_%ha%z%ha~P'vOz%|O{%ha!x%ha#g%ha%[%ha%_%ha%z%ha~OPdOVaOopOvqO!PrO!Q{O!{tO!}uO#PvO#RwO#TxO#XyO#ZzO#^|O#_|O#a}O#c!OO#g$zX%[$zX%_$zX~P'vO#g#gO%[&TO%_&TO~O!f&UOh&sX%[&sXz&sX#[&sX#g&sX%_&sX#Z&sXg&sX~Oh!iO%[&WO~Okealeameaneaoeapeaseazea{ea!xea#gea%[ea%_ea%zeagea!Tea!Uea%{ea!Wea![ea!Qea#[eatea!mea~P%SOsqazqa{qa#gqa%[qa%_qa%zqa~Ok!pOl!qOm!oOn!oOo!rOp!sO!xqa~PEcO%z&YOz%yX{%yX~O%uWOz%yX{%yX~Oz&]O{wX~O{&_O~Oz%lO#g%}X%[%}X%_%}Xg%}X{%}X![%}X!m%}X%z%}X~OV0lOo0cOv0qO!PrO~P'vO%z#|O#gUa%[Ua%_Ua~Oz&hO#g&PX%[&PX%_&PXn&PX~P%SOz&kO!Q&jO#g#Wa%[#Wa%_#Wa~Oz&lO#[&nO#g&rX%[&rX%_&rXg&rX~O!f$YO!r$YO#Z&qO%uWO~O#Z&qO~Oz&sO#g&tX%[&tX%_&tX~Oz&uO#g&pX%[&pX%_&pX{&pX~O!X&wO%z&xO~Oz&|On&wX~P%SOn'PO~OPdOVaOopOvqO!PrO!Q{O!{tO!}uO#PvO#RwO#TxO#XyO#ZzO#^|O#_|O#a}O#c!OO%['UO~P'vOt'YO#p'WO#q'XOP#naV#naf#nah#nao#nas#nav#na!P#na!Q#na!T#na!U#na!X#na!]#na!h#na!r#na!s#na!t#na!{#na!}#na#P#na#R#na#T#na#X#na#Z#na#^#na#_#na#a#na#c#na#l#na#o#na#s#na#u#na#z#na#}#na$P#na%X#na%o#na%p#na%t#na%u#na&Z#na&[#na&]#na&^#na&_#na&`#na&a#na&b#na&c#na&d#na&e#na&f#na&g#na&h#na&i#na&j#na%Z#na%_#na~Oz'ZO#[']O{&xX~Oh'_O!X&wO~Oh!iO{$jO!X&wO~O{'eO~P%SO%['hO%_'hO~OS'iO%['hO%_'hO~OV!aO_!aOa!bOh!iO!X!kO!f!mO%l!^O%m!_O%n!_O%o!`O%p!`O%q!aO%r!aO%s!aOkWilWimWinWioWipWisWizWi{Wi!xWi#gWi%[Wi%_Wi%jWi%zWigWi!TWi!UWi%{Wi!WWi![Wi!QWi#[WitWi!mWi~O%k!]O~P!#uO%kWi~P!#uOV!aO_!aOa!bOh!iO!X!kO!f!mO%o!`O%p!`O%q!aO%r!aO%s!aOkWilWimWinWioWipWisWizWi{Wi!xWi#gWi%[Wi%_Wi%jWi%kWi%lWi%zWigWi!TWi!UWi%{Wi!WWi![Wi!QWi#[WitWi!mWi~O%m!_O%n!_O~P!&pO%mWi%nWi~P!&pOa!bOh!iO!X!kO!f!mOkWilWimWinWioWipWisWizWi{Wi!xWi#gWi%[Wi%_Wi%jWi%kWi%lWi%mWi%nWi%oWi%pWi%zWigWi!TWi!UWi%{Wi!WWi![Wi!QWi#[WitWi!mWi~OV!aO_!aO%q!aO%r!aO%s!aO~P!)nOVWi_Wi%qWi%rWi%sWi~P!)nO!T%dO!U%cOg&VXz&VX~O%z'kO%{'kO~P,eOz'mOg&UX~Og'oO~Oz'pO{'rO!W&XX~Oo0cOv0qOz'pO{'sO!W&XX~P'vO!W'uO~Om!oOn!oOo!rOp!sOkjisjizji{ji!xji#gji%[ji%_ji%zji~Ol!qO~P!.aOlji~P!.aOk0eOl0fOm0dOn0dOo0mOp0nO~Ot'wO~P!/jOV'|Og'}Oo0cOv0qO~P'vOg'}Oz(OO~Og(QO~O!U(SO~Og(TOz(OO!T%dO!U%cO~P%SOk0eOl0fOm0dOn0dOo0mOp0nOgqa!Tqa!Uqa%{qa!Wqa![qa!Qqa#[qatqa!mqa~PEcOV'|Oo0cOv0qO!W&Sa~P'vOz(WO!W&Sa~O!W(XO~Oz(WO!T%dO!U%cO!W&Sa~P%SOV(]Oo0cOv0qO![%}a#g%}a%[%}a%_%}ag%}a{%}a!m%}a%z%}a~P'vOz(^O![%}a#g%}a%[%}a%_%}ag%}a{%}a!m%}a%z%}a~O![(aO~Oz(^O!T%dO!U%cO![%}a~P%SOz(dO!T%dO!U%cO![&Ta~P%SOz(gO{&lX![&lX!m&lX%z&lX~O{(kO![(mO!m(nO%z(jO~OV&OOopOvqO{%hi!x%hi#g%hi%[%hi%_%hi%z%hi~P'vOz(pO{%hi!x%hi#g%hi%[%hi%_%hi%z%hi~O!f&UOh&sa%[&saz&sa#[&sa#g&sa%_&sa#Z&sag&sa~O%[(uO~OV#sOa#tO%uWO~Oz&]O{wa~OopOvqO~P'vOz(^O#g%}a%[%}a%_%}ag%}a{%}a![%}a!m%}a%z%}a~P%SOz(zO#g%hX%[%hX%_%hX%z%hX~O%z#|O#gUi%[Ui%_Ui~O#g&Pa%[&Pa%_&Pan&Pa~P'vOz(}O#g&Pa%[&Pa%_&Pan&Pa~O%uWO#g&ra%[&ra%_&rag&ra~Oz)SO#g&ra%[&ra%_&rag&ra~Og)VO~OV)WOh$WO%uWO~O#Z)XO~O%uWO#g&ta%[&ta%_&ta~Oz)ZO#g&ta%[&ta%_&ta~Oo0cOv0qO#g&pa%[&pa%_&pa{&pa~P'vOz)^O#g&pa%[&pa%_&pa{&pa~OV)`Oa)`O%uWO~O%z)eO~Ot)hO#j)gOP#hiV#hif#hih#hio#his#hiv#hi!P#hi!Q#hi!T#hi!U#hi!X#hi!]#hi!h#hi!r#hi!s#hi!t#hi!{#hi!}#hi#P#hi#R#hi#T#hi#X#hi#Z#hi#^#hi#_#hi#a#hi#c#hi#l#hi#o#hi#s#hi#u#hi#z#hi#}#hi$P#hi%X#hi%o#hi%p#hi%t#hi%u#hi&Z#hi&[#hi&]#hi&^#hi&_#hi&`#hi&a#hi&b#hi&c#hi&d#hi&e#hi&f#hi&g#hi&h#hi&i#hi&j#hi%Z#hi%_#hi~Ot)iOP#kiV#kif#kih#kio#kis#kiv#ki!P#ki!Q#ki!T#ki!U#ki!X#ki!]#ki!h#ki!r#ki!s#ki!t#ki!{#ki!}#ki#P#ki#R#ki#T#ki#X#ki#Z#ki#^#ki#_#ki#a#ki#c#ki#l#ki#o#ki#s#ki#u#ki#z#ki#}#ki$P#ki%X#ki%o#ki%p#ki%t#ki%u#ki&Z#ki&[#ki&]#ki&^#ki&_#ki&`#ki&a#ki&b#ki&c#ki&d#ki&e#ki&f#ki&g#ki&h#ki&i#ki&j#ki%Z#ki%_#ki~OV)kOn&wa~P'vOz)lOn&wa~Oz)lOn&wa~P%SOn)pO~O%Y)tO~Ot)wO#p'WO#q)vOP#niV#nif#nih#nio#nis#niv#ni!P#ni!Q#ni!T#ni!U#ni!X#ni!]#ni!h#ni!r#ni!s#ni!t#ni!{#ni!}#ni#P#ni#R#ni#T#ni#X#ni#Z#ni#^#ni#_#ni#a#ni#c#ni#l#ni#o#ni#s#ni#u#ni#z#ni#}#ni$P#ni%X#ni%o#ni%p#ni%t#ni%u#ni&Z#ni&[#ni&]#ni&^#ni&_#ni&`#ni&a#ni&b#ni&c#ni&d#ni&e#ni&f#ni&g#ni&h#ni&i#ni&j#ni%Z#ni%_#ni~OV)zOo0cOv0qO{$jO~P'vOo0cOv0qO{&xa~P'vOz*OO{&xa~OV*SOa*TOg*WO%q*UO%uWO~O{$jO&{*YO~Oh'_O~Oh!iO{$jO~O%[*_O~O%[*aO%_*aO~OV$}Oa$}Oo0cOv0qOg&Ua~P'vOz*dOg&Ua~Oo0cOv0qO{*gO!W&Xa~P'vOz*hO!W&Xa~Oo0cOv0qOz*hO{*kO!W&Xa~P'vOo0cOv0qOz*hO!W&Xa~P'vOz*hO{*kO!W&Xa~Om0dOn0dOo0mOp0nOgjikjisjizji!Tji!Uji%{ji!Wji{ji![ji#gji%[ji%_ji!Qji#[jitji!mji%zji~Ol0fO~P!NkOlji~P!NkOV'|Og*pOo0cOv0qO~P'vOn*rO~Og*pOz*tO~Og*uO~OV'|Oo0cOv0qO!W&Si~P'vOz*vO!W&Si~O!W*wO~OV(]Oo0cOv0qO![%}i#g%}i%[%}i%_%}ig%}i{%}i!m%}i%z%}i~P'vOz*zO!T%dO!U%cO![&Ti~Oz*}O![%}i#g%}i%[%}i%_%}ig%}i{%}i!m%}i%z%}i~O![+OO~Oa+QOo0cOv0qO![&Ti~P'vOz*zO![&Ti~O![+SO~OV+UOo0cOv0qO{&la![&la!m&la%z&la~P'vOz+VO{&la![&la!m&la%z&la~O!]+YO&n+[O![!nX~O![+^O~O{(kO![+_O~O{(kO![+_O!m+`O~OV&OOopOvqO{%hq!x%hq#g%hq%[%hq%_%hq%z%hq~P'vOz$ri{$ri!x$ri#g$ri%[$ri%_$ri%z$ri~P%SOV&OOopOvqO~P'vOV&OOo0cOv0qO#g%ha%[%ha%_%ha%z%ha~P'vOz+aO#g%ha%[%ha%_%ha%z%ha~Oz$ia#g$ia%[$ia%_$ian$ia~P%SO#g&Pi%[&Pi%_&Pin&Pi~P'vOz+dO#g#Wq%[#Wq%_#Wq~O#[+eOz$va#g$va%[$va%_$vag$va~O%uWO#g&ri%[&ri%_&rig&ri~Oz+gO#g&ri%[&ri%_&rig&ri~OV+iOh$WO%uWO~O%uWO#g&ti%[&ti%_&ti~Oo0cOv0qO#g&pi%[&pi%_&pi{&pi~P'vO{#{Oz#eX!W#eX~Oz+mO!W&uX~O!W+oO~Ot+rO#j)gOP#hqV#hqf#hqh#hqo#hqs#hqv#hq!P#hq!Q#hq!T#hq!U#hq!X#hq!]#hq!h#hq!r#hq!s#hq!t#hq!{#hq!}#hq#P#hq#R#hq#T#hq#X#hq#Z#hq#^#hq#_#hq#a#hq#c#hq#l#hq#o#hq#s#hq#u#hq#z#hq#}#hq$P#hq%X#hq%o#hq%p#hq%t#hq%u#hq&Z#hq&[#hq&]#hq&^#hq&_#hq&`#hq&a#hq&b#hq&c#hq&d#hq&e#hq&f#hq&g#hq&h#hq&i#hq&j#hq%Z#hq%_#hq~On$|az$|a~P%SOV)kOn&wi~P'vOz+yOn&wi~Oz,TO{$jO#[,TO~O#q,VOP#nqV#nqf#nqh#nqo#nqs#nqv#nq!P#nq!Q#nq!T#nq!U#nq!X#nq!]#nq!h#nq!r#nq!s#nq!t#nq!{#nq!}#nq#P#nq#R#nq#T#nq#X#nq#Z#nq#^#nq#_#nq#a#nq#c#nq#l#nq#o#nq#s#nq#u#nq#z#nq#}#nq$P#nq%X#nq%o#nq%p#nq%t#nq%u#nq&Z#nq&[#nq&]#nq&^#nq&_#nq&`#nq&a#nq&b#nq&c#nq&d#nq&e#nq&f#nq&g#nq&h#nq&i#nq&j#nq%Z#nq%_#nq~O#[,WOz%Oa{%Oa~Oo0cOv0qO{&xi~P'vOz,YO{&xi~O{#{O%z,[Og&zXz&zX~O%uWOg&zXz&zX~Oz,`Og&yX~Og,bO~O%Y,eO~O!T%dO!U%cOg&Viz&Vi~OV$}Oa$}Oo0cOv0qOg&Ui~P'vO{,hOz$la!W$la~Oo0cOv0qO{,iOz$la!W$la~P'vOo0cOv0qO{*gO!W&Xi~P'vOz,lO!W&Xi~Oo0cOv0qOz,lO!W&Xi~P'vOz,lO{,oO!W&Xi~Og$hiz$hi!W$hi~P%SOV'|Oo0cOv0qO~P'vOn,qO~OV'|Og,rOo0cOv0qO~P'vOV'|Oo0cOv0qO!W&Sq~P'vOz$gi![$gi#g$gi%[$gi%_$gig$gi{$gi!m$gi%z$gi~P%SOV(]Oo0cOv0qO~P'vOa+QOo0cOv0qO![&Tq~P'vOz,sO![&Tq~O![,tO~OV(]Oo0cOv0qO![%}q#g%}q%[%}q%_%}qg%}q{%}q!m%}q%z%}q~P'vO{,uO~OV+UOo0cOv0qO{&li![&li!m&li%z&li~P'vOz,zO{&li![&li!m&li%z&li~O!]+YO&n+[O![!na~O{(kO![,}O~OV&OOo0cOv0qO#g%hi%[%hi%_%hi%z%hi~P'vOz-OO#g%hi%[%hi%_%hi%z%hi~O%uWO#g&rq%[&rq%_&rqg&rq~Oz-RO#g&rq%[&rq%_&rqg&rq~OV)`Oa)`O%uWO!W&ua~Oz-TO!W&ua~On$|iz$|i~P%SOV)kO~P'vOV)kOn&wq~P'vOt-XOP#myV#myf#myh#myo#mys#myv#my!P#my!Q#my!T#my!U#my!X#my!]#my!h#my!r#my!s#my!t#my!{#my!}#my#P#my#R#my#T#my#X#my#Z#my#^#my#_#my#a#my#c#my#l#my#o#my#s#my#u#my#z#my#}#my$P#my%X#my%o#my%p#my%t#my%u#my&Z#my&[#my&]#my&^#my&_#my&`#my&a#my&b#my&c#my&d#my&e#my&f#my&g#my&h#my&i#my&j#my%Z#my%_#my~O%Z-]O%_-]O~P`O#q-^OP#nyV#nyf#nyh#nyo#nys#nyv#ny!P#ny!Q#ny!T#ny!U#ny!X#ny!]#ny!h#ny!r#ny!s#ny!t#ny!{#ny!}#ny#P#ny#R#ny#T#ny#X#ny#Z#ny#^#ny#_#ny#a#ny#c#ny#l#ny#o#ny#s#ny#u#ny#z#ny#}#ny$P#ny%X#ny%o#ny%p#ny%t#ny%u#ny&Z#ny&[#ny&]#ny&^#ny&_#ny&`#ny&a#ny&b#ny&c#ny&d#ny&e#ny&f#ny&g#ny&h#ny&i#ny&j#ny%Z#ny%_#ny~Oz-aO{$jO#[-aO~Oo0cOv0qO{&xq~P'vOz-dO{&xq~O%z,[Og&zaz&za~O{#{Og&zaz&za~OV*SOa*TO%q*UO%uWOg&ya~Oz-hOg&ya~O$S-lO~OV$}Oa$}Oo0cOv0qO~P'vOo0cOv0qO{-mOz$li!W$li~P'vOo0cOv0qOz$li!W$li~P'vO{-mOz$li!W$li~Oo0cOv0qO{*gO~P'vOo0cOv0qO{*gO!W&Xq~P'vOz-pO!W&Xq~Oo0cOv0qOz-pO!W&Xq~P'vOs-sO!T%dO!U%cOg&Oq!W&Oq![&Oqz&Oq~P!/jOa+QOo0cOv0qO![&Ty~P'vOz$ji![$ji~P%SOa+QOo0cOv0qO~P'vOV+UOo0cOv0qO~P'vOV+UOo0cOv0qO{&lq![&lq!m&lq%z&lq~P'vO{(kO![-xO!m-yO%z-wO~OV&OOo0cOv0qO#g%hq%[%hq%_%hq%z%hq~P'vO%uWO#g&ry%[&ry%_&ryg&ry~OV)`Oa)`O%uWO!W&ui~Ot-}OP#m!RV#m!Rf#m!Rh#m!Ro#m!Rs#m!Rv#m!R!P#m!R!Q#m!R!T#m!R!U#m!R!X#m!R!]#m!R!h#m!R!r#m!R!s#m!R!t#m!R!{#m!R!}#m!R#P#m!R#R#m!R#T#m!R#X#m!R#Z#m!R#^#m!R#_#m!R#a#m!R#c#m!R#l#m!R#o#m!R#s#m!R#u#m!R#z#m!R#}#m!R$P#m!R%X#m!R%o#m!R%p#m!R%t#m!R%u#m!R&Z#m!R&[#m!R&]#m!R&^#m!R&_#m!R&`#m!R&a#m!R&b#m!R&c#m!R&d#m!R&e#m!R&f#m!R&g#m!R&h#m!R&i#m!R&j#m!R%Z#m!R%_#m!R~Oo0cOv0qO{&xy~P'vOV*SOa*TO%q*UO%uWOg&yi~O$S-lO%Z.VO%_.VO~OV.aOh._O!X.^O!].`O!h.YO!s.[O!t.[O%p.XO%uWO&Z]O&[]O&]]O&^]O&_]O&`]O&a]O&b]O~Oo0cOv0qOz$lq!W$lq~P'vO{.fOz$lq!W$lq~Oo0cOv0qO{*gO!W&Xy~P'vOz.gO!W&Xy~Oo0cOv.kO~P'vOs-sO!T%dO!U%cOg&Oy!W&Oy![&Oyz&Oy~P!/jO{(kO![.nO~O{(kO![.nO!m.oO~OV*SOa*TO%q*UO%uWO~Oh.tO!f.rOz$TX#[$TX%j$TXg$TX~Os$TX{$TX!W$TX![$TX~P$-bO%o.vO%p.vOs$UXz$UX{$UX#[$UX%j$UX!W$UXg$UX![$UX~O!h.xO~Oz.|O#[/OO%j.yOs&|X{&|X!W&|Xg&|X~Oa/RO~P$)zOh.tOs&}Xz&}X{&}X#[&}X%j&}X!W&}Xg&}X![&}X~Os/VO{$jO~Oo0cOv0qOz$ly!W$ly~P'vOo0cOv0qO{*gO!W&X!R~P'vOz/ZO!W&X!R~Og&RXs&RX!T&RX!U&RX!W&RX![&RXz&RX~P!/jOs-sO!T%dO!U%cOg&Qa!W&Qa![&Qaz&Qa~O{(kO![/^O~O!f.rOh$[as$[az$[a{$[a#[$[a%j$[a!W$[ag$[a![$[a~O!h/eO~O%o.vO%p.vOs$Uaz$Ua{$Ua#[$Ua%j$Ua!W$Uag$Ua![$Ua~O%j.yOs$Yaz$Ya{$Ya#[$Ya!W$Yag$Ya![$Ya~Os&|a{&|a!W&|ag&|a~P$)nOz/jOs&|a{&|a!W&|ag&|a~O!W/mO~Og/mO~O{/oO~O![/pO~Oo0cOv0qO{*gO!W&X!Z~P'vO{/sO~O%z/tO~P$-bOz/uO#[/OO%j.yOg'PX~Oz/uOg'PX~Og/wO~O!h/xO~O#[/OOs%Saz%Sa{%Sa%j%Sa!W%Sag%Sa![%Sa~O#[/OO%j.yOs%Waz%Wa{%Wa!W%Wag%Wa~Os&|i{&|i!W&|ig&|i~P$)nOz/zO#[/OO%j.yO!['Oa~Og'Pa~P$)nOz0SOg'Pa~Oa0UO!['Oi~P$)zOz0WO!['Oi~Oz0WO#[/OO%j.yO!['Oi~O#[/OO%j.yOg$biz$bi~O%z0ZO~P$-bO#[/OO%j.yOg%Vaz%Va~Og'Pi~P$)nO{0^O~Oa0UO!['Oq~P$)zOz0`O!['Oq~O#[/OO%j.yOz%Ui![%Ui~Oa0UO~P$)zOa0UO!['Oy~P$)zO#[/OO%j.yOg$ciz$ci~O#[/OO%j.yOz%Uq![%Uq~Oz+aO#g%ha%[%ha%_%ha%z%ha~P%SOV&OOo0cOv0qO~P'vOn0hO~Oo0hO~P'vO{0iO~Ot0jO~P!/jO&]&Z&j&h&i&g&f&d&e&c&b&`&a&_&^&[%u~",goto:"!=j'QPPPPPP'RP'Z*s+[+t,_,y-fP.SP'Z.r.r'ZPPP'Z2[PPPPPP2[5PPP5PP7b7k=sPP=v>h>kPP'Z'ZPP>zPP'Z'ZPP'Z'Z'Z'Z'Z?O?w'ZP?zP@QDXGuGyPG|HWH['ZPPPH_Hk'RP'R'RP'RP'RP'RP'RP'R'R'RP'RPP'RPP'RP'RPHqH}IVPI^IdPI^PI^I^PPPI^PKrPK{LVL]KrPI^LfPI^PLmLsPLwM]MzNeLwLwNkNxLwLwLwLw! ^! d! g! l! o! y!!P!!]!!o!!u!#P!#V!#s!#y!$P!$Z!$a!$g!$y!%T!%Z!%a!%k!%q!%w!%}!&T!&Z!&e!&k!&u!&{!'U!'[!'k!'s!'}!(UPPPPPPPPPPP!([!(_!(e!(n!(x!)TPPPPPPPPPPPP!-u!/Z!3^!6oPP!6w!7W!7a!8Y!8P!8c!8i!8l!8o!8r!8z!9jPPPPPPPPPPPPPPPPP!9m!9q!9wP!:]!:a!:m!:v!;S!;j!;m!;p!;v!;|!<S!<VP!<_!<h!=d!=g]eOn#g$j)t,P'}`OTYZ[adnoprtxy}!P!Q!R!U!X!c!d!e!f!g!h!i!k!o!p!q!s!t!z#O#S#T#[#d#g#x#y#{#}$Q$e$g$h$j$q$}%S%Z%^%`%c%g%l%n%w%|&O&Z&_&h&j&k&u&x&|'P'W'Z'l'm'p'r's'w'|(O(S(W(](^(d(g(p(r(z(})^)e)g)k)l)p)t)z*O*Y*d*g*h*k*q*r*t*v*y*z*}+Q+U+V+Y+a+c+d+k+x+y,P,X,Y,],g,h,i,k,l,o,q,s,u,w,y,z-O-d-f-m-p-s.f.g/V/Z/s0c0d0e0f0h0i0j0k0l0n0r{!cQ#c#p$R$d$p%e%j%p%q&`'O'g(q(|)j*o*x+w,v0g}!dQ#c#p$R$d$p$u%e%j%p%q&`'O'g(q(|)j*o*x+w,v0g!P!eQ#c#p$R$d$p$u$v%e%j%p%q&`'O'g(q(|)j*o*x+w,v0g!R!fQ#c#p$R$d$p$u$v$w%e%j%p%q&`'O'g(q(|)j*o*x+w,v0g!T!gQ#c#p$R$d$p$u$v$w$x%e%j%p%q&`'O'g(q(|)j*o*x+w,v0g!V!hQ#c#p$R$d$p$u$v$w$x$y%e%j%p%q&`'O'g(q(|)j*o*x+w,v0g!Z!hQ!n#c#p$R$d$p$u$v$w$x$y$z%e%j%p%q&`'O'g(q(|)j*o*x+w,v0g'}TOTYZ[adnoprtxy}!P!Q!R!U!X!c!d!e!f!g!h!i!k!o!p!q!s!t!z#O#S#T#[#d#g#x#y#{#}$Q$e$g$h$j$q$}%S%Z%^%`%c%g%l%n%w%|&O&Z&_&h&j&k&u&x&|'P'W'Z'l'm'p'r's'w'|(O(S(W(](^(d(g(p(r(z(})^)e)g)k)l)p)t)z*O*Y*d*g*h*k*q*r*t*v*y*z*}+Q+U+V+Y+a+c+d+k+x+y,P,X,Y,],g,h,i,k,l,o,q,s,u,w,y,z-O-d-f-m-p-s.f.g/V/Z/s0c0d0e0f0h0i0j0k0l0n0r&eVOYZ[dnprxy}!P!Q!U!i!k!o!p!q!s!t#[#d#g#y#{#}$Q$h$j$}%S%Z%^%`%g%l%n%w%|&Z&_&j&k&u&x'P'W'Z'l'm'p'r's'w(O(W(^(d(g(p(r(z)^)e)g)p)t)z*O*Y*d*g*h*k*q*r*t*v*y*z*}+U+V+Y+a+d+k,P,X,Y,],g,h,i,k,l,o,q,s,u,w,y,z-O-d-f-m-p-s.f.g/V/Z/s0c0d0e0f0h0i0j0k0n0r%oXOYZ[dnrxy}!P!Q!U!i!k#[#d#g#y#{#}$Q$h$j$}%S%^%`%g%l%n%w%|&Z&_&j&k&u&x'P'W'Z'l'm'p'r's'w(O(W(^(d(g(p(r(z)^)e)g)p)t)z*O*Y*d*g*h*k*q*t*v*y*z*}+U+V+Y+a+d+k,P,X,Y,],g,h,i,k,l,o,s,u,w,y,z-O-d-f-m-p.f.g/V/Z0i0j0kQ#vqQ/[.kR0o0q't`OTYZ[adnoprtxy}!P!Q!R!U!X!c!d!e!f!g!h!k!o!p!q!s!t!z#O#S#T#[#d#g#x#y#{#}$Q$e$g$h$j$q$}%S%Z%^%`%c%g%l%n%w%|&O&Z&_&h&j&k&u&x&|'P'W'Z'l'p'r's'w'|(O(S(W(](^(d(g(p(r(z(})^)e)g)k)l)p)t)z*O*Y*g*h*k*q*r*t*v*y*z*}+Q+U+V+Y+a+c+d+k+x+y,P,X,Y,],h,i,k,l,o,q,s,u,w,y,z-O-d-f-m-p-s.f.g/V/Z/s0c0d0e0f0h0i0j0k0l0n0rh#jhz{$W$Z&l&q)S)X+f+g-RW#rq&].k0qQ$]|Q$a!OQ$n!VQ$o!WW$|!i'm*d,gS&[#s#tQ'S$iQ(s&UQ)U&nU)Y&s)Z+jW)a&w+m-T-{Q*Q']W*R'_,`-h.TQ+l)`S,_*S*TQ-Q+eQ-_,TQ-c,WQ.R-al.W-l.^._.a.z.|/R/j/o/t/y0U0Z0^Q/S.`Q/a.tQ/l/OU0P/u0S0[X0V/z0W0_0`R&Z#r!_!wYZ!P!Q!k%S%`%g'p'r's(O(W)g*g*h*k*q*t*v,h,i,k,l,o-m-p.f.g/ZR%^!vQ!{YQ%x#[Q&d#}Q&g$QR,{+YT.j-s/s!Y!jQ!n#c#p$R$d$p$u$v$w$x$y$z%e%j%p%q&`'O'g(q(|)j*o*x+w,v0gQ&X#kQ'c$oR*^'dR'l$|Q%V!mR/_.r'|_OTYZ[adnoprtxy}!P!Q!R!U!X!c!d!e!f!g!h!i!k!o!p!q!s!t!z#O#S#T#[#d#g#x#y#{#}$Q$e$g$h$j$q$}%S%Z%^%`%c%g%l%n%w%|&O&Z&_&h&j&k&u&x&|'P'W'Z'l'm'p'r's'w'|(O(S(W(](^(d(g(p(r(z(})^)e)g)k)l)p)t)z*O*Y*d*g*h*k*q*r*t*v*y*z*}+Q+U+V+Y+a+c+d+k+x+y,P,X,Y,],g,h,i,k,l,o,q,s,u,w,y,z-O-d-f-m-p-s.f.g/V/Z/s0c0d0e0f0h0i0j0k0l0n0rS#a_#b!P.[-l.^._.`.a.t.z.|/R/j/o/t/u/y/z0S0U0W0Z0[0^0_0`'|_OTYZ[adnoprtxy}!P!Q!R!U!X!c!d!e!f!g!h!i!k!o!p!q!s!t!z#O#S#T#[#d#g#x#y#{#}$Q$e$g$h$j$q$}%S%Z%^%`%c%g%l%n%w%|&O&Z&_&h&j&k&u&x&|'P'W'Z'l'm'p'r's'w'|(O(S(W(](^(d(g(p(r(z(})^)e)g)k)l)p)t)z*O*Y*d*g*h*k*q*r*t*v*y*z*}+Q+U+V+Y+a+c+d+k+x+y,P,X,Y,],g,h,i,k,l,o,q,s,u,w,y,z-O-d-f-m-p-s.f.g/V/Z/s0c0d0e0f0h0i0j0k0l0n0rT#a_#bT#^^#_R(o%xa(l%x(n(o+`,{-y-z.oT+[(k+]R-z,{Q$PsQ+l)aQ,^*RR-e,_X#}s$O$P&fQ&y$aQ'a$nQ'd$oR)s'SQ)b&wV-S+m-T-{ZgOn$j)t,PXkOn)t,PQ$k!TQ&z$bQ&{$cQ'^$mQ'b$oQ)q'RQ)x'WQ){'XQ)|'YQ*Z'`S*]'c'dQ+s)gQ+u)hQ+v)iQ+z)oS+|)r*[Q,Q)vQ,R)wS,S)y)zQ,d*^Q-V+rQ-W+tQ-Y+{S-Z+},OQ-`,UQ-b,VQ-|-XQ.O-[Q.P-^Q.Q-_Q.p-}Q.q.RQ/W.dR/r/XWkOn)t,PR#mjQ'`$nS)r'S'aR,O)sQ,]*RR-f,^Q*['`Q+})rR-[,OZiOjn)t,PQ'f$pR*`'gT-j,e-ku.c-l.^._.a.t.z.|/R/j/o/t/u/y0S0U0Z0[0^t.c-l.^._.a.t.z.|/R/j/o/t/u/y0S0U0Z0[0^Q/S.`X0V/z0W0_0`!P.Z-l.^._.`.a.t.z.|/R/j/o/t/u/y/z0S0U0W0Z0[0^0_0`Q.w.YR/f.xg.z.].{/b/i/n/|0O0Q0]0a0bu.b-l.^._.a.t.z.|/R/j/o/t/u/y0S0U0Z0[0^X.u.W.b/a0PR/c.tV0R/u0S0[R/X.dQnOS#on,PR,P)tQ&^#uR(x&^S%m#R#wS(_%m(bT(b%p&`Q%a!yQ%h!}W(P%a%h(U(YQ(U%eR(Y%jQ&i$RR)O&iQ(e%qQ*{(`T+R(e*{Q'n%OR*e'nS'q%R%SY*i'q*j,m-q.hU*j'r's'tU,m*k*l*mS-q,n,oR.h-rQ#Y]R%t#YQ#_^R%y#_Q(h%vS+W(h+XR+X(iQ+](kR,|+]Q#b_R%{#bQ#ebQ%}#cW&Q#e%}({+bQ({&cR+b0gQ$OsS&e$O&fR&f$PQ&v$_R)_&vQ&V#jR(t&VQ&m$VS)T&m+hR+h)UQ$Z{R&p$ZQ&t$]R)[&tQ+n)bR-U+nQ#hfR&S#hQ)f&zR+q)fQ&}$dS)m&})nR)n'OQ'V$kR)u'VQ'[$lS*P'[,ZR,Z*QQ,a*VR-i,aWjOn)t,PR#ljQ-k,eR.U-kd.{.]/b/i/n/|0O0Q0]0a0bR/h.{U.s.W/a0PR/`.sQ/{/nS0X/{0YR0Y/|S/v/b/cR0T/vQ.}.]R/k.}R!ZPXmOn)t,PWlOn)t,PR'T$jYfOn$j)t,PR&R#g[sOn#g$j)t,PR&d#}&dQOYZ[dnprxy}!P!Q!U!i!k!o!p!q!s!t#[#d#g#y#{#}$Q$h$j$}%S%Z%^%`%g%l%n%w%|&Z&_&j&k&u&x'P'W'Z'l'm'p'r's'w(O(W(^(d(g(p(r(z)^)e)g)p)t)z*O*Y*d*g*h*k*q*r*t*v*y*z*}+U+V+Y+a+d+k,P,X,Y,],g,h,i,k,l,o,q,s,u,w,y,z-O-d-f-m-p-s.f.g/V/Z/s0c0d0e0f0h0i0j0k0n0rQ!nTQ#caQ#poU$Rt%c(SS$d!R$gQ$p!XQ$u!cQ$v!dQ$w!eQ$x!fQ$y!gQ$z!hQ%e!zQ%j#OQ%p#SQ%q#TQ&`#xQ'O$eQ'g$qQ(q&OU(|&h(}+cW)j&|)l+x+yQ*o'|Q*x(]Q+w)kQ,v+QR0g0lQ!yYQ!}ZQ$b!PQ$c!QQ%R!kQ't%S^'{%`%g(O(W*q*t*v^*f'p*h,k,l-p.g/ZQ*l'rQ*m'sQ+t)gQ,j*gQ,n*kQ-n,hQ-o,iQ-r,oQ.e-mR/Y.f[bOn#g$j)t,P!^!vYZ!P!Q!k%S%`%g'p'r's(O(W)g*g*h*k*q*t*v,h,i,k,l,o-m-p.f.g/ZQ#R[Q#fdS#wrxQ$UyW$_}$Q'P)pS$l!U$hW${!i'm*d,gS%v#[+Y`&P#d%|(p(r(z+a-O0kQ&a#yQ&b#{Q&c#}Q'j$}Q'z%^W([%l(^*y*}Q(`%nQ(i%wQ(v&ZS(y&_0iQ)P&jQ)Q&kU)]&u)^+kQ)d&xQ)y'WY)}'Z*O,X,Y-dQ*b'lS*n'w0jW+P(d*z,s,wW+T(g+V,y,zQ+p)eQ,U)zQ,c*YQ,x+UQ-P+dQ-e,]Q-v,uQ.S-fR/q/VhUOn#d#g$j%|&_'w(p(r)t,P%U!uYZ[drxy}!P!Q!U!i!k#[#y#{#}$Q$h$}%S%^%`%g%l%n%w&Z&j&k&u&x'P'W'Z'l'm'p'r's(O(W(^(d(g(z)^)e)g)p)z*O*Y*d*g*h*k*q*t*v*y*z*}+U+V+Y+a+d+k,X,Y,],g,h,i,k,l,o,s,u,w,y,z-O-d-f-m-p.f.g/V/Z0i0j0kQ#qpW%W!o!s0d0nQ%X!pQ%Y!qQ%[!tQ%f0cS'v%Z0hQ'x0eQ'y0fQ,p*rQ-u,qS.i-s/sR0p0rU#uq.k0qR(w&][cOn#g$j)t,PZ!xY#[#}$Q+YQ#W[Q#zrR$TxQ%b!yQ%i!}Q%o#RQ'j${Q(V%eQ(Z%jQ(c%pQ(f%qQ*|(`Q,f*bQ-t,pQ.m-uR/].lQ$StQ(R%cR*s(SQ.l-sR/}/sR#QZR#V[R%Q!iQ%O!iV*c'm*d,g!Z!lQ!n#c#p$R$d$p$u$v$w$x$y$z%e%j%p%q&`'O'g(q(|)j*o*x+w,v0gR%T!kT#]^#_Q%x#[R,{+YQ(m%xS+_(n(oQ,}+`Q-x,{S.n-y-zR/^.oT+Z(k+]Q$`}Q&g$QQ)o'PR+{)pQ$XzQ)W&qR+i)XQ$XzQ&o$WQ)W&qR+i)XQ#khW$Vz$W&q)XQ$[{Q&r$ZZ)R&l)S+f+g-RR$^|R)c&wXlOn)t,PQ$f!RR'Q$gQ$m!UR'R$hR*X'_Q*V'_V-g,`-h.TQ.d-lQ/P.^R/Q._U.]-l.^._Q/U.aQ/b.tQ/g.zU/i.|/j/yQ/n/RQ/|/oQ0O/tU0Q/u0S0[Q0]0UQ0a0ZR0b0^R/T.`R/d.t",nodeNames:`⚠ print Escape { Comment Script AssignStatement * BinaryExpression BitOp BitOp BitOp BitOp ArithOp ArithOp @ ArithOp ** UnaryExpression ArithOp BitOp AwaitExpression await ) ( ParenthesizedExpression BinaryExpression or and CompareOp in not is UnaryExpression ConditionalExpression if else LambdaExpression lambda ParamList VariableName AssignOp , : NamedExpression AssignOp YieldExpression yield from TupleExpression ComprehensionExpression async for LambdaExpression ] [ ArrayExpression ArrayComprehensionExpression } { DictionaryExpression DictionaryComprehensionExpression SetExpression SetComprehensionExpression CallExpression ArgList AssignOp MemberExpression . PropertyName Number String FormatString FormatReplacement FormatSelfDoc FormatConversion FormatSpec FormatReplacement FormatSelfDoc ContinuedString Ellipsis None Boolean TypeDef AssignOp UpdateStatement UpdateOp ExpressionStatement DeleteStatement del PassStatement pass BreakStatement break ContinueStatement continue ReturnStatement return YieldStatement PrintStatement RaiseStatement raise ImportStatement import as ScopeStatement global nonlocal AssertStatement assert TypeDefinition type TypeParamList TypeParam StatementGroup ; IfStatement Body elif WhileStatement while ForStatement TryStatement try except finally WithStatement with FunctionDefinition def ParamList AssignOp TypeDef ClassDefinition class DecoratedStatement Decorator At MatchStatement match MatchBody MatchClause case CapturePattern LiteralPattern ArithOp ArithOp AsPattern OrPattern LogicOp AttributePattern SequencePattern MappingPattern StarPattern ClassPattern PatternArgList KeywordPattern KeywordPattern Guard`,maxTerm:277,context:tS,nodeProps:[[`isolate`,-5,4,71,72,73,77,``],[`group`,-15,6,85,87,88,90,92,94,96,98,99,100,102,105,108,110,`Statement Statement`,-22,8,18,21,25,40,49,50,56,57,60,61,62,63,64,67,70,71,72,79,80,81,82,`Expression`,-10,114,116,119,121,122,126,128,133,135,138,`Statement`,-9,143,144,147,148,150,151,152,153,154,`Pattern`],[`openedBy`,23,`(`,54,`[`,58,`{`],[`closedBy`,24,`)`,55,`]`,59,`}`]],propSources:[aS],skippedNodes:[0,4],repeatNodeCount:34,tokenData:"!2|~R!`OX%TXY%oY[%T[]%o]p%Tpq%oqr'ars)Yst*xtu%Tuv,dvw-hwx.Uxy/tyz0[z{0r{|2S|}2p}!O3W!O!P4_!P!Q:Z!Q!R;k!R![>_![!]Do!]!^Es!^!_FZ!_!`Gk!`!aHX!a!b%T!b!cIf!c!dJU!d!eK^!e!hJU!h!i!#f!i!tJU!t!u!,|!u!wJU!w!x!.t!x!}JU!}#O!0S#O#P&o#P#Q!0j#Q#R!1Q#R#SJU#S#T%T#T#UJU#U#VK^#V#YJU#Y#Z!#f#Z#fJU#f#g!,|#g#iJU#i#j!.t#j#oJU#o#p!1n#p#q!1s#q#r!2a#r#s!2f#s$g%T$g;'SJU;'S;=`KW<%lOJU`%YT&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%T`%lP;=`<%l%To%v]&n`%c_OX%TXY%oY[%T[]%o]p%Tpq%oq#O%T#O#P&o#P#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%To&tX&n`OY%TYZ%oZ]%T]^%o^#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tc'f[&n`O!_%T!_!`([!`#T%T#T#U(r#U#f%T#f#g(r#g#h(r#h#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tc(cTmR&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tc(yT!mR&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk)aV&n`&[ZOr%Trs)vs#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk){V&n`Or%Trs*bs#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk*iT&n`&^ZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%To+PZS_&n`OY*xYZ%TZ]*x]^%T^#o*x#o#p+r#p#q*x#q#r+r#r;'S*x;'S;=`,^<%lO*x_+wTS_OY+rZ]+r^;'S+r;'S;=`,W<%lO+r_,ZP;=`<%l+ro,aP;=`<%l*xj,kV%rQ&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tj-XT!xY&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tj-oV%lQ&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk.]V&n`&ZZOw%Twx.rx#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk.wV&n`Ow%Twx/^x#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk/eT&n`&]ZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk/{ThZ&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tc0cTgR&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk0yXVZ&n`Oz%Tz{1f{!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk1mVaR&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk2ZV%oZ&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tc2wTzR&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%To3_W%pZ&n`O!_%T!_!`-Q!`!a3w!a#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Td4OT&{S&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk4fX!fQ&n`O!O%T!O!P5R!P!Q%T!Q![6T![#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk5WV&n`O!O%T!O!P5m!P#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk5tT!rZ&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti6[a!hX&n`O!Q%T!Q![6T![!g%T!g!h7a!h!l%T!l!m9s!m#R%T#R#S6T#S#X%T#X#Y7a#Y#^%T#^#_9s#_#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti7fZ&n`O{%T{|8X|}%T}!O8X!O!Q%T!Q![8s![#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti8^V&n`O!Q%T!Q![8s![#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti8z]!hX&n`O!Q%T!Q![8s![!l%T!l!m9s!m#R%T#R#S8s#S#^%T#^#_9s#_#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti9zT!hX&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk:bX%qR&n`O!P%T!P!Q:}!Q!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tj;UV%sQ&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti;ro!hX&n`O!O%T!O!P=s!P!Q%T!Q![>_![!d%T!d!e?q!e!g%T!g!h7a!h!l%T!l!m9s!m!q%T!q!rA]!r!z%T!z!{Bq!{#R%T#R#S>_#S#U%T#U#V?q#V#X%T#X#Y7a#Y#^%T#^#_9s#_#c%T#c#dA]#d#l%T#l#mBq#m#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti=xV&n`O!Q%T!Q![6T![#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti>fc!hX&n`O!O%T!O!P=s!P!Q%T!Q![>_![!g%T!g!h7a!h!l%T!l!m9s!m#R%T#R#S>_#S#X%T#X#Y7a#Y#^%T#^#_9s#_#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti?vY&n`O!Q%T!Q!R@f!R!S@f!S#R%T#R#S@f#S#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Ti@mY!hX&n`O!Q%T!Q!R@f!R!S@f!S#R%T#R#S@f#S#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TiAbX&n`O!Q%T!Q!YA}!Y#R%T#R#SA}#S#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TiBUX!hX&n`O!Q%T!Q!YA}!Y#R%T#R#SA}#S#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TiBv]&n`O!Q%T!Q![Co![!c%T!c!iCo!i#R%T#R#SCo#S#T%T#T#ZCo#Z#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TiCv]!hX&n`O!Q%T!Q![Co![!c%T!c!iCo!i#R%T#R#SCo#S#T%T#T#ZCo#Z#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%ToDvV{_&n`O!_%T!_!`E]!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TcEdT%{R&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TkEzT#gZ&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TkFbXmR&n`O!^%T!^!_F}!_!`([!`!a([!a#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TjGUV%mQ&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TkGrV%zZ&n`O!_%T!_!`([!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TkH`WmR&n`O!_%T!_!`([!`!aHx!a#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TjIPV%nQ&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TkIoV_Q#}P&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%ToJ_]&n`&YS%uZO!Q%T!Q![JU![!c%T!c!}JU!}#R%T#R#SJU#S#T%T#T#oJU#p#q%T#r$g%T$g;'SJU;'S;=`KW<%lOJUoKZP;=`<%lJUoKge&n`&YS%uZOr%Trs)Ysw%Twx.Ux!Q%T!Q![JU![!c%T!c!tJU!t!uLx!u!}JU!}#R%T#R#SJU#S#T%T#T#fJU#f#gLx#g#oJU#p#q%T#r$g%T$g;'SJU;'S;=`KW<%lOJUoMRa&n`&YS%uZOr%TrsNWsw%Twx! vx!Q%T!Q![JU![!c%T!c!}JU!}#R%T#R#SJU#S#T%T#T#oJU#p#q%T#r$g%T$g;'SJU;'S;=`KW<%lOJUkN_V&n`&`ZOr%TrsNts#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%TkNyV&n`Or%Trs! `s#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk! gT&n`&bZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk! }V&n`&_ZOw%Twx!!dx#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!!iV&n`Ow%Twx!#Ox#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!#VT&n`&aZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%To!#oe&n`&YS%uZOr%Trs!%Qsw%Twx!&px!Q%T!Q![JU![!c%T!c!tJU!t!u!(`!u!}JU!}#R%T#R#SJU#S#T%T#T#fJU#f#g!(`#g#oJU#p#q%T#r$g%T$g;'SJU;'S;=`KW<%lOJUk!%XV&n`&dZOr%Trs!%ns#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!%sV&n`Or%Trs!&Ys#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!&aT&n`&fZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!&wV&n`&cZOw%Twx!'^x#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!'cV&n`Ow%Twx!'xx#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!(PT&n`&eZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%To!(ia&n`&YS%uZOr%Trs!)nsw%Twx!+^x!Q%T!Q![JU![!c%T!c!}JU!}#R%T#R#SJU#S#T%T#T#oJU#p#q%T#r$g%T$g;'SJU;'S;=`KW<%lOJUk!)uV&n`&hZOr%Trs!*[s#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!*aV&n`Or%Trs!*vs#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!*}T&n`&jZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!+eV&n`&gZOw%Twx!+zx#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!,PV&n`Ow%Twx!,fx#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tk!,mT&n`&iZO#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%To!-Vi&n`&YS%uZOr%TrsNWsw%Twx! vx!Q%T!Q![JU![!c%T!c!dJU!d!eLx!e!hJU!h!i!(`!i!}JU!}#R%T#R#SJU#S#T%T#T#UJU#U#VLx#V#YJU#Y#Z!(`#Z#oJU#p#q%T#r$g%T$g;'SJU;'S;=`KW<%lOJUo!.}a&n`&YS%uZOr%Trs)Ysw%Twx.Ux!Q%T!Q![JU![!c%T!c!}JU!}#R%T#R#SJU#S#T%T#T#oJU#p#q%T#r$g%T$g;'SJU;'S;=`KW<%lOJUk!0ZT!XZ&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tc!0qT!WR&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%Tj!1XV%kQ&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%T~!1sO!]~k!1zV%jR&n`O!_%T!_!`-Q!`#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%T~!2fO![~i!2mT%tX&n`O#o%T#p#q%T#r;'S%T;'S;=`%i<%lO%T",tokenizers:[nS,Wx,Ux,rS,0,1,2,3,4],topRules:{Script:[0,5]},specialized:[{term:221,get:e=>oS[e]||-1}],tokenPrec:7668}),cS=new Ld,lS=new Set([`Script`,`Body`,`FunctionDefinition`,`ClassDefinition`,`LambdaExpression`,`ForStatement`,`MatchClause`]);function uS(e){return(t,n,r)=>{if(r)return!1;let i=t.node.getChild(`VariableName`);return i&&n(i,e),!0}}var dS={FunctionDefinition:uS(`function`),ClassDefinition:uS(`class`),ForStatement(e,t,n){if(n){for(let n=e.node.firstChild;n;n=n.nextSibling)if(n.name==`VariableName`)t(n,`variable`);else if(n.name==`in`)break}},ImportStatement(e,t){let{node:n}=e,r=n.firstChild?.name==`from`;for(let e=n.getChild(`import`);e;e=e.nextSibling)e.name==`VariableName`&&e.nextSibling?.name!=`as`&&t(e,r?`variable`:`namespace`)},AssignStatement(e,t){for(let n=e.node.firstChild;n;n=n.nextSibling)if(n.name==`VariableName`)t(n,`variable`);else if(n.name==`:`||n.name==`AssignOp`)break},ParamList(e,t){for(let n=null,r=e.node.firstChild;r;r=r.nextSibling)r.name!=`VariableName`||n&&/\*|AssignOp/.test(n.name)||t(r,`variable`),n=r},CapturePattern:uS(`variable`),AsPattern:uS(`variable`),__proto__:null};function fS(e,t){let n=cS.get(t);if(n)return n;let r=[],i=!0;function a(t,n){let i=e.sliceString(t.from,t.to);r.push({label:i,type:n})}return t.cursor(K.IncludeAnonymous).iterate(t=>{if(t.name){let e=dS[t.name];if(e&&e(t,a,i)||!i&&lS.has(t.name))return!1;i=!1}else if(t.to-t.from>8192){for(let n of fS(e,t.node))r.push(n);return!1}}),cS.set(t,r),r}var pS=/^[\w\xa1-\uffff][\w\d\xa1-\uffff]*$/,mS=[`String`,`FormatString`,`Comment`,`PropertyName`];function hS(e){let t=X(e.state).resolveInner(e.pos,-1);if(mS.indexOf(t.name)>-1)return null;let n=t.name==`VariableName`||t.to-t.from<20&&pS.test(e.state.sliceDoc(t.from,t.to));if(!n&&!e.explicit)return null;let r=[];for(let n=t;n;n=n.parent)lS.has(n.name)&&(r=r.concat(fS(e.state.doc,n)));return{options:r,from:n?t.from:e.pos,validFor:pS}}var gS=[`__annotations__`,`__builtins__`,`__debug__`,`__doc__`,`__import__`,`__name__`,`__loader__`,`__package__`,`__spec__`,`False`,`None`,`True`].map(e=>({label:e,type:`constant`})).concat(`ArithmeticError.AssertionError.AttributeError.BaseException.BlockingIOError.BrokenPipeError.BufferError.BytesWarning.ChildProcessError.ConnectionAbortedError.ConnectionError.ConnectionRefusedError.ConnectionResetError.DeprecationWarning.EOFError.Ellipsis.EncodingWarning.EnvironmentError.Exception.FileExistsError.FileNotFoundError.FloatingPointError.FutureWarning.GeneratorExit.IOError.ImportError.ImportWarning.IndentationError.IndexError.InterruptedError.IsADirectoryError.KeyError.KeyboardInterrupt.LookupError.MemoryError.ModuleNotFoundError.NameError.NotADirectoryError.NotImplemented.NotImplementedError.OSError.OverflowError.PendingDeprecationWarning.PermissionError.ProcessLookupError.RecursionError.ReferenceError.ResourceWarning.RuntimeError.RuntimeWarning.StopAsyncIteration.StopIteration.SyntaxError.SyntaxWarning.SystemError.SystemExit.TabError.TimeoutError.TypeError.UnboundLocalError.UnicodeDecodeError.UnicodeEncodeError.UnicodeError.UnicodeTranslateError.UnicodeWarning.UserWarning.ValueError.Warning.ZeroDivisionError`.split(`.`).map(e=>({label:e,type:`type`}))).concat([`bool`,`bytearray`,`bytes`,`classmethod`,`complex`,`float`,`frozenset`,`int`,`list`,`map`,`memoryview`,`object`,`range`,`set`,`staticmethod`,`str`,`super`,`tuple`,`type`].map(e=>({label:e,type:`class`}))).concat(`abs.aiter.all.anext.any.ascii.bin.breakpoint.callable.chr.compile.delattr.dict.dir.divmod.enumerate.eval.exec.exit.filter.format.getattr.globals.hasattr.hash.help.hex.id.input.isinstance.issubclass.iter.len.license.locals.max.min.next.oct.open.ord.pow.print.property.quit.repr.reversed.round.setattr.slice.sorted.sum.vars.zip`.split(`.`).map(e=>({label:e,type:`function`}))),_S=[Xv("def ${name}(${params}):\n	${}",{label:`def`,detail:`function`,type:`keyword`}),Xv("for ${name} in ${collection}:\n	${}",{label:`for`,detail:`loop`,type:`keyword`}),Xv("while ${}:\n	${}",{label:`while`,detail:`loop`,type:`keyword`}),Xv(`try:
	\${}
except \${error}:
	\${}`,{label:`try`,detail:`/ except block`,type:`keyword`}),Xv(`if \${}:
	
`,{label:`if`,detail:`block`,type:`keyword`}),Xv(`if \${}:
	\${}
else:
	\${}`,{label:`if`,detail:`/ else block`,type:`keyword`}),Xv("class ${name}:\n	def __init__(self, ${params}):\n			${}",{label:`class`,detail:`definition`,type:`keyword`}),Xv("import ${module}",{label:`import`,detail:`statement`,type:`keyword`}),Xv("from ${module} import ${names}",{label:`from`,detail:`import`,type:`keyword`})],vS=V_(mS,B_(gS.concat(_S)));function yS(e){let{node:t,pos:n}=e,r=e.lineIndent(n,-1),i=null;for(;;){let a=t.childBefore(n);if(!a)break;if(a.name==`Comment`)n=a.from;else if(a.name==`Body`||a.name==`MatchBody`)e.baseIndentFor(a)+e.unit<=r&&(i=a),t=a;else if(a.name==`MatchClause`)t=a;else if(a.type.is(`Statement`))t=a;else break}return i}function bS(e,t){let n=e.baseIndentFor(t),r=e.lineAt(e.pos,-1),i=r.from+r.text.length;return/^\s*($|#)/.test(r.text)&&e.node.to<i+100&&!/\S/.test(e.state.sliceDoc(i,e.node.to))&&e.lineIndent(e.pos,-1)<=n||/^\s*(else:|elif |except |finally:|case\s+[^=:]+:)/.test(e.textAfter)&&e.lineIndent(e.pos,-1)>n?null:n+e.unit}var xS=xf.define({name:`python`,parser:sS.configure({props:[Rf.add({Body:e=>bS(e,/^\s*(#|$)/.test(e.textAfter)&&yS(e)||e.node)??e.continue(),MatchBody:e=>bS(e,yS(e)||e.node)??e.continue(),IfStatement:e=>/^\s*(else:|elif )/.test(e.textAfter)?e.baseIndent:e.continue(),"ForStatement WhileStatement":e=>/^\s*else:/.test(e.textAfter)?e.baseIndent:e.continue(),TryStatement:e=>/^\s*(except[ :]|finally:|else:)/.test(e.textAfter)?e.baseIndent:e.continue(),MatchStatement:e=>/^\s*case /.test(e.textAfter)?e.baseIndent+e.unit:e.continue(),"TupleExpression ComprehensionExpression ParamList ArgList ParenthesizedExpression":qf({closing:`)`}),"DictionaryExpression DictionaryComprehensionExpression SetExpression SetComprehensionExpression":qf({closing:`}`}),"ArrayExpression ArrayComprehensionExpression":qf({closing:`]`}),MemberExpression:e=>e.baseIndent+e.unit,"String FormatString":()=>null,Script:e=>{let t=yS(e);return(t&&bS(e,t))??e.continue()}}),Qf.add({"ArrayExpression DictionaryExpression SetExpression TupleExpression":$f,Body:(e,t)=>({from:e.from+1,to:e.to-(e.to==t.doc.length?0:1)}),"String FormatString":(e,t)=>({from:t.doc.lineAt(e.from).to,to:e.to})})]}),languageData:{closeBrackets:{brackets:[`(`,`[`,`{`,`'`,`"`,`'''`,`"""`],stringPrefixes:[`f`,`fr`,`rf`,`r`,`u`,`b`,`br`,`rb`,`F`,`FR`,`RF`,`R`,`U`,`B`,`BR`,`RB`]},commentTokens:{line:`#`},indentOnInput:/^\s*([\}\]\)]|else:|elif |except |finally:|case\s+[^:]*:?)$/}});function SS(){return new jf(xS,[xS.data.of({autocomplete:hS}),xS.data.of({autocomplete:vS})])}function CS(e,t){let n=t.split(`
`),r=(n.shift()??``).replace(/^#\s*/,``),i=``;for(;n.length&&!n[0].trim();)n.shift();n[0]?.startsWith(`> `)&&(i=n.shift().slice(2));let a=[],o={},s=[],c=()=>{s.join(``).trim()&&a.push({t:`md`,src:s.join(`
`)}),s=[]};for(let t=0;t<n.length;t++){let r=n[t].match(/^:::(\w+)\s*(.*)$/);if(!r){s.push(n[t]);continue}c();let[,i,l]=r,u={};for(let e of l.matchAll(/(\w+)=(?:"([^"]*)"|(\S+))/g))u[e[1]]=e[2]??e[3];let d=[[`body`,[]]];for(t++;t<n.length&&n[t]!==`:::`;t++){let e=n[t].match(/^---\s*(\w*)$/);e?d.push([e[1]||`after`,[]]):d[d.length-1][1].push(n[t])}let f=e=>d.filter(t=>t[0]===e).map(e=>e[1].join(`
`).trim()),p=e=>f(e)[0]??``,m=u.id;if(!m)throw Error(`${e}: :::${i} block without id`);if(i===`lib`)o[m]=p(`body`);else if(i===`predict`){let t=d[0][1],n=t.filter(e=>/^- \[[ x]\] /.test(e)),r=n.findIndex(e=>e.startsWith(`- [x]`));if(r<0)throw Error(`${e}/${m}: no correct option`);a.push({t:`predict`,id:m,answer:r,why:p(`after`),q:t.filter(e=>!n.includes(e)).join(`
`).trim(),options:n.map(e=>e.slice(6))})}else if(i===`reflect`)a.push({t:`reflect`,id:m,q:p(`body`),answer:p(`after`)});else if(i===`code`)a.push({t:`code`,id:m,title:u.title??``,prompt:p(`body`),setup:p(`setup`),starter:p(`starter`),tests:p(`tests`),solution:p(`solution`),hints:f(`hint`),debrief:p(`debrief`)});else throw Error(`${e}: unknown block :::${i}`)}c();let l=t=>{if(t in o)return o[t];let n=a.find(e=>e.t===`code`&&e.id===t);if(!n||n.t!==`code`)throw Error(`${e}: #use: ${t} not found`);return n.setup+`
`+(n.solution||n.starter)},u=e=>e.replace(/^#use: (\S+)$/gm,(e,t)=>l(t));for(let e in o)o[e]=u(o[e]);for(let e of a)e.t===`code`&&(e.setup=u(e.setup));return{id:e,title:r,tagline:i,blocks:a}}var wS=[`#009bbf`,`#00a051`,`#e60012`,`#9c5e31`,`#00ada9`,`#c1a470`,`#9caeb7`,`#f39700`],TS=560,ES=300,DS=72,OS=28,kS=e=>e.replace(/[&<>]/g,e=>({"&":`&amp;`,"<":`&lt;`,">":`&gt;`})[e]),AS=e=>Math.abs(e)>=1e4||e!==0&&Math.abs(e)<.01?e.toExponential(1):+e.toPrecision(3)+``;function jS(e,t,n=ES){return`<svg viewBox="0 0 ${TS} ${n}" class="plot" role="img" aria-label="${kS(e||`plot`)}"><text x="${DS}" y="17" class="pt">${kS(e)}</text>${t}</svg>`}function MS(e,t,n){let r=t=>e.logx?Math.log10(t):t,i=t=>e.logy?Math.log10(t):t,a=t.flatMap(e=>e.x).map(r).filter(Number.isFinite),o=t.flatMap(e=>e.y).filter(e=>e!=null).map(i).filter(Number.isFinite);if(!a.length||!o.length)return jS(e.title,`<text x="${TS/2}" y="${ES/2}" text-anchor="middle" class="pa">nothing finite to plot (all NaN/inf?)</text>`);let[s,c,l,u]=[Math.min(...a),Math.max(...a),Math.min(...o),Math.max(...o)];s===c&&(--s,c+=1),l===u&&(--l,u+=1);let d=(u-l)*.05;l-=d,u+=d;let f=e=>DS+(r(e)-s)/(c-s)*460,p=e=>266-(i(e)-l)/(u-l)*238,m=``;for(let t=0;t<=4;t++){let n=l+(u-l)*t/4,r=266-238*t/4,i=s+(c-s)*t/4,a=DS+460*t/4;m+=`<line x1="${DS}" x2="532" y1="${r}" y2="${r}" class="pg"/><text x="64" y="${r+4}" text-anchor="end" class="pa">${AS(e.logy?10**n:n)}</text><text x="${a}" y="282" text-anchor="middle" class="pa">${AS(e.logx?10**i:i)}</text>`}return m+=`<text x="302" y="297" text-anchor="middle" class="pa">${kS(e.xlabel||``)}</text>`,e.ylabel&&(m+=`<text transform="translate(12 147) rotate(-90)" text-anchor="middle" class="pa">${kS(e.ylabel)}</text>`),jS(e.title,m+n(f,p))}function NS(e){if(e.kind===`line`)return MS(e,e.series,(t,n)=>e.series.map((r,i)=>{let a=``,o=!1;r.y.forEach((e,i)=>{let s=t(r.x[i]),c=e==null?NaN:n(e);Number.isFinite(s)&&Number.isFinite(c)?(a+=`${o?`L`:`M`}${s.toFixed(1)} ${c.toFixed(1)}`,o=!0):o=!1});let s=e.labels?.[i];return`<path d="${a}" fill="none" stroke="${wS[i%8]}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>`+(s?`<text x="528" y="${42+i*15}" text-anchor="end" class="pa" style="fill:${wS[i%8]}">${kS(s)}</text>`:``)}).join(``));if(e.kind===`scatter`)return MS(e,[{x:e.x,y:e.y}],(t,n)=>e.x.map((r,i)=>`<circle cx="${t(r).toFixed(1)}" cy="${n(e.y[i]).toFixed(1)}" r="2.75" fill="${wS[(e.c?.[i]??0)%8]}" fill-opacity=".85"/>`).join(``));let t=e.z,n=t.length,r=t[0]?.length??0,i=t.flat().filter(e=>e!=null),a=Math.min(...i),o=Math.max(...i),s=Math.min(460/r,26),c=OS+(e.xticks?14:0),l=c+s*n+8,u=``;return t.forEach((e,t)=>e.forEach((e,n)=>{let r=e==null?0:o===a?.5:(e-a)/(o-a);u+=`<rect x="${DS+n*s}" y="${c+t*s}" width="${s}" height="${s}" fill="${e==null?`#e60012`:`#009bbf`}" fill-opacity="${e==null?1:r.toFixed(3)}"><title>[${t}, ${n}] = ${e==null?`nan`:AS(e)}</title></rect>`})),e.xticks?.forEach((e,t)=>{u+=`<text x="${DS+(t+.5)*s}" y="${c-4}" text-anchor="middle" class="pa">${kS(e)}</text>`}),e.yticks?.forEach((e,t)=>{u+=`<text x="66" y="${c+(t+.5)*s+4}" text-anchor="end" class="pa">${kS(e)}</text>`}),u+=`<rect x="${DS}" y="${c}" width="${s*r}" height="${s*n}" fill="none" class="pg"/>`,jS(`${e.title}${e.title?` · `:``}min ${AS(a)}, max ${AS(o)} (hover a cell)`,u,l)}var PS=null,FS=!1,IS=null,LS=null;function RS(){FS=!1,PS=new Worker(new URL(`/assets/pyworker-CwhIkTOZ.js`,``+import.meta.url),{type:`module`}),PS.onmessage=e=>{let t=e.data;if(typeof t==`string`)LS?.plot(JSON.parse(t));else if(t.type===`ready`)FS=!0,LS?.loading(!1);else if(t.type===`out`)LS?.out(t.text);else if(t.type===`done`){let e=IS;IS=LS=null,e?.({status:t.status,msg:t.msg})}}}var zS=()=>IS!==null;function BS(e,t){return PS||RS(),LS=t,FS||t.loading(!0),new Promise(t=>{IS=t,PS.postMessage(e)})}function VS(){PS?.terminate(),PS=null;let e=IS;IS=LS=null,e?.({status:`stopped`,msg:``})}var HS=Object.assign({"./lessons/00-start.md":e,"./lessons/01-backprop.md":t,"./lessons/02-training-loop.md":n,"./lessons/03-tensors.md":r,"./lessons/04-bigram.md":i,"./lessons/05-mlp-lm.md":a,"./lessons/06-inside.md":o,"./lessons/07-ninja.md":s,"./lessons/08-optimizers.md":c,"./lessons/09-transformer.md":l,"./lessons/10-tokenization.md":u,"./lessons/11-debugging.md":d,"./lessons/12-research.md":f}),US=Object.keys(HS).sort().map(e=>CS(e.split(`/`).pop().replace(`.md`,``),HS[e])),WS=`ml-mastery:v1`,GS={};try{GS=JSON.parse(localStorage.getItem(WS)??`{}`)}catch{}var KS=e=>GS[e]??={},qS=()=>{try{localStorage.setItem(WS,JSON.stringify(GS))}catch{}},JS=e=>e.t===`predict`||e.t===`reflect`||e.t===`code`&&!!e.tests,YS=e=>{let t=e.blocks.filter(JS);return[t.filter(t=>GS[`${e.id}/${t.id}`]?.done).length,t.length]};function $(e,t=``,n=``){let r=document.createElement(e);return t&&(r.className=t),n&&(r.innerHTML=n),r}function XS(e,t,n,r){let i=!1,a=0,o=(t,n)=>{e.classList.add(`transitioning`),e.classList.toggle(`confirming`,n),setTimeout(()=>{e.innerHTML=t,e.classList.remove(`transitioning`)},90)};e.onclick=()=>{i?(clearTimeout(a),i=!1,o(t,!1),r()):(i=!0,o(n,!0),a=window.setTimeout(()=>{i=!1,o(t,!1)},2600))}}var ZS=W.theme({"&":{background:`var(--code)`,color:`var(--ink)`},".cm-gutters":{background:`var(--code)`,color:`var(--mute)`,border:`none`},".cm-activeLine, .cm-activeLineGutter":{background:`color-mix(in srgb, var(--ink) 5%, transparent)`},".cm-cursor":{borderLeftColor:`var(--metal)`},"&.cm-focused .cm-selectionBackground, .cm-selectionBackground":{background:`var(--sel) !important`},"&.cm-focused":{outline:`none`}}),QS=Ap(Ep.define([{tag:[Y.keyword,Y.controlKeyword,Y.definitionKeyword,Y.operatorKeyword],color:`var(--kw)`},{tag:[Y.string,Y.special(Y.string)],color:`var(--str)`},{tag:[Y.number,Y.bool,Y.null],color:`var(--num)`},{tag:[Y.comment],color:`var(--mute)`,fontStyle:`italic`},{tag:[Y.function(Y.variableName),Y.function(Y.propertyName),Y.definition(Y.function(Y.variableName))],color:`var(--fn)`},{tag:[Y.className,Y.definition(Y.className)],color:`var(--fn)`,fontWeight:`600`}])),$S=e=>C.parse(e,{async:!1}),eC=e=>String(e).padStart(2,`0`),tC=(e,t=``)=>`<svg class="${t}" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${e}"/></svg>`,nC={check:`M4.5 10.5l3.5 3.5 7.5-8`,next:`M4 10h12M11 5l5 5-5 5`,prev:`M16 10H4M9 5l-5 5 5 5`,play:`M7.5 5.2l7 4.8-7 4.8z`},rC=document.getElementById(`app`),iC=$(`nav`,`side`),aC=$(`main`);aC.id=`main`,aC.tabIndex=-1,rC.append(iC,aC);var oC=!1,sC=null;function cC(){let e=iC.querySelector(`.line`),t=e?.querySelector(`.st.on a`);if(!e||!t)return;let n=e.getBoundingClientRect(),r=t.getBoundingClientRect();e.style.setProperty(`--at-y`,`${r.top-n.top+r.height/2}px`)}function lC(e,t=!1){let[n,r]=US.map(YS).reduce((e,t)=>[e[0]+t[0],e[1]+t[1]],[0,0]),i=r?Math.round(n/r*100):0;oC?(iC.querySelector(`.total-d`).textContent=String(n),iC.querySelector(`.meter-fill`).style.setProperty(`--pct`,`${i}%`)):(iC.setAttribute(`aria-label`,`Course stations`),iC.innerHTML=`<div class="side-top">
        <a class="brand" href="#/"><span class="mark" aria-hidden="true">M</span><span class="brand-txt"><b>ML</b><span>From the metal</span></span></a>
        <div class="total"><span class="total-txt"><b class="total-d">${n}</b><span class="total-of">/ ${r}</span><span class="total-lbl">stops cleared</span></span><span class="meter" aria-hidden="true"><span class="meter-fill" style="--pct:${i}%"></span></span></div>
      </div>
      <ol class="line">${US.map((e,t)=>{let[n,r]=YS(e);return`<li class="st" data-id="${e.id}"><a href="#/${e.id}"><span class="dot" aria-hidden="true"></span><span class="sc">M ${eC(t)}</span><span class="tt">${e.title}</span><span class="pr">${r?`${n}/${r}`:``}</span></a></li>`}).join(``)}</ol>
      <button class="reset" type="button" title="Erase all saved code and progress">Reset progress</button>`,XS(iC.querySelector(`.reset`),`Reset progress`,`Confirm reset?`,()=>{GS={},qS(),mC()}),oC=!0),US.forEach(t=>{let[n,r]=YS(t),i=t.id===e,a=iC.querySelector(`.st[data-id="${t.id}"]`);a.classList.toggle(`on`,i),a.classList.toggle(`full`,r>0&&n===r),a.classList.toggle(`part`,n>0&&n<r);let o=a.querySelector(`a`);i?o.setAttribute(`aria-current`,`page`):o.removeAttribute(`aria-current`),a.querySelector(`.pr`).innerHTML=r?`${n}/${r}<span class="sr"> cleared</span>`:``}),t&&iC.querySelector(`.line .on`)?.scrollIntoView({block:`nearest`,inline:`center`}),cC(),sC||(sC=new ResizeObserver(cC),sC.observe(iC.querySelector(`.line`)),document.fonts?.ready.then(cC))}function uC(e,t){let n=KS(`${e.id}/${t.id}`),r=$(`section`,`stop predict ${n.done?`done`:``}`);r.innerHTML=`<span class="stop-dot" aria-hidden="true"></span>
    <div class="tag"><span class="kind">Predict</span><span class="badge">${tC(nC.check)}Cleared</span></div>
    <div class="q">${$S(t.q)}</div>`;let i=$(`div`,`opts`),a=$(`div`,`stop-foot`),o=t.options.map((t,r)=>{let a=$(`button`,`opt`,C.parseInline(t,{async:!1}));return a.type=`button`,a.onclick=()=>{n.choice??(n.choice=r,n.done=!0,qS(),s(),lC(e.id))},i.append(a),a});r.append(i,a);function s(){r.classList.toggle(`done`,!!n.done),n.choice==null?a.innerHTML=`<small class="note">Commit to an answer before reading on. Being wrong here is how the intuition gets built.</small>`:(o.forEach((e,r)=>{e.disabled=!0,e.classList.toggle(`right`,r===t.answer),e.classList.toggle(`wrong`,r===n.choice&&r!==t.answer),e.setAttribute(`aria-label`,`${e.textContent}${r===t.answer?` — correct answer`:r===n.choice?` — your answer, incorrect`:``}`)}),a.innerHTML=``,a.append($(`div`,`why ${n.choice===t.answer?`ok`:`no`}`,`<b>${n.choice===t.answer?`Correct.`:`Not quite.`}</b> ${$S(t.why)}`)))}return s(),r}function dC(e,t){let n=KS(`${e.id}/${t.id}`),r=$(`section`,`stop reflect ${n.done?`done`:``}`);r.innerHTML=`<span class="stop-dot" aria-hidden="true"></span>
    <div class="tag"><span class="kind">Explain it</span><span class="badge">${tC(nC.check)}Cleared</span></div>
    <div class="q">${$S(t.q)}</div>`;let i=$(`textarea`);i.setAttribute(`aria-label`,`Your explanation`),i.placeholder=`Write your explanation in your own words (a few sentences). The reference answer unlocks once you have written something.`,i.value=n.text??``;let a=$(`div`,`bar`),o=$(`button`,`btn`,`Compare with reference answer`);o.type=`button`;let s=$(`span`,`char-note`);a.append(o,s);let c=$(`div`,`why`);c.hidden=!n.done;let l=()=>{let e=i.value.trim().length;o.disabled=e<40&&!n.done;let t=Math.max(0,40-e);s.textContent=t>0?`${t} more character${t===1?``:`s`} to unlock`:`Ready to compare`,s.classList.toggle(`ready`,t===0)};i.oninput=()=>{n.text=i.value,qS(),l()};let u=()=>{c.hidden=!1,c.innerHTML=`<b>Reference answer.</b> ${$S(t.answer)}`,a.remove()};return o.onclick=()=>{n.done=!0,qS(),u(),r.classList.add(`done`),lC(e.id)},r.append(i,a,c),l(),n.done&&u(),r}function fC(e,t){let n=KS(`${e.id}/${t.id}`),r=!!t.tests,i=$(`section`,`stop card code ${r?`exercise`:`experiment`} ${n.done?`done`:``}`);i.innerHTML=`<span class="stop-dot" aria-hidden="true"></span>
    <div class="tag"><span class="kind">${r?`Exercise`:`Experiment`}</span><h2 class="title">${t.title}</h2>${r?`<span class="badge">${tC(nC.check)}Cleared</span>`:``}</div>`+(t.prompt?`<div class="prompt">${$S(t.prompt)}</div>`:``);let a=$(`div`,`editor`),o=$(`div`,`bar`),s=$(`pre`,`out`),c=$(`div`,`plots`),l=$(`div`,`verdict`);l.setAttribute(`aria-live`,`polite`);let u=$(`div`,`hints`),d=$(`div`,`bar extra-bar`),f=$(`div`,`sol-wrap`),p=$(`div`,`debrief-wrap`);i.append(a,o,l,s,c,u,d,f,p);let m=`${/Mac/.test(navigator.platform)?`⌘`:`Ctrl`}↵`,h=$(`button`,`btn primary`,`<span class="btn-content">${tC(nC.play,`ico-play`)}<span>${r?`Run &amp; check`:`Run`}</span><kbd aria-hidden="true">${m}</kbd></span>`);h.type=`button`,h.title=`Ctrl/Cmd + Enter`;let g=$(`button`,`btn`,`Stop`);g.type=`button`,g.hidden=!0;let _=$(`button`,`btn ghost`,`Reset code`);_.type=`button`,o.append(h,g,_);let v=new W({doc:n.code??t.starter,parent:a,extensions:[Ln.highest(Qc.of([{key:`Mod-Enter`,run:()=>(y(),!0)}])),Zy,Qc.of([Eg]),Nf.of(`    `),SS(),ZS,QS,W.updateListener.of(e=>{e.docChanged&&(n.code=e.state.doc.toString(),qS())})]});XS(_,`Reset code`,`Confirm reset?`,()=>{v.dispatch({changes:{from:0,to:v.state.doc.length,insert:t.starter}})});async function y(){if(zS())return;s.textContent=``,c.innerHTML=``,l.className=`verdict running`,l.textContent=`Running…`,h.disabled=!0,g.hidden=!1;let a=performance.now(),o=await BS({setup:t.setup,code:v.state.doc.toString(),tests:t.tests},{out:e=>{s.textContent+=e,s.scrollTop=s.scrollHeight},plot:e=>c.insertAdjacentHTML(`beforeend`,NS(e)),loading:e=>{l.textContent=e?`Loading Python (first run only, a few seconds)…`:`Running…`}});h.disabled=!1,g.hidden=!0;let u=((performance.now()-a)/1e3).toFixed(1);l.className=`verdict ${o.status}`,o.status===`pass`?(l.textContent=`All checks passed (${u}s).`,n.done=!0,i.classList.add(`done`)):o.status===`ok`?l.textContent=`Finished in ${u}s.`:o.status===`stopped`?l.textContent=`Stopped. The interpreter restarts on the next run.`:(l.textContent=(o.status===`fail`?`Check failed: `:``)+o.msg,r&&(n.fails=(n.fails??0)+1)),qS(),ee(),lC(e.id)}h.onclick=y,g.onclick=VS;let b=0,x=!1,S=!1;function ee(){let e=n.hints??0;for(;b<e&&b<t.hints.length;){let e=b;u.append($(`div`,`hint`,`<b>Hint ${e+1}.</b> ${$S(t.hints[e])}`)),b++}if(d.innerHTML=``,e<t.hints.length){let r=$(`button`,`btn ghost`,`Show hint ${e+1} of ${t.hints.length}`);r.type=`button`,r.onclick=()=>{n.hints=e+1,qS(),ee()},d.append(r)}if(t.solution&&r&&!x){let e=n.done||(n.fails??0)>=3,r=$(`button`,`btn ghost`,e?`Show reference solution`:`Solution unlocks after 3 failed attempts (${n.fails??0}/3)`);r.type=`button`,r.disabled=!e,r.onclick=()=>{x=!0;let e=$(`pre`,`solution`);e.textContent=t.solution,f.append(e),ee()},d.append(r)}d.hidden=d.childElementCount===0,n.done&&t.debrief&&!S&&(S=!0,p.append($(`div`,`debrief`,`<b>Debrief.</b> ${$S(t.debrief)}`)))}return ee(),i}var pC=null;function mC(){zS()&&VS(),pC?.disconnect();let e=location.hash.replace(/^#\//,``),t=Math.max(0,US.findIndex(t=>t.id===e)),n=US[t];lC(n.id,!0),document.title=`${n.title} · ML from the Metal`,aC.innerHTML=``;let r=$(`article`),[,i]=YS(n);r.append($(`header`,`head`,`<div class="station" aria-label="Station M ${eC(t)}"><span>M</span><b>${eC(t)}</b></div><div class="head-txt"><p class="kicker"><span>Chapter ${eC(t)}</span><span class="kicker-dot" aria-hidden="true">·</span><span>${i} stop${i===1?``:`s`}</span></p><h1>${n.title}</h1><p class="lede">${n.tagline}</p></div>`));let a=$(`div`,`route`);for(let e of n.blocks)e.t===`md`?a.append($(`div`,`prose`,$S(e.src))):e.t===`predict`?a.append(uC(n,e)):e.t===`reflect`?a.append(dC(n,e)):a.append(fC(n,e));let o=$(`footer`,`pager`);if(o.append($(`span`,`term-dot`,``)),US[t-1]){let e=$(`a`,`prev`,`${tC(nC.prev,`arr-prev`)}<span>M ${eC(t-1)} ${US[t-1].title}</span>`);e.href=`#/${US[t-1].id}`,o.append(e)}else o.append($(`span`,`prev-spacer`));if(US[t+1]){let[,e]=YS(US[t+1]),n=$(`a`,`next`,`<span class="chip"><span>M</span><b>${eC(t+1)}</b></span><span class="lbl">Next station · ${e} stops</span><span class="nm">${US[t+1].title}</span>${tC(nC.next,`arr`)}`);n.href=`#/${US[t+1].id}`,o.append(n)}else o.append($(`span`,`end-line`,`End of the line`));a.append(o);let s=()=>a.style.setProperty(`--line-end`,`${o.offsetHeight/2}px`);s(),pC=new ResizeObserver(s),pC.observe(o),r.append(a),aC.append(r),aC.scrollTop=0,window.scrollTo(0,0)}addEventListener(`hashchange`,mC),mC();