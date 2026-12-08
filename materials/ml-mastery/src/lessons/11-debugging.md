# The debugging gym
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

**2. Establish what "good" looks like.** Know the loss of a model that knows nothing (`log(classes)`) and the score of a dumb baseline (predict the majority class; a bigram table; a linear model). Without these you cannot tell a bug from a hard problem.

**3. Verify the loss at initialization.** One batch, before any training. It should be near `log(classes)`.

**4. Overfit a tiny batch.** Take 8 or 16 examples and train on only those. A correct model with enough capacity must drive the loss to nearly zero. This is the single most valuable test in deep learning: it exercises the data path, the model, the loss, the gradients and the optimizer together, in seconds. If you cannot overfit 16 examples, there is a bug, and there is no point in training on a million.

**5. Check that every parameter is learning.** After one backward pass, every parameter should have a nonzero gradient. After a few steps, every parameter should have changed.

**6. Train for real, and watch.** Loss curves for train and dev, the gradient norm, update-to-data ratios, and above all the model's actual predictions on real examples.

**7. Be suspicious of good news.** A result that beats your expectations by a wide margin is, most of the time, a leak: the model has access to the answer.

The table to keep next to your keyboard:

| Symptom | First suspects |
|---|---|
| Loss stuck at exactly `log(classes)` | Inputs carry no information about labels: misaligned or shuffled labels, inputs zeroed, wrong tensor fed in |
| Loss plateaus at the variance of the targets (regression) | Model is predicting the mean: shape/broadcast bug in the loss, or inputs disconnected |
| Initial loss far from `log(classes)` | Bad initialization, wrong loss function, wrong axis in softmax, mis-scaled inputs |
| Cannot overfit a tiny batch | Gradient not reaching some parameters (cut graph), learning rate far off, model bug |
| Loss far *better* than any baseline, too quickly | Target leakage; evaluating on training data |
| Loss becomes `nan` | Learning rate too high, `log(0)`, `exp` overflow, division by zero, unnormalized inputs |
| Train loss great, dev loss poor | Overfitting, or train/dev preprocessing mismatch |
| Good metrics, bad-looking outputs | Metric bug, or the wrong thing is being measured |

Now use it. In each exercise below, the tests check the *outcome* (the model trains properly) so you can only pass by actually fixing the bug. Resist reading the code for typos first. Run it, state the symptom, look it up in the table, and add a `print` that confirms your hypothesis. That habit is what you are here to build.

## Bug 1

:::code id=bug1 title="The loss that will not move"
A linear classifier on three well-separated clusters. This should reach about 99% accuracy almost immediately. Run it, name the symptom, and fix the bug. (`make_blobs`, `Tensor`, `cross_entropy`, `randn`, `zeros`, `SGD` are preloaded.)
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
The symptom is "stuck at exactly `log(classes)`". The table says: the inputs carry no information about the labels. The model and optimizer are probably fine; look at what happens to the data.
--- hint
Step 1 of the routine: check that inputs and labels are still aligned after every transformation. Which transformation is applied here?
--- hint
`rng.permutation` is called twice, producing two *different* permutations: `X` and `y` are shuffled independently. Draw one permutation and index both arrays with it.
--- debrief
A loss pinned at exactly `log(classes)` is one of the most informative symptoms there is: the best the model can do is predict the class frequencies, which means that, from the model's point of view, the labels are random. Thirty-second diagnosis: after the shuffle, plot or print a few `(x, y)` pairs and see whether they still make sense. In real projects this bug appears as shuffling images and labels with different seeds, sorting one file list but not the other, or a `zip` over two data loaders.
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
assert _l[-1] < 0.05, f"final loss is {_l[-1]:.3f}, and the variance of the targets is {_y.var():.3f}. A loss equal to the target variance means the model predicts the MEAN for every input. Print the shapes of `pred`, `y` and `pred - y`."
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
A model whose loss equals the target variance is outputting the mean of `y` regardless of the input. Look at the learned weights: they went to zero. The inputs are being ignored. Now check shapes: what is the shape of `pred`? Of `y`? Of `pred - y`?
--- hint
`pred` is `(200, 1)` and `y` is `(200,)`. Their difference broadcasts to `(200, 200)`: every prediction is compared with *every* target. Make the shapes match: `y[:, None]`.
--- debrief
You predicted this bug in chapter 0. `(N, 1) - (N,)` gives an `(N, N)` matrix: each prediction is penalized for its distance to all the targets, and the best single answer to "be close to every target" is their mean. The loss decreases, the curve looks healthy, and the weights are driven to zero. The tell is the plateau value: exactly the variance of `y`. Thirty-second diagnosis: assert shapes at the loss, always. `assert pred.shape == y.shape` on the line before a loss is among the highest-value lines of code you can write.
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
Step 1: look at the data. Print the first few rows of `X` next to `Y` for a single name, decoded back to characters.
--- hint
In `build_dataset`, the context is updated with the current character *before* the example is recorded, so the last character of every context **is** the target. Record `(context, ix)` first, then slide the window.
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
Step 3: the loss at initialization should be `log(3) = 1.099`. What is it here?
--- hint
It is about 4.16, which is `log(64)`, and 64 is the batch size. The loss thinks there are 64 classes. Which operation in `nll` decides what the probabilities are normalized over?
--- hint
`exp.sum(axis=0, ...)` sums over the batch dimension, so each *column* sums to 1: a distribution over examples, for each class. Softmax must normalize over classes: `axis=1`.
--- debrief
The accuracy was perfect, and the model was still wrong: its "probabilities" were normalized over the batch rather than over the classes, so they were meaningless as probabilities, the loss value was meaningless, and anything downstream that relied on them (calibration, sampling, comparing losses between runs) would have been garbage. Accuracy only checks which logit is largest, and this broken objective happened to push the right one up. Two lessons. A good headline metric does not certify the pipeline. And the loss at initialization caught the bug instantly: `log(64)` instead of `log(3)` even told you *which* axis was wrong. In practice, do not hand-write this function at all: use the fused, numerically stable `cross_entropy`.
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
`W1` and `b1` have a gradient of exactly zero. Not small: zero. The loss does not depend on them as far as autograd can tell. Somewhere between the first layer and the loss, the computation graph is cut.
--- hint
`Tensor(np.clip(h.data, ...))` takes the raw array out of the graph and wraps it in a *brand-new* Tensor with no history. Everything before that line is invisible to `backward()`. Remove the line (tanh never needs this "safety"), or express the operation with Tensor methods.
--- debrief
Reaching into `.data` (in PyTorch: `.detach()`, `.item()`, `.numpy()`, or rebuilding a tensor with `torch.tensor(x)`) and then continuing the computation **cuts the graph**. Nothing fails; the layers upstream simply stop learning and the model trains as a weaker version of itself. On a real task you would have seen only "trains, but worse than expected", which is nearly impossible to diagnose from the loss curve. The tiny-batch test turned that vague underperformance into a hard failure, and the per-parameter gradient check located it in one print. Make both permanent habits: **overfit a small batch before every real run, and check that no parameter has a zero or missing gradient.**
:::

## What you practiced

Five bugs, and each one was caught by a cheap, generic check rather than by staring at code:

| Bug | Symptom | The check that catches it |
|---|---|---|
| Inputs and labels shuffled separately | loss stuck at `log(classes)` | look at `(x, y)` pairs after the pipeline |
| `(N, 1)` vs `(N,)` broadcast | loss plateaus at the target variance | assert shapes at the loss |
| Target inside the context | loss implausibly low | compare with baselines; look at the data |
| Softmax over the wrong axis | initial loss is `log(batch size)` | loss at initialization |
| Graph cut by `.data` | cannot overfit 16 examples | tiny-batch overfit; per-parameter gradients |

:::reflect id=routine
You are handed a training script for a new model. It runs, and the dev accuracy is "a bit disappointing". Before changing any hyperparameter, what do you do, in order, and what would each step rule out?
---
A good answer follows the routine and says what each step eliminates. (1) **Look at the data** as the model receives it, after all preprocessing: decoded inputs next to labels. Rules out misalignment, corrupted inputs, wrong labels, leakage visible to the eye. (2) **Compute the reference numbers**: the loss of a uniform prediction, and a trivial baseline's score. Without them "disappointing" has no meaning; with them you may discover the model is barely above (or suspiciously far above) the baseline. (3) **Check the loss at initialization** against `log(classes)`: rules out a broken loss, wrong axis, bad output scaling, mis-scaled inputs. (4) **Overfit a tiny batch** to near-zero loss: rules out a cut graph, a model that cannot represent the mapping, a broken optimizer step, a learning rate that is wildly off. (5) **Check per-parameter gradients and updates**: locates dead or disconnected parts. (6) Only then **read the curves**: train versus dev tells you whether the problem is underfitting (scale up, train longer) or overfitting (regularize, more data), and **look at the errors** the model actually makes. Hyperparameter tuning comes last because every earlier step can reveal a bug that no hyperparameter would fix, and tuning a buggy pipeline wastes compute and hides the bug further.
:::
