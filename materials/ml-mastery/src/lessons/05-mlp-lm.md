# The MLP language model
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

The bigram model is weak because it sees one character. Give it three characters of context and the count table needs 27³ = 19,683 rows; most of them would hold a handful of examples or none. Each context is treated as unrelated to every other context, so nothing learned about `emm` helps with `amm`.

The fix, from Bengio et al. (2003), is one of the most important ideas in the field. Give every character a small learned vector, an **embedding**. Feed the embeddings of the context characters into a neural network. Now two things happen:

- The network's size no longer depends on the number of possible contexts.
- Characters that behave similarly can be given similar vectors, and then the network *automatically* treats contexts containing them similarly. Knowledge transfers between contexts the table would have kept separate. This is **generalization**, and it comes from the representation.

The model:

```
context: 3 character indices
   -> look up each one's embedding in a table C (27 x 10)        3 vectors of size 10
   -> concatenate them                                           one vector of size 30
   -> hidden layer: tanh(x @ W1 + b1)                            100 neurons
   -> output layer: h @ W2 + b2                                  27 logits
   -> softmax, cross-entropy
```

## A grown-up engine

From here on you use `nanograd`, which ships with this course. It is your chapter 1 `Value`, with a NumPy array inside instead of a single float: same `_prev`, same `_backward` closures, same topological sort, and its backward passes are the ones you derived in chapter 3 (`dW = X.T @ dY`, sum over broadcast axes, and so on). Its API deliberately mirrors PyTorch.

:::code id=nanograd title="Meet nanograd"
Run this and compare the printed gradients with what you would have derived by hand. Then predict and check: what is `b.grad` if you change the loss to `(a @ w + b).sum() * 2`?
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

Each training example is now (three previous characters → next character). For the name `emma`, padding the start with `.`:

```
... -> e      ..e -> m      .em -> m      emm -> a      mma -> .
```

:::code id=dataset title="Build the dataset"
Write `build_dataset(words, block_size=3)`. For every name, slide a window: the input is the previous `block_size` character indices (padded at the start with 0, the index of `"."`), the target is the index of the next character; the name's final target is the end marker `"."`. Return `(X, Y)` as integer NumPy arrays of shapes `(n, block_size)` and `(n,)`.

`words`, `stoi`, `itos` are preloaded.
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
For each word start with `context = [0] * block_size`, then loop over the characters of `w + "."`.
--- hint
Inside the loop: record `(context, stoi[ch])` as an example **first**, then slide the window: `context = context[1:] + [stoi[ch]]`.
--- debrief
Look closely at the order of the two steps inside your loop: *record the example, then update the context*. If you update first, the context contains the answer, and the model will reach a wonderful loss by copying its input. That is **target leakage**, and it is how most too-good-to-be-true results are made. You will hunt exactly this bug in chapter 11.
:::

## Embeddings are just indexing

:::predict id=embshape
`C` is the embedding table with shape `(27, 10)`. `X` is a batch of contexts, an integer array of shape `(32, 3)`. What is the shape of `C[X]`?
- [ ] `(32, 10)`
- [ ] `(32, 30)`
- [x] `(32, 3, 10)`
- [ ] It raises an error: you cannot index with a 2D array
---
Indexing with an integer array replaces every integer by the row it selects. `X` has shape `(32, 3)`, each entry becomes a row of 10 numbers: `(32, 3, 10)`. To feed that to a linear layer you flatten the last two dimensions: `.reshape(-1, 30)`, which lays the three embeddings side by side: a concatenation. An embedding layer is nothing more than this lookup. And its backward pass is the mirror image: each row of `C` receives the sum of the gradients from every place it was used.
:::

:::code id=forward title="The forward pass"
`init_params()` (preloaded) returns a dict of nanograd Tensors: `C (27, 10)`, `W1 (30, 100)`, `b1 (100,)`, `W2 (100, 27)`, `b2 (27,)`. Write `forward(p, X)` that maps a batch of contexts `X` (integer array `(n, 3)`) to logits (a Tensor `(n, 27)`), following the model diagram above.

Tensors support `C[X]`, `.reshape(...)`, `@`, `+`, `.tanh()`. Preloaded data: `Xtr, Ytr, Xdev, Ydev`.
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
`emb = p["C"][X]` has shape `(n, 3, 10)`.
--- hint
Flatten to `(n, 30)` with `emb.reshape(-1, 30)`, then `(… @ p["W1"] + p["b1"]).tanh()`.
--- hint
Return `h @ p["W2"] + p["b2"]`. Return the logits, not probabilities: `cross_entropy` applies the softmax itself.
--- debrief
The loss at initialization printed about 3.30 = `log 27`. That is not luck: `init_params` scales the output weights `W2` by 0.01 so the initial logits are near zero and the initial prediction is near uniform. Chapter 6 is about why that matters and what happens when you get it wrong.
:::

## Minibatches

The training set has 182,000 examples. Computing the exact gradient over all of them for every single step is wasteful: a random sample of 32 examples gives a *noisy estimate* of the same gradient at a tiny fraction of the cost. It is far better to take many cheap, approximately-right steps than a few expensive exact ones. This is **stochastic gradient descent**, and with it comes a fact you must get used to: the training loss you log, measured on a different random batch each step, is itself noisy. A jagged loss curve is normal. Judge the trend.

## Finding a learning rate

The learning rate is the most important hyperparameter, and you do not have to guess it. Run a short experiment: start with a tiny learning rate and increase it exponentially over a few hundred steps, recording the loss. Then look at where the loss falls fastest and where it blows up.

:::code id=lrfind title="The learning-rate range test"
`forward`, `init_params` and the data are preloaded. Run it and study the plot: the x axis is the **exponent** of the learning rate (`-3` means `lr = 0.001`). Find three regions: too small to matter, productive, unstable.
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
In a range test like that one, the lowest loss on the curve occurs at some learning rate `lr*`. Which learning rate should you train with?
- [ ] Exactly `lr*`: it gave the lowest loss
- [x] Somewhat below `lr*`, in the region where the loss is still falling steeply
- [ ] Well above `lr*`, to train faster
- [ ] The smallest one tested, to be safe
---
The loss at each point of the sweep reflects the *accumulated* progress of all previous steps, so the curve's minimum lags behind: by the time the loss bottoms out, the learning rate is already at the edge of instability, and just beyond it the loss explodes. The useful region is the steep descent before the minimum, typically a factor of 3 to 10 below `lr*`. Here that suggests about `10**-1 = 0.1`. Then, late in training, when the loss plateaus, you **decay** the learning rate (say by 10x) to settle into the minimum instead of bouncing around it.
:::

## Train it, honestly

One more discipline before you train. A model with enough parameters can memorize its training set, so the training loss tells you little about whether it learned anything general. You split the data three ways:

- **Training set** (80%): used to compute gradients.
- **Dev / validation set** (10%): used to make decisions: hyperparameters, architecture, when to stop.
- **Test set** (10%): touched as rarely as possible, ideally once, to report the final number.

:::code id=train title="Beat the bigram"
Everything is preloaded: `forward`, `init_params`, `Xtr, Ytr, Xdev, Ydev`, and from nanograd `SGD(params, lr)` with `.zero_grad()`, `.step()` and a settable `.lr`.

Write the training loop: minibatch SGD that gets the **dev loss below 2.30**. A recipe that works: 10,000 steps, batch size 32, learning rate 0.1, decayed to 0.01 for the last 40% of the steps. Append each step's training loss (a float) to `losses`.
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
assert len(losses) >= 1000, f"expected a loss per training step in `losses`, found {len(losses)}"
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
Minibatch: `ix = np.random.randint(0, len(Xtr), 32)`, then use `Xtr[ix]` and `Ytr[ix]`.
--- hint
`loss = cross_entropy(forward(p, Xtr[ix]), Ytr[ix])`, then `opt.zero_grad()`, `loss.backward()`, `opt.step()`.
--- hint
Learning-rate decay: before `opt.step()`, set `opt.lr = 0.1 if step < 6000 else 0.01`.
--- debrief
About 2.23, against the bigram's 2.45, and the samples are starting to look like names. Two things to see in your plots. First, the raw loss is a thick noisy band: with 32 examples per batch, individual losses vary by ±0.3, so never read a single value; average. Second, look for the small drop at step 6000 in the smoothed curve: that is the learning-rate decay. With `lr = 0.1` the parameters jitter around the minimum because of gradient noise; lowering the rate lets them settle. Also: train and dev loss are nearly equal. The next card is about what that means.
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
