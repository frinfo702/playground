# Looking inside a network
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

In chapter 5 the function `init_params` was handed to you, with some suspicious constants in it (`scale=0.3`, `scale=0.01`). Here is what happens without them, when every parameter is simply drawn from a standard normal distribution, which is what most people write first.

:::code id=bad title="A careless initialization"
Preloaded: the names data (`Xtr, Ytr`), `forward(p, X)`, `preact(p, X)` (the hidden layer's input, before the tanh), `train(p, steps)` and `smooth`. Run this and look at three things: the first loss, the shape of the loss curve, and the histogram of hidden activations.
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
The loss at initialization is 26, far above `log 27 = 3.30`. What does that say about the network's initial predictions?
- [ ] They are close to uniform over the 27 characters
- [x] They are extremely confident, and wrong
- [ ] They are all exactly zero
- [ ] Nothing: the initial loss is random and carries no information
---
A loss of 26 means the correct character receives a probability around `exp(-26)`. The only way to do that badly is to put nearly all the probability mass on some *other* character: the random logits are large (tens of units apart), and softmax turns large differences into near-certainty. The network starts out confidently wrong, and the first hundred steps of training are wasted on the trivial job of shrinking the logits: that is the steep part of the hockey stick. The fix is to make the logits small at initialization, so the prediction starts near uniform. The last layer computes `h @ W2 + b2`, so: small `W2`, zero `b2`.
:::

## Saturation: where gradients go to die

Now the histogram. Recall the backward pass of tanh from chapter 1: `dz = dh * (1 - h²)`.

:::predict id=saturate
A hidden neuron outputs `h = 0.999` for some example. An incoming gradient `dh` arrives during backprop. Roughly how much of it passes through the tanh to the neuron's weights?
- [ ] All of it
- [ ] About half
- [x] About 0.2%
- [ ] It is amplified
---
`1 - 0.999² ≈ 0.002`. The neuron is in the flat tail of the tanh, where changing its input barely changes its output, so the loss is nearly insensitive to its weights and the gradient is multiplied by almost zero. This is **saturation**. If a neuron is saturated for *every* example, it receives no gradient at all and can never learn: a **dead neuron**. The same happens to a ReLU neuron whose input is negative for every example (gradient exactly zero, forever), which can be caused by bad initialization or by one oversized update that knocks it out during training. Your histogram shows most activations in the saturated region: the network is learning with most of its gradient signal switched off.
:::

Why are the pre-activations so large? Each one is a sum: `Σ x_i * w_i` over the 30 inputs.

:::predict id=fanin
The 30 inputs `x_i` and the 30 weights `w_i` are all independent with mean 0 and standard deviation 1. What is the standard deviation of the pre-activation `Σ x_i * w_i`?
- [ ] 1
- [x] √30 ≈ 5.5
- [ ] 30
- [ ] 1/√30 ≈ 0.18
---
Variances of independent terms add. Each product `x_i * w_i` has variance 1, so the sum of 30 of them has variance 30 and standard deviation `√30 ≈ 5.5`. A tanh fed values with a spread of 5.5 is saturated most of the time. To keep the pre-activation at a standard deviation near 1, scale the weights by `1/√fan_in`, where `fan_in` is the number of inputs to the neuron. That single idea is what the Xavier/Glorot and Kaiming/He initialization schemes are. Kaiming initialization adds a **gain** that compensates for the nonlinearity squashing the signal: `std = gain / √fan_in`, with gain `5/3` for tanh and `√2` for ReLU.
:::

:::code id=init title="Fix the initialization"
Rewrite `init_params` so that the network starts healthy. Keep the same keys and shapes (`H=200`, `E=10`). The tests measure, on the first 1000 training examples:

- loss at initialization **below 3.4**
- fraction of saturated hidden activations (`|h| > 0.99`) **below 20%**
- the hidden layer must still be alive: standard deviation of `h` **above 0.3**

`randn(*shape, scale=s)` multiplies standard normal samples by `s`; `zeros(*shape)` gives zeros.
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
Two separate problems, two separate fixes. First the loss: the logits are `h @ W2 + b2`. Make them near zero at initialization.
--- hint
`"W2": randn(H, 27, scale=0.01)` and `"b2": zeros(27)` give an initial loss near 3.30. Do not set `W2` to exactly zero as a habit: for hidden layers that would be fatal, and small random values are just as good here.
--- hint
For saturation: the hidden layer has `fan_in = 3 * E = 30`. Use `randn(3 * E, H, scale=(5/3) / (3 * E)**0.5)` for `W1` and `zeros(H)` for `b1`.
--- debrief
Compare the training curve with the one from the careless version: the hockey stick is gone, because the network no longer spends its first steps undoing its own initialization, and it ends lower after the same number of steps. Since every extra layer multiplies these effects, the damage from bad initialization grows with depth: this shallow model survived it, a deep one would not train at all. The habit to take away: **before training anything, compute the loss on one batch and compare it with `log(number of classes)`.** It takes ten seconds and catches a whole family of bugs (bad init, wrong loss, mislabeled data, a broken output layer).
:::

## Depth makes it a balancing act

In a deep network each layer multiplies the scale of the signal by some factor. If the factor is below 1, activations shrink toward zero layer by layer (and so do the gradients flowing back): **vanishing**. If it is above 1, a tanh network saturates and a ReLU network explodes. The gain in Kaiming initialization is the value that keeps the factor at about 1.

:::code id=deep title="Six layers, four gains"
Pure NumPy, forward pass only: push random data through six tanh layers of width 100, with weights scaled by `gain / sqrt(fan_in)`. Run it and read the table: what happens to the standard deviation and the saturation as you go deeper, for each gain? Which gain keeps the layers looking the same?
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

```
xhat = (x - mean_over_batch) / sqrt(var_over_batch + eps)
out  = gamma * xhat + beta
```

Standardizing is differentiable, so gradients flow through it (you will derive that backward pass in the next chapter). `gamma` and `beta` are learned per-neuron parameters, initialized to 1 and 0, that let the network undo the normalization where it wants to.

There is a catch. During training the output for one example now depends on the *other examples in the batch*. At inference time you want to process a single example, deterministically. So the layer keeps **running averages** of the mean and variance it sees during training, and uses those fixed numbers in evaluation mode. A batch-norm layer therefore behaves differently in training and in evaluation, and that is a rich source of bugs.

:::code id=batchnorm title="Implement batch norm (forward)"
Complete `BatchNorm1d.__call__` (plain NumPy, forward pass only).

- **Training mode** (`self.training` is `True`): normalize with the mean and variance of the batch (over axis 0; use the plain `x.var(axis=0)`), then update the running statistics: `running = (1 - momentum) * running + momentum * batch_value`.
- **Evaluation mode**: normalize with `running_mean` and `running_var`; do not update them.
- In both modes return `gamma * xhat + beta`, with `xhat = (x - mean) / sqrt(var + eps)`.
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
Branch on `self.training` to choose `mean` and `var`; everything after that is shared between the two modes.
--- hint
Training branch: `mean, var = x.mean(axis=0), x.var(axis=0)`, then update both running statistics with the momentum formula.
--- hint
Shared ending: `xhat = (x - mean) / np.sqrt(var + self.eps)`; `return self.gamma * xhat + self.beta`.
--- debrief
You have just implemented the layer that made very deep networks routinely trainable, and also the layer with the worst reputation for bugs. The classic ones: evaluating in training mode (results depend on what else is in the batch; a batch of one gives garbage), tiny batches (noisy statistics), and train/test distribution shift (running statistics no longer match the data). That is why modern architectures prefer normalizations that do not couple examples: **layer norm**, which normalizes across the *features of one example* instead of across the batch, behaves identically in training and evaluation. It is what transformers use, and you will write it in chapter 9.
:::

:::predict id=bnbias
A linear layer `x @ W + b` is immediately followed by batch normalization. What is the role of the bias `b`?
- [ ] It sets the mean of the normalized output
- [x] None: it is subtracted out again, and its gradient is exactly zero
- [ ] It doubles the effective learning rate of `beta`
- [ ] It prevents division by zero
---
Batch norm subtracts the batch mean of each column. Adding a constant `b` to a column shifts its mean by exactly `b`, so the subtraction removes it: the output does not depend on `b` at all, hence its gradient is zero and it never changes. It is a wasted parameter; the batch-norm `beta` does the job of a bias instead. This is why you see `nn.Linear(..., bias=False)` in front of normalization layers in well-written code.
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

```
ratio = std(lr * grad) / std(weights)
```

A widely used rule of thumb (Karpathy's) is that this should be around `1e-3`, that is `-3` on a log10 scale. Far above (say `-1`): the weights are being thrown around; the learning rate is too high for that layer. Far below (say `-5`): that layer is barely learning; the learning rate is too low, or its gradients are vanishing.

:::code id=ratio title="Watch the update ratio"
Run it with the given learning rate of 0.1. Then try `lr = 1.0` and `lr = 0.001` and see where the curves sit. The rule of thumb is the line at `-3`.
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

Notice the output layer `W2` in that plot: its ratio sits near `-1`, two orders of magnitude above the others, and comes down only slowly. That is a side effect of the fix you made earlier. Shrinking `W2` by 100 to get a sane initial loss made its *data* tiny, so the same update is relatively huge, until the weights have grown. Diagnostics interact; you learn to read them together.

:::reflect id=bn
Batch normalization makes training much less sensitive to initialization. Explain why, and then name at least two costs or risks it introduces.
---
Bad initialization hurts by producing pre-activations with the wrong scale: too large and the nonlinearity saturates (gradients vanish), too small and the signal dies out, and the error compounds with depth. Batch norm removes the dependence on scale directly: whatever the weights are, each neuron's pre-activation is re-standardized to zero mean and unit variance over the batch, at every layer and at every step, so the nonlinearity always operates in its useful range. Costs: (1) each example's output depends on the other examples in its batch, which is a mathematically odd coupling and acts as noise; (2) training and evaluation behave differently (batch statistics versus running averages), a classic source of bugs, e.g. forgetting to switch to evaluation mode, or evaluating on data whose statistics differ; (3) it performs poorly with small batches, where the statistics are noisy; (4) it makes the preceding bias redundant, and more generally makes the code harder to reason about. These are the reasons layer norm and similar per-example normalizations replaced it in transformers.
:::

## What you now know

Three instruments, in the order you use them:

| Check | Healthy | If not |
|---|---|---|
| Loss at initialization | ≈ `log(classes)` | output layer too large; wrong loss; broken labels |
| Activation histograms | spread out, little mass at the extremes | rescale weights by `gain / √fan_in`; add normalization |
| Update-to-data ratio | around `1e-3` | adjust the learning rate; look for vanishing gradients |

Plus the mechanics of batch norm and why its train/eval split is dangerous. Next, you take the autograd engine away again and backpropagate through this network by hand, including through batch norm.
