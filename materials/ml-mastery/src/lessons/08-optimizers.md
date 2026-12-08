# Optimizers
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

```
f(w) = 0.5 * (w[0]**2 + 50 * w[1]**2)         gradient: [w[0], 50 * w[1]]
```

A long valley: gentle along `w[0]`, fifty times steeper along `w[1]`. The minimum is at the origin.

:::predict id=maxlr
Consider the steep direction alone: `f = 0.5 * 50 * w**2`, gradient `50 * w`. A gradient step gives `w ← w - lr * 50 * w = (1 - 50 * lr) * w`. What is the largest learning rate for which this does not diverge?
- [ ] 1.0
- [ ] 0.5
- [x] 0.04
- [ ] 0.02
---
Each step multiplies `w` by `(1 - 50·lr)`. The iteration shrinks only if that factor is between -1 and 1, which requires `lr < 2/50 = 0.04`. In general, for curvature `c`, gradient descent is stable only for `lr < 2/c`. (At `lr = 0.02 = 1/c` the factor is 0: you land on the minimum in one step. Between 0.02 and 0.04 you overshoot and oscillate but still converge.) The consequence is brutal: **the steepest direction sets the speed limit for all directions**. With `lr < 0.04`, the gentle direction, with curvature 1, shrinks by a factor of at most `(1 - 0.04) = 0.96` per step. You crawl along the valley floor because of the valley walls.
:::

:::code id=gd title="Watch gradient descent struggle"
Run it. The left plot is the loss; the right is the path in the plane. Try `lr = 0.039` (just under the limit) and `lr = 0.041` (just over). Find, by experiment, the fixed learning rate that reaches the lowest loss in 100 steps, and notice how bad even that is.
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

**Momentum** keeps a running "velocity" `v` and steps along it:

```
v ← beta * v + g          # accumulate: old velocity decays by beta, new gradient is added
w ← w - lr * v
```

With `beta = 0.9`, a gradient that keeps pointing the same way builds up to a velocity of `1/(1 - beta) = 10` times the gradient: the effective learning rate along consistent directions is ten times larger, without raising the speed limit of the steep ones as much. A physical picture: a heavy ball rolling down the valley rather than a walker who forgets each step.

:::code id=momentum title="Implement momentum"
Write `sgd_momentum(grad_fn, w0, lr, beta, steps)`:

- `grad_fn(w)` returns the gradient at `w` (a NumPy array like `w`); `w0` is the starting point.
- Start with velocity zero. For each step: `v = beta * v + g`, then `w = w - lr * v` (this is PyTorch's convention).
- Return an array of shape `(steps + 1, len(w0))`: the starting point followed by the position after every step.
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
Initialize `w = np.array(w0, dtype=float)` (a copy) and `v = np.zeros_like(w)`.
--- hint
Each step: `v = beta * v + grad_fn(w)`, then `w = w - lr * v`, then `path.append(w.copy())`.
--- debrief
Same learning rate, and momentum ends about a thousand times lower. Note what it cost: one extra array the size of the parameters, and one hyperparameter that is almost always 0.9. Look at the path too: momentum overshoots and spirals in, like the heavy ball it imitates. A momentum that is too high for the problem makes the loss oscillate with a slow period, a signature worth remembering.
:::

## Adam: a learning rate per parameter

Momentum fixes the zigzag but still uses one learning rate for every parameter. In a deep network different parameters live at wildly different gradient scales: you saw in chapter 6 that the update-to-data ratios of different layers can differ by a factor of 100. The natural fix is to **normalize each parameter's step by the typical size of its own gradient**.

Adam (Kingma and Ba, 2014) keeps two running averages per parameter:

```
m ← beta1 * m + (1 - beta1) * g           # average gradient            (momentum; beta1 = 0.9)
v ← beta2 * v + (1 - beta2) * g**2        # average squared gradient    (scale;    beta2 = 0.999)

m_hat = m / (1 - beta1**t)                # bias correction, t = 1, 2, 3, ...
v_hat = v / (1 - beta2**t)

w ← w - lr * m_hat / (sqrt(v_hat) + eps)
```

The update is the (smoothed) gradient divided by its own (smoothed) magnitude. The **bias correction** exists because `m` and `v` start at zero: after one step `m = 0.1 * g`, an underestimate by a factor of 10. Dividing by `1 - beta1**t` (which is 0.1 at `t = 1` and approaches 1 later) undoes exactly that startup bias.

:::predict id=adamstep
Two parameters. On the first training step, one has gradient `0.0001`, the other has gradient `10000`. With Adam at `lr = 0.001`, how large is the first update to each?
- [ ] `1e-7` and `10`: proportional to the gradient
- [x] About `0.001` for both
- [ ] `0.001` for the large one, almost nothing for the small one
- [ ] Both are zero because `m` and `v` start at zero
---
At `t = 1`, after bias correction, `m_hat = g` and `v_hat = g²`, so the update is `lr * g / (|g| + eps) ≈ lr * sign(g)`. Both parameters move by about `lr = 0.001`, regardless of an eight-orders-of-magnitude difference in gradient. Adam is nearly **invariant to the scale of the gradient**: the learning rate is, roughly, the size of the step in parameter units. This is why `lr = 1e-3` or `3e-4` is a reasonable default across very different models, and why Adam tolerates badly scaled layers that would stall SGD. It also explains a subtle failure: a parameter whose gradient is pure noise still moves by about `lr` per step.
:::

:::code id=adam title="Implement Adam"
Write `adam(grad_fn, w0, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8)` with the update rule above. Return the trajectory, shape `(steps + 1, len(w0))`, like `sgd_momentum`. The step counter `t` used in the bias correction starts at 1.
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
Loop `for t in range(1, steps + 1):` so `t` starts at 1. Keep `m` and `v` as the raw running averages.
--- hint
Compute the corrected versions into **new** variables each step: `m_hat = m / (1 - beta1**t)`, `v_hat = v / (1 - beta2**t)`. Do not overwrite `m` and `v` with them.
--- hint
`w = w - lr * m_hat / (np.sqrt(v_hat) + eps)`: `eps` is added outside the square root.
--- debrief
The last test is the essence of Adam: scale the gradient by a million and nothing changes. The path shows the other side of that property. Both coordinates move at the same speed regardless of curvature, so the steep direction no longer dictates the pace of the gentle one. But since Adam's step size does not shrink as the gradient shrinks, it overshoots and jitters around the minimum at a scale set by `lr`. That is why Adam is almost always paired with a learning-rate schedule that decays toward the end.
:::

## AdamW: weight decay done right

**Weight decay** shrinks every weight slightly toward zero at each step. As you saw in chapter 4, it is the neural version of smoothing: it discourages large weights and with them overconfident, overfitted functions.

With plain SGD, weight decay is identical to adding an L2 penalty `0.5 * wd * w²` to the loss: the penalty's gradient, `wd * w`, is exactly the shrinkage. With Adam the two are **not** the same. If you add the penalty to the loss, its gradient passes through Adam's normalization and gets divided by `sqrt(v)`: parameters with large gradients get almost no decay, parameters with small gradients get a lot. **AdamW** (Loshchilov and Hutter, 2017) fixes this by *decoupling* the decay, applying it directly to the weights, outside the adaptive step:

```
w ← w - lr * wd * w                              # decay: the same proportional shrink for everyone
w ← w - lr * m_hat / (sqrt(v_hat) + eps)         # the usual Adam step
```

Two conventions worth knowing: weight decay is applied to weight matrices and embeddings, but **not to biases or normalization gains** (shrinking those toward zero makes no sense); and typical values are 0.01 to 0.1. AdamW is the default optimizer for transformers. `nanograd.AdamW` is this algorithm; its source is 15 lines, read it.

:::code id=compare title="SGD versus Adam on a real model"
Two five-layer tanh networks on the names data: one carefully initialized (Kaiming), one with weights of scale 1 as in chapter 6. Each is trained with SGD at `lr = 0.1` (found by a range test) and with AdamW at its default-ish `lr = 0.001`. Predict which combination suffers most, then run it (about ten seconds).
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

- **At the start**, the network is in a wild region: gradients are large and erratic, and Adam's estimates `v` are based on only a few samples. Big steps here can do damage that is hard to undo. So you **warm up**: increase the learning rate linearly from near zero over the first few hundred or thousand steps.
- **At the end**, you want to settle into a minimum rather than bounce around it (recall the drop in your loss when you decayed the rate in chapter 5). So you **decay**: the standard choice is half a cosine wave from the peak rate down to a small minimum.

Linear warmup followed by cosine decay is the schedule behind most modern language models.

:::code id=schedule title="Warmup and cosine decay"
Write `lr_at(step, max_lr, warmup, total, min_lr=0.0)` for 0-indexed `step`:

- **Warmup**, for `step < warmup`: linear, `max_lr * (step + 1) / warmup` (so the last warmup step reaches `max_lr`, and step 0 is not zero).
- **Cosine decay**, for `warmup <= step < total`: with `progress = (step - warmup) / (total - warmup)` going from 0 to 1, the rate is `min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))`.
- **After the end**, for `step >= total`: `min_lr`.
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
assert abs(_f(110) - 0.1) < 1e-12 and abs(_f(5000) - 0.1) < 1e-12, "at and after `total`, return min_lr"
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
Three cases, checked in order: `step < warmup`, then `step >= total`, then the cosine in between.
--- hint
`0.5 * (1 + cos(pi * progress))` goes smoothly from 1 (at progress 0) to 0 (at progress 1). Scale it by `(max_lr - min_lr)` and add `min_lr`.
--- debrief
In a training loop this is one line: set the optimizer's learning rate to `lr_at(step, ...)` before each step. The cosine shape is not magic; what matters is the structure: a short ramp up, a long time near the peak, a smooth approach to a small final rate.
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
The gradient estimate is an average of independent per-example gradients, and the standard deviation of an average of `B` independent terms falls as `1/√B`. Four times the batch (four times the compute per step) buys only a factor of 2 less noise. That is why enormous batches give diminishing returns per unit of compute, and why the practical rule is: use the largest batch that fits your hardware efficiently, then tune the learning rate (bigger batches tolerate, and usually want, a larger learning rate).
:::

:::reflect id=warmup
Explain why warmup helps, particularly with Adam. What is unreliable in the first steps of training, and what could a full-size step do?
---
Three things are unreliable early on. (1) Adam's second-moment estimate `v` has seen only a few gradients, so the per-parameter step sizes it implies are noisy; a parameter whose first few gradients happened to be tiny gets a disproportionately large normalized step. (2) The network is at its random initialization, a region where gradients are large and point in directions that change quickly; the local linear approximation is trustworthy only over very short distances. (3) Early large updates can push units into saturation or grow some weights so much that the damage persists (dead units, a wrecked output layer), and the rest of training is spent recovering. Starting with a small learning rate and ramping up lets the statistics stabilize and lets the network move to a better-conditioned region before taking full-size steps.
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

A sound default for a new transformer: AdamW, `lr` around `3e-4` to `1e-3`, betas `(0.9, 0.95)` or `(0.9, 0.999)`, weight decay 0.1 on matrices only, warmup then cosine decay, gradient clipping at 1.0. You now know what each of those words buys.
