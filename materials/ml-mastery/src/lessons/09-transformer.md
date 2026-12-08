# Attention and the Transformer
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

One constraint shapes everything. A language model at position `t` predicts token `t + 1`, so it must only use tokens `0..t`. Information may flow from the past to the present, never from the future.

## The trick: aggregation is a matrix multiplication

Start with the crudest possible way for a token to "gather information from the past": **average** the vectors of all tokens up to and including itself.

With a loop that is trivial. The point of this section is to do it with one matrix multiplication, because that formulation is what turns into attention.

Take a `(T, T)` matrix `wei` and compute `wei @ x`, where `x` is `(T, C)`: one row vector per token. Row `t` of the result is `Σ_s wei[t, s] * x[s]`: a **weighted sum of all the token vectors, with weights given by row `t` of `wei`**. So `wei[t, s]` is "how much token `t` takes from token `s`". For a causal average, row `t` should have weight `1/(t+1)` on positions `0..t` and zero on the future: a lower-triangular matrix whose rows sum to 1.

:::code id=tril title="Averaging the past, without a loop"
Write `causal_average(x)` for `x` of shape `(T, C)`: return `(out, wei)` where `wei` is the `(T, T)` weight matrix described above and `out = wei @ x`, so that `out[t]` is the mean of `x[0..t]`. No Python loops. `np.tril(np.ones((T, T)))` gives a lower-triangular matrix of ones.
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
Start from `wei = np.tril(np.ones((T, T)))`. Row `t` has `t + 1` ones.
--- hint
Divide each row by its sum: `wei = wei / wei.sum(axis=1, keepdims=True)`. Then `out = wei @ x`.
--- debrief
Hold on to the picture of `wei`: a triangle, each row a probability distribution over the past. There is a second way to build the same matrix that seems needlessly roundabout: start with a matrix of **zeros**, set the entries above the diagonal to **-infinity**, and take a **softmax** along each row. `exp(0) = 1` for allowed positions, `exp(-inf) = 0` for the future, and normalizing gives the same uniform averages. The reason to prefer it: those zeros are *affinities* between tokens, and nothing says they must all be equal. Let the data decide them, and you have attention.
:::

## Self-attention

A uniform average treats every past token as equally relevant. Attention lets each token decide how much to take from each earlier token, **depending on the content of both**.

Every token emits three vectors, each a linear projection of its own representation `x`:

- a **query** `q`: "here is what I am looking for"
- a **key** `k`: "here is what I contain"
- a **value** `v`: "here is what I will hand over if you attend to me"

The affinity between token `t` (asking) and token `s` (answering) is the dot product of `t`'s query with `s`'s key: large when they align. Those affinities replace the zeros in the matrix above. Then exactly as before: mask the future with `-inf`, softmax each row, and use the resulting weights to average the **values**.

```python
q, k, v = x @ Wq, x @ Wk, x @ Wv            # each (T, head_size)
wei = q @ k.T / sqrt(head_size)             # (T, T) affinities
wei = masked so that the future is -inf
wei = softmax(wei, over each row)
out = wei @ v                               # (T, head_size)
```

That is the whole mechanism. Two details in it deserve a prediction each.

:::predict id=scale
The affinities are divided by `sqrt(head_size)`. Suppose you forget, with `head_size = 64` and queries and keys whose entries have unit variance. What happens at initialization?
- [ ] Nothing: softmax is invariant to scaling its inputs
- [x] The affinities have a standard deviation of about 8, so the softmax is nearly one-hot: each token attends to one other token, and gradients through the softmax are tiny
- [ ] The attention weights become uniform
- [ ] The weights no longer sum to 1
---
A dot product of two 64-dimensional vectors with unit-variance entries is a sum of 64 terms and has variance 64, standard deviation 8 (the `√fan_in` argument from chapter 6). Softmax is *not* scale-invariant: multiply its inputs by 8 and it sharpens dramatically toward a one-hot vector. So at initialization every token would attend almost entirely to a single, random other token, and a saturated softmax passes almost no gradient (the same pathology as a saturated tanh). Dividing by `√head_size` brings the affinities back to unit variance, so attention starts out diffuse and can learn where to focus. It is an initialization fix, built into the architecture.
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
Write `self_attention(x, Wq, Wk, Wv)`.

- `x`: `(B, T, C)`, a batch of sequences. `Wq`, `Wk`, `Wv`: `(C, head_size)`.
- Return `(out, wei)`: `out` of shape `(B, T, head_size)` and the attention weights `wei` of shape `(B, T, T)`.
- Causal: position `t` may attend only to positions `<= t`. Scale the affinities by `1/sqrt(head_size)` before the softmax.

Hints on mechanics: `np.swapaxes(k, -1, -2)` transposes the last two axes of a batched array; `np.triu(np.ones((T, T), dtype=bool), 1)` is `True` strictly above the diagonal; `np.where(mask, -np.inf, a)` replaces masked entries.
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
`q, k, v = x @ Wq, x @ Wk, x @ Wv`, each `(B, T, head_size)`. Affinities: `q @ np.swapaxes(k, -1, -2) / np.sqrt(head_size)`, shape `(B, T, T)`.
--- hint
Mask: `wei = np.where(np.triu(np.ones((T, T), dtype=bool), 1), -np.inf, wei)`. The `(T, T)` mask broadcasts over the batch.
--- hint
Stable softmax over the last axis: subtract `wei.max(axis=-1, keepdims=True)`, exponentiate, divide by the sum over `axis=-1` with `keepdims=True`. Then `out = wei @ v`.
--- debrief
Look at the heatmap: a lower triangle, each row a distribution over the past, no longer uniform. Notice also what the last test checked: the output at position `t` depends only on inputs up to `t`. This is why a transformer trains so efficiently. One forward pass over a sequence of length `T` produces `T` predictions, each using exactly the context it would have at generation time, all computed in parallel. The next card makes sure this has sunk in.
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

**Multiple heads.** One attention pattern per token is limiting: a token may want to look at the previous vowel *and* at the start of the word. So run several attention "heads" in parallel, each with its own query/key/value projections and a smaller `head_size = C / n_head`, and concatenate their outputs. In code this is done without a loop, by reshaping `(B, T, C)` to `(B, n_head, T, head_size)` so that the heads become a batch dimension. A final linear layer (`Wo`) mixes the heads' outputs.

**The MLP.** Attention moves information *between* positions; it does very little computation on it. So after tokens have communicated, each position processes what it gathered, independently, with a small two-layer MLP (expanding to `4C` hidden units and back). A block is therefore: **communicate, then compute**.

**Residual connections.** Instead of `x = f(x)`, every sub-layer does `x = x + f(x)`. Recall from chapter 1 what an addition does in the backward pass: it passes the gradient through unchanged. So there is an uninterrupted path for gradients from the loss to every layer, however deep the network. It also changes how to think about the model: there is one **residual stream** `x` running from input to output, and each attention and MLP layer reads from it and adds a small edit to it.

**Layer normalization.** Each sub-layer's input is normalized to zero mean and unit variance across the `C` features of each token (not across the batch: no coupling between examples, identical behavior in training and evaluation). Modern GPTs apply it *before* each sub-layer ("pre-norm"), which keeps the residual stream itself a clean sum.

```python
x = x + attention(layer_norm(x))       # communicate
x = x + mlp(layer_norm(x))             # compute
```

:::code id=multihead title="Multi-head attention with nanograd"
Write `attention(x, Wq, Wk, Wv, Wo, bo, n_head)` using nanograd Tensors so that it can be trained.

- `x`: Tensor `(B, T, C)`. `Wq, Wk, Wv, Wo`: Tensors `(C, C)`. `bo`: Tensor `(C,)`. `head_size = C // n_head`.
- Project `x` to queries, keys and values `(B, T, C)`, then split each into heads: `.reshape(B, T, n_head, head_size).transpose(1, 2)` gives `(B, n_head, T, head_size)`.
- Scaled, causally masked, softmaxed affinities `(B, n_head, T, T)`; weighted values `(B, n_head, T, head_size)`.
- Merge the heads back: `.transpose(1, 2).reshape(B, T, C)`, then apply the output projection: `out @ Wo + bo`.

Tensor methods you need: `@`, `*`, `.reshape`, `.transpose(a, b)` (swaps two axes; negative indices work), `.masked_fill(mask, value)` (use `-1e9` rather than `-inf`), `.softmax()` (over the last axis).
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
`q = (x @ Wq).reshape(B, T, n_head, head_size).transpose(1, 2)`, and the same for `k` and `v`.
--- hint
`att = (q @ k.transpose(-1, -2)) * head_size ** -0.5`, then `att = att.masked_fill(np.triu(np.ones((T, T), dtype=bool), 1), -1e9).softmax()`.
--- hint
`out = (att @ v).transpose(1, 2).reshape(B, T, C)`, and return `out @ Wo + bo`.
--- debrief
The reshape-and-transpose dance is the one genuinely fiddly part of a transformer, and it is purely bookkeeping: it lets one batched matrix multiplication serve all heads at once. A real bug to know about here: `reshape` and `transpose` are not interchangeable. Going from `(B, n_head, T, head_size)` straight to `.reshape(B, T, C)` without transposing first produces the right *shape* with scrambled contents, mixing different tokens together. No error, a model that trains poorly. Shapes matching is necessary, never sufficient.
:::

## Assemble the GPT

The complete model, for a batch of token indices `X` of shape `(B, T)`:

```
x = token_embedding[X] + position_embedding[0..T-1]          # (B, T, C)
for each block:
    x = x + attention(layer_norm(x))
    x = x + mlp(layer_norm(x))          # mlp(h) = relu(h @ W1 + b1) @ W2 + b2
x = layer_norm(x)
logits = x @ head                                             # (B, T, vocab)
```

:::code id=gpt title="Build and train a GPT"
Preloaded: your `attention`, `layer_norm(x, gain, bias)`, `init_gpt()`, `get_batch`, the data (`train_data`, `dev_data`: all names joined into one long stream with `.` between them), and the constants `VOCAB=27, BLOCK=16, N_EMBD=32, N_HEAD=4, N_LAYER=2`.

`init_gpt()` returns a dict `p` of Tensors: `wte (27, 32)`, `wpe (16, 32)`, `head (32, 27)`, `lnf.g`, `lnf.b`, and for each layer `l` (as `h0.…`, `h1.…`): `ln1.g`, `ln1.b`, `Wq`, `Wk`, `Wv`, `Wo`, `bo`, `ln2.g`, `ln2.b`, `W1 (32, 128)`, `b1`, `W2 (128, 32)`, `b2`.

Write `gpt_forward(p, X)` returning the logits `(B, T, 27)`. It must work for any `T <= BLOCK`. The rest of the cell trains it (this takes around half a minute) and samples from it.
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
Embeddings: `x = p["wte"][X] + p["wpe"][np.arange(T)]`. The position embedding `(T, C)` broadcasts over the batch.
--- hint
Inside the loop over `l`, with `g = lambda k: p[f"h{l}.{k}"]`: `x = x + attention(layer_norm(x, g("ln1.g"), g("ln1.b")), g("Wq"), g("Wk"), g("Wv"), g("Wo"), g("bo"), N_HEAD)`.
--- hint
Then the MLP: `h = layer_norm(x, g("ln2.g"), g("ln2.b"))` and `x = x + (h @ g("W1") + g("b1")).relu() @ g("W2") + g("b2")`. After the loop: `layer_norm(x, p["lnf.g"], p["lnf.b"]) @ p["head"]`.
--- debrief
That is a GPT. Not a simplified cousin of one: the same architecture as GPT-2, at about 1/5000 of the size (GPT-2 small has 12 layers, 768 dimensions, a vocabulary of 50,257 and a context of 1,024 tokens; the forward pass you wrote would not change). Check the things you now know how to check: the first loss was `log 27`; the dev loss is around 2.1 after a thousand steps, already below the MLP's 2.23 (the two are measured on slightly different splits of the same data, so read it as an indication, not a benchmark). Then look at the samples: at **temperature** 0.5 (logits divided by 0.5, sharpening the distribution) the names are safe and common-looking; at 1.5 they are inventive and increasingly broken. Temperature trades quality against diversity, and it is applied only at sampling time.
:::

Three details of that code are worth a second look, because they are in every real GPT:

- **Initialization.** `init_gpt` uses a standard deviation of 0.02 everywhere, except the last layer of each residual branch (`Wo`, `W2`), scaled down by `√(2 · n_layer)`. Each of the `2 · n_layer` branches adds to the residual stream; shrinking them keeps the stream's variance from growing with depth. Chapter 6, applied to residual networks.
- **Weight decay** is applied to the matrices only (`nanograd.AdamW` skips 1-D parameters): chapter 8.
- **The loss at initialization** is `log(vocab)`: chapter 4. It always is, or something is wrong.

:::reflect id=residual
Explain what residual connections do for (a) the backward pass and (b) the way you should picture the forward computation of a transformer. Why can a 100-layer residual network train when a 100-layer plain network cannot?
---
(a) Backward: `x_out = x_in + f(x_in)`. The derivative of the sum with respect to `x_in` contains an identity term, so the gradient arriving at `x_out` is passed to `x_in` unchanged, *plus* whatever flows through `f`. Stacking layers therefore gives the gradient a direct path from the loss to every layer. In a plain network the gradient must pass *through* every layer's weights and nonlinearity, being multiplied by a Jacobian each time; over 100 layers that product vanishes or explodes unless every factor is balanced perfectly. With residuals, even if every `f` contributes almost nothing, the identity path still delivers gradient, so every layer gets a usable signal from the first step. (b) Forward: instead of a pipeline in which each layer transforms the representation into a new one, picture a single residual stream that is initialized with the token and position embeddings and to which every attention and MLP layer *adds* an update. Each layer reads the current stream and writes a small correction; at initialization (with the small-output init) the corrections are near zero and the network is close to the identity, which is a benign starting point that deep plain networks do not have.
:::

## What you now know

- Aggregating over a sequence is multiplication by a weight matrix; attention makes the weights depend on content (query · key), masked so the future is invisible.
- Why the `1/√head_size`, why positional embeddings, why one sequence yields `T` training examples.
- A Transformer block is communicate (attention) then compute (MLP), each wrapped in a residual connection with pre-layer-norm.
- You wrote a GPT and trained it. Everything that separates it from a production model is scale, data, and the tokenizer, which is next.
