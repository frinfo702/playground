# Language modeling by counting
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

The dataset is 32,033 first names (`emma`, `olivia`, `ava`, ...). A model that has learned something about names can be sampled to produce new strings that *sound* like names.

A **bigram model** predicts the next character from the previous character only. One name actually contains several training examples. Take `emma`, and mark the start and the end with a special character `.`:

```
. -> e      e -> m      m -> m      m -> a      a -> .
```

Five examples: "names often start with e", "after e comes m", ..., "after a, names often end". The simplest possible way to learn these statistics is to count them.

:::code id=look title="Look at the data first"
The first rule of the craft: before any modeling, **look at the data**. Preloaded here: `words` (the list of names), `chars`, `stoi` (character to integer, with `"."` as 0) and `itos` (the reverse).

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
Write `bigram_counts(words, stoi)` returning a `(27, 27)` integer array `N` where `N[i, j]` is the number of times character `j` follows character `i` across all names. Use `"."` (index 0) as both the start and the end marker of every name.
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
For each word build the padded sequence `["."] + list(w) + ["."]`.
--- hint
`zip(s, s[1:])` yields every consecutive pair `(a, b)`. Increment `N[stoi[a], stoi[b]]`.
--- debrief
Hover over the heatmap. The first row is "how names start", the first column is "how names end", and the bright cells (`a.`, `n.`, `an`, `.a`) are the strongest regularities in the data. That table **is** the model: a bigram model has nothing else to know. Notice that some cells are exactly zero, for example `jq`. Hold that thought.
:::

## From counts to a model, and how to score it

Divide each row by its sum and row `i` becomes a probability distribution: `P[i, j]` = probability that `j` comes next, given that the current character is `i`.

Now the important question: **how good is this model?** We need a single number.

The model assigns a probability to every bigram in the dataset. A good model gives high probability to what actually happened. The **likelihood** of the data is the product of all those probabilities. A product of 228,146 numbers below 1 is absurdly small, so we take the log, which turns the product into a sum; we negate it, so that lower is better, like a loss; and we average, so the number does not depend on dataset size:

```
loss = average over all examples of  -log P(what actually came next)
```

This is the **average negative log-likelihood**, and it is the same cross-entropy loss you implemented in chapter 3. It is 0 for a model that predicts every next character with certainty, and grows as the model is surprised.

:::predict id=uniform
A model that has learned nothing assigns equal probability to all 27 characters, always. What is its loss?
- [ ] 0
- [ ] 1/27 ≈ 0.037
- [x] log(27) ≈ 3.30
- [ ] 27
---
Every example gets probability 1/27, so the loss is `-log(1/27) = log(27) ≈ 3.2958`. **Memorize how to produce this number.** For any classifier over `C` classes, "knows nothing" means loss `log(C)`. It is the reference point for everything: a freshly initialized network should start near it, a trained model must be well below it, and a loss *above* it means the model is not merely ignorant but confidently wrong. For a GPT with a 50,257-token vocabulary, the number is `log(50257) ≈ 10.82`.
:::

:::predict id=zero
With the plain normalized counts, what loss does the model assign to the name `andrejq`? (The bigram `jq` never occurs in the dataset.)
- [ ] About 3.3, like any unlikely name
- [ ] 0
- [x] Infinity
- [ ] It raises a division error
---
`P['j', 'q'] = 0`, so `-log(0) = inf`, and the average over the name is infinite. The model claims this name is *impossible*, which is overconfident nonsense: it only means we never saw it. The classical fix is **smoothing**: add a fake count (say 1) to every cell before normalizing, so nothing has probability zero. More smoothing pulls every distribution toward uniform. Remember this; in a few minutes you will see that it is the same thing as *weight regularization* in a neural network.
:::

:::code id=nll title="Probabilities and loss"
`N` (the counts over all names), `words`, `stoi` are preloaded. Write:

- `bigram_probs(N, smoothing)`: add `smoothing` to every count, then normalize so each **row** sums to 1. Returns a float `(27, 27)` array.
- `avg_nll(P, words, stoi)`: the average negative log-likelihood of all bigrams in `words` under `P`.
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
`P = (N + smoothing).astype(float)`, then divide by the row sums **with** `keepdims=True`.
--- hint
For the loss, loop over the same bigrams you counted. Accumulate `-np.log(P[stoi[a], stoi[b]])` and a count of how many bigrams you saw; return the ratio.
--- debrief
**2.45.** That is your first real baseline. Read it against the reference point: uniform is 3.30, and looking at one previous character brought it to 2.45. A useful way to feel a loss is to exponentiate it: `exp(2.45) ≈ 11.6`, the **perplexity**. The model is as uncertain as if it were choosing uniformly among about 11.6 characters, down from 27. Every later model in this course will be judged against 2.45. If one of them cannot beat a table of counts, it has a bug.
:::

:::code id=sample title="Sample from the model"
A language model generates by repeatedly sampling the next character from its predicted distribution and feeding it back in. `N`, `itos` are preloaded. Run it. The names are bad, but compare with sampling from the uniform model (swap the commented line): the bigram model has clearly learned *something*.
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
- **One linear layer**, no bias, no nonlinearity: `logits = X @ W` with `W` of shape `(27, 27)`.
- **Softmax** turns the logits into next-character probabilities; **cross-entropy** scores them.

Multiplying a one-hot row vector by `W` simply selects one row of `W`. So row `i` of `W` holds the logits for "what follows character `i`", and the network has exactly as many parameters as the count table has cells.

That observation also tells you how to implement it. Building 228,146 one-hot vectors and multiplying them by `W` is a slow way to select rows. Just index: `logits = W[xs]`. The backward pass follows from a rule you already know. Row `i` of `W` was used by every example whose current character is `i`; a value used many times receives the **sum** of the gradients from each use. So `dW[i]` is the sum of the rows of `dlogits` over the examples where `xs == i`. NumPy has a function for exactly this accumulation: `np.add.at(dW, xs, dlogits)`.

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
`softmax_cross_entropy(logits, y)` from chapter 3 is preloaded (returns `(loss, dlogits)`), along with `N`, `words`, `stoi`, `itos`. The dataset is built for you: `xs[k]` is the current character of example `k`, `ys[k]` the next one.

Write the training loop: 40 steps of full-batch gradient descent with learning rate 50, starting from `W = 0`. Record the loss of every step in `losses`. Forward by indexing, backward with `np.add.at`, as described above. (This takes several seconds: every step processes all 228,146 examples.)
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
Forward: `logits = W[xs]`, then `loss, dlogits = softmax_cross_entropy(logits, ys)`.
--- hint
Backward through the indexing: `dW = np.zeros((27, 27))`, then `np.add.at(dW, xs, dlogits)`. Update: `W -= 50 * dW`. Append `loss`.
--- debrief
Compare the two heatmaps: gradient descent rebuilt the count table. `exp(W[i, j])` plays the role of a count. That gives a precise meaning to two ideas you will use forever. **Initialization at zero** = all counts equal = the uniform model, which is why the first loss was exactly `log 27`. And **weight decay** (adding a penalty like `0.01 * (W**2).mean()` to the loss, pulling `W` toward 0) = pulling every distribution toward uniform = **smoothing**. Regularization is not an exotic trick; it is the neural version of "add one to every count". Also notice the learning rate: 50. There is nothing sacred about small learning rates. This loss surface is very flat (the gradient is averaged over 228,146 examples and spread over 729 weights), so it needs big steps.
:::

:::reflect id=whynll
Explain to a colleague why we minimize the *average negative log* of the probabilities rather than, say, maximizing the average probability assigned to the correct character. Include what the log does to a model that assigns a tiny probability to something that actually happened.
---
The quantity we care about is the probability the model assigns to the *whole* dataset, which (treating examples as independent) is the product of the per-example probabilities. Maximizing a product is equivalent to maximizing the sum of logs, which is numerically sane and decomposes into a per-example loss that can be averaged and minimized by stochastic gradient descent. The log also sets the right penalty: an event given probability 0.001 costs `-log(0.001) ≈ 6.9`, and probability 0 costs infinity, so the model is punished severely for being confidently wrong, which is exactly the behavior you want from something that outputs probabilities. Averaging raw probabilities would barely distinguish 0.001 from 0, and would not correspond to the likelihood of the data.
:::

## What you now know

- A language model predicts a distribution over the next token; its loss is the average negative log-likelihood.
- "Knows nothing" costs `log(vocabulary size)`. Know this number for whatever you train.
- A count table and a one-layer network are the same bigram model; the counts are its optimum: **2.45** on names.
- Smoothing and weight decay are the same idea.
- Always have a dumb baseline. A complicated model that cannot beat it is broken.

Next: more context, which the table cannot handle and the network can.
