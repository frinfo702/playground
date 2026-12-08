# From here to research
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

A GPT-2-style model with embedding size `C`, `L` layers, vocabulary `V` and context length `T` has:

| Component | Parameters |
|---|---|
| Token embedding | `V * C` (shared with the output layer: **weight tying**, so it is counted once) |
| Position embedding | `T * C` |
| Each block: two layer norms | `2 * 2C` (a gain and a bias each) |
| Each block: attention | `3C * C + 3C` (query, key, value projections with biases) `+ C * C + C` (output projection) |
| Each block: MLP | `C * 4C + 4C` (expand) `+ 4C * C + C` (project back) |
| Final layer norm | `2C` |

:::predict id=where
In one transformer block of that design, which part holds the most parameters?
- [ ] The attention projections
- [x] The MLP
- [ ] The layer norms
- [ ] They are about equal
---
Attention has four `C × C` matrices: about `4C²`. The MLP has a `C × 4C` and a `4C × C` matrix: about `8C²`. So roughly **two thirds of each block's parameters are in the MLP**, and one third in attention; layer norms and biases are negligible. Attention gets the fame, but most of the weights, and plausibly much of the stored knowledge, sit in the MLPs. Per block the total is about `12C²`, which gives the quick formula for the whole network: **parameters ≈ 12 · L · C²**, plus embeddings.
:::

:::code id=params title="Count the parameters of GPT-2"
Write `gpt_params(vocab, block, n_layer, n_embd)` returning the exact parameter count of the model described in the table above (with weight tying, and biases as listed). Then check it against the well-known sizes: GPT-2 small is `(50257, 1024, 12, 768)`.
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
Translate the table row by row. Embeddings: `vocab * C + block * C`.
--- hint
One block: `2 * (2 * C)` for the layer norms, `(3 * C * C + 3 * C) + (C * C + C)` for attention, `(C * 4 * C + 4 * C) + (4 * C * C + C)` for the MLP.
--- hint
Total: embeddings + `n_layer` × block + `2 * C` for the final layer norm. Do not add a separate output layer: it is tied to the token embedding.
--- debrief
124,439,808: the "124M" in GPT-2's name, reproduced from a table. Notice that the token embedding alone is 38.6M, 31% of the model: at small scale the vocabulary dominates; at large scale the `12·L·C²` term does. When a paper says "a 7B model", you can now work backwards to plausible values of `L` and `C`, and when someone's parameter count is off by a factor of two, you will know before they do.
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

**Attention scales with the square of context.** Every token attends to every earlier token: `T²` affinities per head per layer. Doubling the context length quadruples the attention cost and memory. This is why context length is a scarce resource and why tokenization efficiency (chapter 10) matters.

**The loss you should see first.** `log(vocab)`. For GPT-2: `log(50257) ≈ 10.82`. If the first logged loss of a fresh model is 11.5 or 7.0, stop and find out why.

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
Suppose you had run each configuration **once** and happened to get `2.3956` for 100 hidden units and `2.3702` for 120. A colleague concludes: "The bigger model improves the loss by 0.025." Looking at the full table you just produced, what is the right response?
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

**1. Port your GPT to PyTorch.** Rewrite chapter 9 with `torch.nn` and train it on the "tiny Shakespeare" dataset (1 MB of text, character level). Target: a validation loss around 1.5 with a model of about 10M parameters. Before the first run, write down the loss you expect at step 0. Run the chapter 11 routine on your own code.

**2. Reproduce GPT-2 small.** Implement the exact architecture, load OpenAI's released weights into *your* module, and verify that you produce identical logits. This forces every detail (weight tying, pre-norm, the GELU variant, the attention bias) to be exactly right, and it is a bug hunt against a ground truth.

**3. An ablation study.** Take project 1 and answer one question properly: does pre-norm beat post-norm? How much do residual-scaled initializations matter at depth 12? Does warmup matter at this scale? Three seeds per configuration, one variable at a time, a plot with error bars, a paragraph of interpretation. This is a miniature research paper, and doing one teaches more about research than reading fifty.

**4. Implement a paper from scratch.** Pick one with a small core idea: LoRA (low-rank fine-tuning), rotary position embeddings, a KV cache for fast sampling, or dropout and label smoothing as regularizers. Reproduce one figure or table at small scale.

**5. Fine-tune and evaluate.** Take a small pretrained model, fine-tune it on a task you care about, and, the hard part, build an evaluation you trust: a held-out set, a baseline, a metric whose failure modes you have looked at by hand.

For every project, the deliverable is not only code. It is a short write-up: what you expected, what happened, what surprised you, and what you would do next. Writing it is where the understanding consolidates, and it is what other people can actually evaluate.

## The loop, once more

Predict. Build. Break. Explain.

It worked on a derivative of `a * b + c`, and it works on a research question. The people whose understanding you admire are, for the most part, people who have gone around that loop many thousands of times on problems small enough to finish, and who never let a surprising number pass without finding out why.

You have the tools to do the same. Close this tab, open an empty file, and build something.
