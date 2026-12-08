# Start here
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

**Type the code.** Do not paste it. The details you would skip when reading (an axis, a `keepdims`, a `+=`) are exactly the details that matter.

**Read the numbers.** When a cell prints a loss, ask whether that number is plausible before you move on. You will be taught what plausible means, starting in chapter 4.

## How the cells work

The code cells run real Python with NumPy, inside your browser (the interpreter is downloaded once, on your first run, so that one takes a few seconds). There is no server and nothing to install. Each run starts from a clean namespace, so cells never depend on hidden state from earlier cells: what you see in the editor, plus whatever the card says is preloaded, is everything.

Two small libraries ship with the course:

- `lab` draws plots under the cell: `lab.plot`, `lab.hist`, `lab.imshow`, `lab.scatter`.
- `nanograd` is a ~200 line autograd engine. You will build its scalar ancestor yourself in chapter 1, and use it from chapter 5 on.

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
`a` has shape `(3,)` and `b` has shape `(3, 1)`. What is the shape of `a + b`?
- [ ] `(3,)`
- [ ] `(3, 1)`
- [x] `(3, 3)`
- [ ] It raises an error
---
NumPy lines the shapes up from the right: `(3,)` is treated as `(1, 3)`, and then both size-1 dimensions are stretched, giving `(3, 3)`. No error, no warning. This exact silent broadcast, usually between predictions of shape `(N, 1)` and labels of shape `(N,)`, is one of the most common bugs in real training code: the loss still goes down, just toward the wrong thing. You will meet it again in chapter 11, where you have to find it in a broken training script.
:::

## A first exercise

Exercises have tests. The message of a failed test is written to help you, so read it.

:::code id=first title="Standardize the columns"
Write `standardize(X)`: for a 2D array `X` of shape `(N, D)`, return a new array where every **column** has mean 0 and standard deviation 1. No Python loops.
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
`X.mean(axis=0)` collapses the rows and leaves one number per column: shape `(D,)`.
--- hint
`(N, D) - (D,)` broadcasts the way you want here: the `(D,)` vector is subtracted from every row.
--- debrief
`axis=0` means "the axis that disappears". You reduced over rows, so one value per column survived, and broadcasting put it back. You will write this exact pattern, with gradients flowing through it, when you implement batch normalization in chapter 6.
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
