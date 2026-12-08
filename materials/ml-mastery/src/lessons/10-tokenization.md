# Tokenization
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

**Characters (or bytes).** Tiny vocabulary, nothing is ever out-of-vocabulary. But sequences become very long: a page of text is thousands of characters, the model's context window is finite, and attention costs grow with the square of the sequence length. The model also has to spend capacity re-learning, from scratch, that `t`, `h`, `e` together mean something.

**Words.** Short sequences, meaningful units. But the vocabulary is unbounded: names, typos, numbers, code, other languages. Anything unseen becomes an "unknown" token and its information is destroyed.

**Subword units.** The compromise that won: frequent words are single tokens, rare words are split into a few frequent pieces, and in the worst case into individual bytes, so nothing is ever unknown. The standard algorithm for building such a vocabulary is **byte-pair encoding** (BPE), used by the GPT family. It is short, and you will write all of it.

## Text is bytes

Before tokens, there is the question of what text *is*. A Python string is a sequence of Unicode code points, of which there are about 150,000 in use. **UTF-8** encodes each code point as one to four bytes: ASCII characters take one byte, most accented Latin letters two, most CJK characters three, emoji four. BPE starts from these bytes, so its initial vocabulary is exactly the 256 possible byte values, and any string in any language can be represented.

:::predict id=utf8
What is `len("héllo".encode("utf-8"))`?
- [ ] 5
- [x] 6
- [ ] 10
- [ ] It raises an error, because `é` is not ASCII
---
`h`, `l`, `l`, `o` are ASCII: one byte each. `é` (U+00E9) is outside ASCII and takes two bytes in UTF-8 (`0xC3 0xA9`). So 6 bytes for 5 characters. Two practical consequences. The number of bytes, characters and tokens of a text are three different numbers; never assume one from another. And not every byte sequence is valid UTF-8: a lone `0xA9` is a "continuation byte" with nothing to continue, which matters when you decode tokens one at a time, as you will see.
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

Each round the sequence gets shorter and the vocabulary grows by one. Stop when the vocabulary reaches the size you want. The classic example, `aaabdaaabac`:

```
aaabdaaabac          most frequent pair: "aa"  -> Z
ZabdZabac            most frequent pair: "Za" (or "ab")  -> Y
YbdYbac              most frequent pair: "Yb"  -> X
XdXac
```

Eleven tokens became five, with three new vocabulary entries. Notice that the new tokens can themselves be merged: `X` stands for `aaab`. Frequent long strings get built up step by step.

:::code id=primitives title="The two primitives"
Write:

- `get_stats(ids)`: a dict mapping each adjacent pair `(a, b)` in the list `ids` to the number of times it occurs.
- `merge(ids, pair, idx)`: a **new** list in which every occurrence of `pair` is replaced by the single token `idx`. Scan left to right; occurrences do not overlap (in `[1, 1, 1]`, merging `(1, 1)` gives `[idx, 1]`).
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
`get_stats`: iterate over `zip(ids, ids[1:])` and count with `counts[pair] = counts.get(pair, 0) + 1`.
--- hint
`merge`: walk with an index `i` and a `while` loop. If the tokens at `i` and `i + 1` match the pair, append `idx` and advance by 2; otherwise append `ids[i]` and advance by 1. Guard `i + 1` against running off the end.
--- debrief
Those two functions are the whole machinery. Everything else in a tokenizer is deciding *which* pair to merge (training) and *in what order* to apply the merges (encoding).
:::

:::code id=bpe title="Train, encode, decode"
`get_stats` and `merge` are preloaded. Write the tokenizer:

- `train_bpe(text, vocab_size)`: start from the UTF-8 bytes of `text`; perform `vocab_size - 256` merges, each time merging the most frequent pair (if several pairs tie, any of them is fine). Return `(merges, vocab)`: `merges` maps a pair to its new token id (256, 257, ... in order of creation); `vocab` maps every token id to the `bytes` it stands for (ids 0..255 map to the single bytes `bytes([i])`; a merged token's bytes are the concatenation of its two parts). Stop early if there are no pairs left.
- `encode(text, merges)`: bytes of `text`, then apply merges **in the order they were learned**: repeatedly find, among the pairs currently present, the one with the lowest merge id, and merge it; stop when no present pair is in `merges`.
- `decode(ids, vocab)`: concatenate the bytes of each token and decode as UTF-8 with `errors="replace"`.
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
Training loop: `for idx in range(256, vocab_size):` compute `stats = get_stats(ids)`; stop if empty; `pair = max(stats, key=stats.get)`; `ids = merge(ids, pair, idx)`; record `merges[pair] = idx` and `vocab[idx] = vocab[pair[0]] + vocab[pair[1]]`.
--- hint
Encoding: loop while `len(ids) >= 2`. Among the pairs present (`get_stats(ids)`), pick the one learned earliest: `min(stats, key=lambda p: merges.get(p, float("inf")))`. If that pair is not in `merges`, nothing more can be merged: break. Otherwise merge it and repeat.
--- hint
Decoding: `b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")`.
--- debrief
Look at the tokens it learned from names: pieces like `an`, `el`, `ar`, `li`, and name endings such as `a `, `na ` and `ah ` with the trailing space included, because *where a name ends* is a regularity too. Nobody told it about syllables; frequent pieces simply compress well. GPT-2's tokenizer is this algorithm run to 50,000 merges on web text (plus a rule that prevents merges across word boundaries and a few special tokens). Why must encoding apply merges in the order they were learned? Because later merges are defined in terms of earlier tokens: `aaab` can only form after `aa` and `aaa` exist.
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
Common short words are single tokens (usually including the leading space: `" the"` is one token), while longer or rarer words split into two or more pieces. Averaged over ordinary English, that comes to roughly 1.3 tokens per word, or about 4 characters per token. This is the conversion to keep in your head, because everything about a language model is denominated in tokens: context length, cost, speed, training-set size. It varies a lot by content: code, numbers, and languages under-represented in the tokenizer's training data cost far more tokens per character, which means such text is both more expensive and effectively given a shorter context.
:::

:::predict id=spelling
Language models have been notoriously bad at tasks like "how many times does the letter r appear in strawberry?" or reversing a word. What is the most direct explanation?
- [ ] They cannot count
- [x] They see tokens, not letters: the word arrives as one or a few opaque integers, and its spelling is not directly visible
- [ ] Their training data contains no spelling information
- [ ] The attention mechanism cannot attend to single characters
---
If `strawberry` arrives as, say, the tokens `str`, `aw`, `berry`, the model receives three integers. Nothing in the input says that the third one contains two r's; the model can only know that if it has memorized the spelling of each token from indirect evidence in training. Character-level tasks therefore require recalling facts about tokens rather than reading the input. The same mechanism explains weak arithmetic on long numbers (digits are chunked inconsistently: `1234` might be one token and `12345` two), sensitivity to leading spaces and capitalization (`"hello"`, `" hello"` and `"Hello"` are unrelated integers until the model learns otherwise), and odd behavior on rare strings. When a model fails strangely, look at the tokens.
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
