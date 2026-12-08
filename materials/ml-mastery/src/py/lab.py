"""lab: tiny plotting helpers. In the browser they draw under the cell; elsewhere they are no-ops."""
import json
import math
import numpy as np

try:
    from js import postMessage as _post  # only exists inside the Pyodide worker
except ImportError:
    _post = None


def _clean(a):
    """numpy -> nested lists, with NaN/inf turned into None (JSON has no NaN)."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        v = float(a)
        return v if math.isfinite(v) else None
    return [_clean(x) for x in a]


def _emit(kind, **kw):
    if _post:
        _post(json.dumps({"type": "plot", "kind": kind, **kw}))


def plot(*series, labels=None, title="", xlabel="", ylabel="", logy=False, logx=False):
    """Line plot. Each series is either ys or an (xs, ys) pair.
    plot(losses)   plot(train, dev, labels=['train', 'dev'])   plot((lrs, losses), logx=True)"""
    out = []
    for s in series:
        if isinstance(s, tuple) and len(s) == 2:
            xs, ys = s
        else:
            ys = s
            xs = np.arange(len(ys))
        out.append({"x": _clean(xs), "y": _clean(ys)})
    _emit("line", series=out, labels=labels, title=title, xlabel=xlabel, ylabel=ylabel, logy=logy, logx=logx)


def scatter(x, y, c=None, title=""):
    """Scatter plot; c is an optional integer class per point (used for color)."""
    _emit("scatter", x=_clean(x), y=_clean(y), c=None if c is None else np.asarray(c).astype(int).tolist(), title=title)


def hist(*datas, bins=50, labels=None, title=""):
    """Histogram(s) of one or more arrays, drawn as overlaid density curves."""
    out = []
    for d in datas:
        d = np.asarray(d, dtype=float).ravel()
        d = d[np.isfinite(d)]
        h, edges = np.histogram(d, bins=bins, density=True)
        out.append({"x": _clean((edges[:-1] + edges[1:]) / 2), "y": _clean(h)})
    _emit("line", series=out, labels=labels, title=title, xlabel="value", ylabel="density", logy=False, logx=False)


def imshow(m, title="", xticks=None, yticks=None):
    """Heatmap of a 2D array. xticks/yticks: optional lists of labels."""
    m = np.asarray(m, dtype=float)
    assert m.ndim == 2, f"imshow needs a 2D array, got shape {m.shape}"
    _emit("heat", z=_clean(m), title=title,
          xticks=None if xticks is None else [str(t) for t in xticks],
          yticks=None if yticks is None else [str(t) for t in yticks])
