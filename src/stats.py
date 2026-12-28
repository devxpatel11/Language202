"""Shared statistics: weighted macro-F1 for the bootstrap, monotone learning curves, break-even search, Holm."""
import numpy as np, pandas as pd, json
from config import *
B = 2000
CLEAN = ["or-news","pa-news","mr-news"]
def y_of(cell): return pd.read_csv(DATA/f"splits/{cell}.test.csv").y.values
def weights(n, b=B, seed=SEED):
    """b multinomial item weights (rows) over n items; row 0 is the observed sample."""
    W = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=b).astype(np.float32); return np.vstack([np.ones(n, np.float32), W])
def f1w(y, preds, K, W):
    """Macro-F1 of each prediction vector in preds (S x n) under each weight row. Returns (rows x S).
    Classes with no gold item in a resample are left out of that resample's average."""
    preds = np.atleast_2d(preds); S = len(preds); num = np.zeros((len(W), S), np.float32); den = np.zeros((len(W), 1), np.float32)
    for k in range(K):
        g = (y == k).astype(np.float32); G = W @ g; P = (preds == k).astype(np.float32); tp = W @ (P*g).T; pr = W @ P.T
        ok = G > 0; num += np.where(ok[:, None], 2*tp/np.maximum(G[:, None]+pr, 1e-9), 0); den += ok[:, None]
    return num/den
def accw(y, preds, W): preds = np.atleast_2d(preds); return (W @ (preds == y).T.astype(np.float32))/W.sum(1, keepdims=True)
def mono(C):
    """Isotonic (non-decreasing) least-squares fit of each row, by the max-min formula."""
    m = C.shape[1]; cs = np.concatenate([np.zeros((len(C), 1)), np.cumsum(C, 1)], 1); out = np.empty_like(C)
    A = np.full((len(C), m, m), np.nan)
    for j in range(m):
        for k in range(j, m): A[:, j, k] = (cs[:, k+1]-cs[:, j])/(k-j+1)
    for i in range(m): out[:, i] = np.max(np.min(A[:, :i+1, i:], axis=2), axis=1)
    return out
def crossing(ns, C, target):
    """Smallest n (log2-linear interpolation) at which each monotone row reaches its target; inf = never, ns[0] = already there."""
    x = np.log2(ns); M = mono(np.atleast_2d(C)); t = np.broadcast_to(target, len(M)); out = np.full(len(M), np.inf)
    hit = M >= t[:, None]; any_ = hit.any(1); i = hit.argmax(1)
    for r in np.where(any_)[0]:
        if i[r] == 0: out[r] = ns[0]
        else: a, b = M[r, i[r]-1], M[r, i[r]]; out[r] = 2**(x[i[r]-1] + (t[r]-a)/(b-a)*(x[i[r]]-x[i[r]-1]))
    return out
def seed_weights(S, rows, g):
    """Resample training draws for the bootstrap: S-1 of the S draws with replacement, so that the bootstrap variance of the mean
    equals the unbiased s^2/S (Rao and Wu, 1988); resampling all S would understate it by (S-1)/S. Row 0 is the observed mean."""
    k = max(S-1, 1); return np.vstack([np.full(S, 1/S), g.multinomial(k, np.full(S, 1/S), size=rows-1)/k])
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); q = np.empty(m); q[o] = np.minimum(1, np.maximum.accumulate(p[o]*(m-np.arange(m)))); return q
def ece(P, y, bins=15):
    c, h = P.max(1), P.argmax(1) == y; b = np.minimum((c*bins).astype(int), bins-1); return sum(abs(c[b == k].mean()-h[b == k].mean())*(b == k).mean() for k in range(bins) if (b == k).any())
def small(cell, method, raw=False):
    """{n: (seeds x items x classes) probabilities}"""
    if method == "ft": 
        out = {}
        for f in sorted((RESULTS/"raw/ft").glob(f"indicbert_{cell}_*_*.npy")): s, n = map(int, f.stem.split("_")[-2:]); out.setdefault(n, []).append(np.load(f).astype(np.float32))
    else:
        name = {"lr":"classical","cnb":"classical","e5":"probe"}[method]; z = np.load(RESULTS/f"raw/{'rawtext_' if raw else ''}{name}_{cell}.npz"); out = {}
        for k in z.files:
            if k.startswith(method+"|"): out.setdefault(int(k.split("|")[2]), []).append((int(k.split("|")[1]), z[k].astype(np.float32)))
        out = {n: [p for _, p in sorted(v, key=lambda t: t[0])] for n, v in out.items()}
    return {n: np.stack(v) for n, v in sorted(out.items())}
def llm(cell, tag, mode="name"):
    f = RESULTS/f"raw/llm_{tag}_{mode}_test_{cell}.csv"; return pd.read_csv(f) if f.exists() else None
FR = lambda cell: np.array(["ABCDEFGHIJKL".index(x) for x in json.load(open(RESULTS/"raw/frontier_labels.json"))["labels"][cell]])
