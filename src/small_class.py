"""Sensitivity: macro-F1 gives every class the same weight, however few test items it has. Recompute n* without classes that have fewer than 10 test items."""
from stats import *; import inspect
MIN = 10; R = []
for cell in CELLS:
    y = y_of(cell); K = len(CELLS[cell]["labels"]); c = np.bincount(y, minlength=K); keep = np.flatnonzero(c >= MIN)
    if len(keep) == K: continue
    def f(p): return np.mean([2*((p == k) & (y == k)).sum()/max(1, (p == k).sum()+(y == k).sum()) for k in keep])
    for m in ("lr", "e5", "ft"):
        P = small(cell, m); ns = np.array(sorted(P)); F = np.array([np.mean([f(q.argmax(1)) for q in P[n]]) for n in ns])
        for k, (tag, _) in LOCAL.items():
            if k == "llama": continue
            FL = f(llm(cell, tag).pred.values); G = mono(F[None])[0]; g = FL-MARGIN; x = np.log2(ns)
            i = np.argmax(G >= g) if (G >= g).any() else None; n = np.inf if i is None else ns[0] if i == 0 else 2**(x[i-1]+(g-G[i-1])/(G[i]-G[i-1])*(x[i]-x[i-1]))
            R.append(dict(cell=cell, dropped=K-len(keep), smallest=int(c.min()), method=m, llm=k, f1_llm=FL, nstar=n))
R = pd.DataFrame(R); N = pd.read_csv(RESULTS/"tables/nstar.csv").rename(columns={"nstar": "nstar_all"}); R = R.merge(N[["cell", "method", "llm", "nstar_all"]], on=["cell", "method", "llm"]); R.to_csv(RESULTS/"tables/small_class.csv", index=False); print(R.round(3).to_string())
