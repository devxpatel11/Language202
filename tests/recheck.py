"""Independent recomputation of the headline numbers from raw predictions, using scikit-learn and plain loops instead of src/stats.py.
Usage: python tests/recheck.py   (prints each number next to the value in results/tables; exits with an error on a mismatch)"""
import glob, json, re, sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from sklearn.isotonic import IsotonicRegression
sys.path.insert(0, "src"); from config import CELLS, BUDGETS, LOCAL, hosted; MODELS = {k: v[0] for k, v in LOCAL.items()} | {t: t for t in hosted()}
bad = 0; T = lambda f: pd.read_csv(f"results/tables/{f}.csv")
def chk(name, a, b, tol=2e-3):
    global bad; ok = (np.isinf(a) and np.isinf(b)) or abs(a-b) <= tol*max(1, abs(b)); bad += not ok
    if not ok: print("MISMATCH", name, a, b)
def solve(ns, f, target):
    m = IsotonicRegression().fit_transform(np.log2(ns), f)
    if m[0] >= target: return ns[0]
    for i in range(1, len(ns)):
        if m[i] >= target: x0, x1 = np.log2(ns[i-1]), np.log2(ns[i]); return 2**(x0+(target-m[i-1])*(x1-x0)/(m[i]-m[i-1]))
    return np.inf
C, L, N, F = T("curves"), T("llm"), T("nstar"), T("frontier").set_index("cell"); lab = json.load(open("results/raw/frontier_labels.json"))["labels"]; n_checked = 0
for cell, c in CELLS.items():
    K = range(len(c["labels"])); y = pd.read_csv(f"data/splits/{cell}.test.csv").y.values; mf = lambda p, k=400: f1_score(y[:k], p[:k], average="macro", labels=sorted(set(y[:k])), zero_division=0); G = {}
    for k, tag in MODELS.items():
        d = pd.read_csv(f"results/raw/llm_{tag}_name_test_{cell}.csv"); assert (d.y.values == y).all() and list(d.i) == list(range(400)); G[k] = mf(d.pred.values); r = L[(L.cell == cell) & (L.model == k)].iloc[0]; chk(f"{cell} {k} f1", G[k], r.f1); chk(f"{cell} {k} acc", accuracy_score(y, d.pred), r.acc); n_checked += 2
    P = {"ft": {}, "lr": {}, "e5": {}}
    for f in glob.glob(f"results/raw/ft/indicbert_{cell}_*.npy"): s, n = map(int, re.findall(r"_(\d+)_(\d+)\.npy", f)[0]); P["ft"].setdefault(n, []).append(np.load(f).astype(np.float32).argmax(1))
    for m, z in (("lr", np.load(f"results/raw/classical_{cell}.npz")), ("e5", np.load(f"results/raw/probe_{cell}.npz"))):
        for k in z.files:
            q = k.split("|")
            if q[0] == m: P[m].setdefault(int(q[2]), []).append(z[k].astype(np.float32).argmax(1))
    for m in P:
        ns = sorted(n for n in P[m] if n in BUDGETS); f = [np.mean([mf(p) for p in P[m][n]]) for n in ns]
        for n, v in zip(ns, f): chk(f"{cell} {m} {n}", v, C[(C.cell == cell) & (C.method == m) & (C.n == n)].f1.iloc[0]); n_checked += 1
        for k in G: chk(f"{cell} {m} {k} n*", solve(ns, f, G[k]-.01), N[(N.cell == cell) & (N.method == m) & (N.llm == k)].nstar.iloc[0], 2e-2); n_checked += 1
        fr = np.array(["ABCDEFGHIJKL".index(x) for x in lab[cell]]); a = [np.mean([accuracy_score(y[:100], p[:100]) for p in P[m][n]]) for n in ns]; chk(f"{cell} {m} frontier n*", solve(ns, a, accuracy_score(y[:100], fr)-.01), F.loc[cell, f"{m}_n_acc"], 2e-2); n_checked += 1
    chk(f"{cell} frontier acc", accuracy_score(y[:100], fr), F.loc[cell, "fr_acc"]); n_checked += 1
print("checked", n_checked, "numbers;", bad, "mismatches"); sys.exit(bad > 0)
