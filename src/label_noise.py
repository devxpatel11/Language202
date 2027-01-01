"""How far does n* move if some gold labels of the test items are wrong? (Plan: docs/PROTOCOL.md, 31 Dec 2026.)
random:  a share of the test labels is replaced by another class drawn uniformly at random. Equation (9) says that the crossing point should hardly move.
towards: items on which Gemma and Qwen agree with each other and disagree with the gold label are the likeliest gold errors. A share of them is 'corrected' to the LLMs' answer.
         This favours the LLMs by construction, so it bounds the effect from above for that share."""
from stats import *
REPS = 200; R = []; W1 = np.ones((1, TEST_N), np.float32)
def nstar(y, P, ns, FL, K): F = np.array([[f1w(y, P[n], K, W1)[0].mean() for n in ns]]); return crossing(ns, F, np.array([FL-MARGIN]))[0]
if __name__ == "__main__":
    for cell in CELLS:
        y0 = y_of(cell); K = len(CELLS[cell]["labels"]); L = {k: llm(cell, t).pred.values for k, t in [("gemma", LOCAL["gemma"][0]), ("qwen", LOCAL["qwen"][0]), *((t, t) for t in hosted())]}
        dis = np.flatnonzero((L["gemma"] == L["qwen"]) & (L["gemma"] != y0)); S = {m: {n: p.argmax(2) for n, p in small(cell, m).items() if n in BUDGETS} for m in ("lr", "e5", "ft")}; g = np.random.default_rng(SEED)
        for kind, rates in (("none", [0]), ("random", [.05, .1, .2]), ("towards", [.1, .25, .5])):
            for r in rates:
                Y = []
                for _ in range(1 if kind == "none" else REPS):
                    y = y0.copy()
                    if kind == "random": i = g.choice(TEST_N, int(r*TEST_N), replace=False); y[i] = (y[i]+g.integers(1, K, len(i))) % K
                    if kind == "towards": i = g.choice(dis, int(round(r*len(dis))), replace=False); y[i] = L["gemma"][i]
                    Y.append(y)
                for m, P in S.items():
                    ns = np.array(sorted(P))
                    for k, p in L.items():
                        v = [nstar(y, P, ns, f1w(y, p, K, W1)[0, 0], K) for y in Y]; R.append(dict(cell=cell, kind=kind, rate=r, method=m, llm=k, nstar=np.percentile(v, 50, method="nearest"), disputed=len(dis)))
        pd.DataFrame(R).to_csv(RESULTS/"tables/label_noise.csv", index=False); print(cell, len(dis), flush=True)
    d = pd.DataFrame(R); print(d.groupby(["llm", "method", "kind", "rate"]).nstar.median().unstack([2, 3]).round(0))
