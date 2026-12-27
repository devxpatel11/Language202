"""Prompt sensitivity of Gemma 3 4B: three wordings/orders and 8 retrieved examples on six cells, first 200 test items; and what each does to n* of the fine-tuned encoder."""
from stats import *; T = RESULTS/"tables"; R = []; W = weights(200, seed=SEED+3); rs = np.random.default_rng(SEED+4)
for cell in ["en-news","hi-news","ta-news","or-news","mr-hate","mr-sent"]:
    y, K = y_of(cell)[:200], len(CELLS[cell]["labels"]); D = small(cell, "ft"); ns = [n for n in D if n in BUDGETS]; C = np.stack([f1w(y, D[n].argmax(2)[:, :200], K, W).mean(1) for n in ns], 1); base = None
    for mode in ("name","name-alt","name-rev","name-icl8"):
        d = llm(cell, "gemma3-4b", mode)
        if d is None: continue
        F = f1w(y, d.pred.values[:200], K, W)[:, 0]; base = F if mode == "name" else base; df = F-base; x = crossing(ns, C, F-MARGIN)
        R.append(dict(cell=cell, mode=mode, f1=F[0], acc=(d.pred.values[:200] == y).mean(), diff=df[0], lo=np.quantile(df[1:], .025), hi=np.quantile(df[1:], .975), nstar_ft=x[0], tokens=d.tokens.values[:200].mean()))
pd.DataFrame(R).to_csv(T/"prompts.csv", index=False); print(pd.DataFrame(R).round(3).to_string())
