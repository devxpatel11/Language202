"""All numbers reported in the paper. Writes results/tables/*.csv and results/summary.json."""
import warnings, sys
from scipy import stats as st
from stats import *
warnings.filterwarnings("ignore"); T = RESULTS/"tables"; T.mkdir(exist_ok=True); OUT = {}
METH = {"lr":"TF-IDF + LR","cnb":"TF-IDF + NB","e5":"e5-small + LR","ft":"IndicBERT v2"}; LLMS = {k: v[0] for k, v in LOCAL.items()} | {t: t for t in hosted()}
W = weights(TEST_N); rs = np.random.default_rng(SEED+1); BOOT = {}
def meanseed(F, g=rs):
    """Average over seeds; seeds are resampled with replacement in every bootstrap row except the observed one."""
    return (F*seed_weights(F.shape[1], len(F), g)).sum(1)
ci = lambda v: tuple(np.quantile(v[1:], [.025, .975]))
curve, llmrows, nstar, H1, H5, cal, acc100, H1X = [], [], [], [], [], [], [], []
for cell, c in CELLS.items():
    y, K = y_of(cell), len(c["labels"]); L = {}
    for k, tag in LLMS.items():
        d = llm(cell, tag)
        if d is None: continue
        L[k] = f1w(y, d.pred.values, K, W)[:, 0]; a = accw(y, d.pred.values, W)[:, 0]; lo, hi = ci(L[k]); top = d.pred[d.pred >= 0].value_counts(normalize=True)
        llmrows.append(dict(cell=cell, model=k, f1=L[k][0], lo=lo, hi=hi, acc=a[0], fmt=d.format_ok.mean(), tokens=d.tokens.mean(), modal_share=top.iloc[0], modal=list(c["labels"].values())[top.index[0]], chance=1/K))
    if L: L["best"] = np.max([L[k] for k in L if k in LOCAL], 0)
    P = {m: small(cell, m) for m in METH}; CV = {}
    for m, D in P.items():
        for n, p in D.items():
            v = meanseed(f1w(y, p.argmax(2), K, W)); a = accw(y, p.argmax(2), W[:1])[0]; CV[m, n] = v; lo, hi = ci(v); s1 = f1w(y, p.argmax(2), K, W[:1])[0]
            curve.append(dict(cell=cell, method=m, n=n, f1=v[0], lo=lo, hi=hi, acc=a.mean(), seeds=len(p), sd=s1.std(ddof=1) if len(p) > 1 else np.nan)); cal.append(dict(cell=cell, method=m, n=n, ece=np.mean([ece(q, y) for q in p])))
    BOOT[cell] = (L, CV)
    grid = {m: [n for n in P[m] if n in BUDGETS] for m in METH}; grid["env"] = [n for n in BUDGETS if ("lr", n) in CV and ("e5", n) in CV]
    for m in [*METH, "env"]:
        ns = grid[m]
        if len(ns) < 2: continue
        C = np.stack([CV[m, n] if m != "env" else np.max([CV[q, n] for q in ("lr","e5","ft") if (q, n) in CV], 0) for n in ns], 1)
        for k in L:
            x = crossing(ns, C, L[k]-MARGIN); q = np.quantile(x[1:], [.025, .5, .975], method="nearest")
            nstar.append(dict(cell=cell, lang=ISO[c["lang"]], task=c["task"], method=m, llm=k, nstar=x[0], lo=q[0], med=q[1], hi=q[2], first=ns[0], last=ns[-1], F_llm=L[k][0]))
    if L:   # H1: best small recipe with at most 512 labels vs best zero-shot local LLM; the choice of recipe is redone in every resample
        s = np.max([v for (m, n), v in CV.items() if n <= 512 and m != "cnb"], 0); d = s-L["best"]; H1.append(dict(cell=cell, small=s[0], llm=L["best"][0], diff=d[0], lo=ci(d)[0], hi=ci(d)[1], p_noninf=(1+(d[1:] <= -MARGIN).sum())/B, p_sup=(1+(d[1:] <= 0).sum())/B))
        for h in [k for k in L if k not in LOCAL and k != "best"]: dx = s-L[h]; H1X.append(dict(cell=cell, llm=h, small=s[0], llm_f1=L[h][0], diff=dx[0], lo=ci(dx)[0], hi=ci(dx)[1], p_noninf=(1+(dx[1:] <= -MARGIN).sum())/B, p_sup=(1+(dx[1:] <= 0).sum())/B, p_worse=(1+(dx[1:] >= 0).sum())/B))   # unplanned: the same comparison with each hosted model
        for r_, gen in [("gemma", rs)]+[(k, np.random.default_rng(SEED+10)) for k in LLMS if k not in ("gemma", "llama")]:   # H5: cascade, with each LLM as the second stage
            for m, n in [("ft", 256), ("e5", 256), ("lr", 256)]:
                if (m, n) not in CV or r_ not in L: continue
                g = llm(cell, LLMS[r_]).pred.values
                for share in (.1, .2, .3, .5):
                    q = P[m][n].argmax(2).copy(); conf = P[m][n].max(2); k = int(round(share*TEST_N))
                    for s in range(len(q)): i = np.argsort(conf[s], kind="stable")[:k]; q[s, i] = g[i]
                    v = meanseed(f1w(y, q, K, W), gen); d = v-np.maximum(CV[m, n], L[r_]); H5.append(dict(cell=cell, llm_name=r_, method=m, share=share, cascade=v[0], small=CV[m, n][0], llm=L[r_][0], diff=d[0], lo=ci(d)[0], hi=ci(d)[1]))
    # frontier labels: first 100 items, every method scored on the same 100
    W1 = weights(100, seed=SEED+2); fr = FR(cell); y1 = y[:100]; F, Ac = f1w(y1, fr, K, W1)[:, 0], accw(y1, fr, W1)[:, 0]; r = dict(cell=cell, fr_acc=Ac[0], fr_acc_lo=ci(Ac)[0], fr_acc_hi=ci(Ac)[1], fr_f1=F[0], fr_lo=ci(F)[0], fr_hi=ci(F)[1])
    for k, tag in LLMS.items():
        d = llm(cell, tag)
        if d is not None: r[f"{k}_acc"] = (d.pred.values[:100] == y1).mean()
    for m in ("lr", "e5", "ft"):
        ns = grid[m]
        if len(ns) < 2: continue
        CA = np.stack([meanseed(accw(y1, P[m][n].argmax(2)[:, :100], W1)) for n in ns], 1); CF = np.stack([meanseed(f1w(y1, P[m][n].argmax(2)[:, :100], K, W1)) for n in ns], 1)
        for nm, C, tg in (("acc", CA, Ac), ("f1", CF, F)): x = crossing(ns, C, tg-MARGIN); q = np.quantile(x[1:], [.025, .975], method="nearest"); r |= {f"{m}_n_{nm}": x[0], f"{m}_n_{nm}_lo": q[0], f"{m}_n_{nm}_hi": q[1]}
    if P["lr"]: nf = max(P["lr"]); r["full_acc"] = (P["lr"][nf][0].argmax(1)[:100] == y1).mean(); r["full_n"] = nf
    acc100.append(r); print(cell, {k: round(float(v[0]), 3) for k, v in L.items()}, "frontier acc", round(r["fr_acc"], 2), flush=True)
D = {"curves": curve, "llm": llmrows, "nstar": nstar, "h1": H1, "h5": H5, "calibration": cal, "frontier": acc100}
D = {k: pd.DataFrame(v) for k, v in D.items()}
if len(D["h1"]): D["h1"]["holm"] = holm(D["h1"].p_noninf); D["h1"]["holm_sup"] = holm(D["h1"].p_sup)
if H1X: X = pd.DataFrame(H1X); X["holm"], X["holm_sup"], X["holm_worse"] = [X.groupby("llm")[c].transform(lambda p: holm(p)) for c in ("p_noninf", "p_sup", "p_worse")]; X.to_csv(T/"h1_hosted.csv", index=False)
for k, v in D.items(): v.to_csv(T/f"{k}.csv", index=False)
