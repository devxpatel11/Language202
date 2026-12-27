"""Checks of the paper's derivations: (1) power-law fits and the closed-form n*, (2) the delta-method width of log2 n* against the bootstrap,
(3) the cascade gain identity, (4) what predicts n* (resource class, fertility, number of classes; leave one language out)."""
import warnings; from scipy.optimize import curve_fit; from scipy import stats as st; from stats import *
warnings.filterwarnings("ignore"); T = RESULTS/"tables"; C, N, L = [pd.read_csv(T/f"{f}.csv") for f in ("curves","nstar","llm")]; OUT = {}
pl = lambda n, a, b, c: a-b*n**-c
rows = []
for (cell, m), g in C[C.n.isin(BUDGETS)].groupby(["cell","method"]):
    if len(g) < 5: continue
    g = g.sort_values("n"); p, _ = curve_fit(pl, g.n, g.f1, p0=(.9, 1.5, .4), bounds=([0, 0, .02], [1, 20, 3]), maxfev=20000); r2 = 1-((g.f1-pl(g.n, *p))**2).sum()/((g.f1-g.f1.mean())**2).sum(); row = dict(cell=cell, method=m, a=p[0], b=p[1], c=p[2], r2=r2)
    for k in ("gemma","llama"):
        F = L[(L.cell == cell) & (L.model == k)].f1
        if len(F): gap = p[0]-F.iloc[0]+MARGIN; row[f"nstar_{k}"] = (p[1]/gap)**(1/p[2]) if gap > 0 else np.inf; row[f"dlogn_dF_{k}"] = 1/(p[2]*gap*np.log(2)) if gap > 0 else np.inf
    rows.append(row)
P = pd.DataFrame(rows); P.to_csv(T/"powerlaw.csv", index=False); OUT["powerlaw_r2_median"] = P.groupby("method").r2.median().round(4).to_dict()
j = N[N.llm == "gemma"].merge(P, on=["cell","method"]); ok = (j["nstar"] > j["first"]) & np.isfinite(j["nstar"]) & np.isfinite(j["nstar_gemma"]); OUT["iso_vs_powerlaw_abs_log2_median"] = float(np.median(abs(np.log2(j["nstar"][ok]/j["nstar_gemma"][ok])))); OUT["iso_vs_powerlaw_n"] = int(ok.sum())
# predictors of n*
tok = pd.read_csv(RESULTS/"tokens.csv").set_index("cell")
def feats(D): return pd.DataFrame(dict(joshi=[JOSHI[CELLS[c]["lang"]] for c in D.cell], fert=[tok.loc[c,"gemma"]/tok.loc[c,"words"] for c in D.cell], logK=[np.log2(len(CELLS[c]["labels"])) for c in D.cell]), index=D.index)
res = []
for m in ("lr","e5","ft","env"):
    D = N[(N.llm == "gemma") & (N.method == m)].reset_index(drop=True)
    if len(D) < 10: continue
    z = np.log2(D["nstar"].where(np.isfinite(D["nstar"]), D["last"]*2).clip(lower=D["first"])); X = feats(D); err, base = [], []
    for lg in D.lang.unique():
        tr, te = D.lang != lg, D.lang == lg; A = np.c_[np.ones(tr.sum()), X[tr]]; w = np.linalg.solve(A.T@A+np.diag([0, 1, 1, 1]), A.T@z[tr]); err += list(np.c_[np.ones(te.sum()), X[te]]@w-z[te]); base += [z[tr].mean()-v for v in z[te]]
    err, base = np.array(err), np.array(base); nw = D.task == "topic"; F = D.F_llm; rho = lambda a, b: st.spearmanr(a, b)
    s256 = C[(C.n == 256) & (C.method == (m if m != "env" else "lr"))].set_index("cell").f1.reindex(D.cell).values
    res.append(dict(method=m, within2=(abs(err) <= 1).mean(), mae=np.median(abs(err)), base_within2=(abs(base) <= 1).mean(), base_mae=np.median(abs(base)), rho_joshi_all=rho(X.joshi, z)[0], rho_joshi_news=rho(X.joshi[nw], z[nw])[0], p_joshi_news=rho(X.joshi[nw], z[nw])[1], rho_llm=rho(F, z)[0], p_llm=rho(F, z)[1], rho_small=rho(s256, z)[0], p_small=rho(s256, z)[1], rho_gap=rho(F-s256, z)[0], censored=int((~np.isfinite(D["nstar"])).sum()), at_floor=int((D["nstar"] <= D["first"]).sum())))
pd.DataFrame(res).to_csv(T/"predictors.csv", index=False)
# H4: LLM prompt cost relative to English vs fertility (11 news cells: same prompt apart from label names)
nw = [c for c in CELLS if c.endswith("news")]; t = tok.loc[nw]; en = t.loc["en-news"]; H = pd.DataFrame(dict(text_ratio=t.gemma/en.gemma, fert=t.gemma/t.words, tok_per_char=t.gemma/t.chars, prompt_ratio=[L[(L.cell == c) & (L.model == "gemma")].tokens.mean()/L[(L.cell == "en-news") & (L.model == "gemma")].tokens.mean() for c in nw])); H.to_csv(T/"tokens_h4.csv"); g = np.random.default_rng(SEED); q = [c for c in nw if c != "en-news"]
for y in ("text_ratio","prompt_ratio"):
    r = np.corrcoef(H.loc[q,"fert"], H.loc[q,y])[0,1]; b = [np.corrcoef(H.fert[i], H[y][i])[0,1] for i in (list(g.choice(q, len(q))) for _ in range(2000))]; OUT[f"h4_r_fert_{y}"] = [float(r), *map(float, np.nanquantile(b, [.025,.975]))]
# cascade identity: gain in accuracy = share routed x (LLM accuracy - small-model accuracy) on the routed items
G = []
for cell in CELLS:
    d = llm(cell, "gemma3-4b"); y = y_of(cell)
    if d is None: continue
    for m in ("ft","lr"):
        D = small(cell, m)
        if 256 not in D: continue
        for s, p in enumerate(D[256]): i = np.argsort(p.max(1), kind="stable")[:80]; k = p.argmax(1); G.append(dict(cell=cell, method=m, seed=s, small_routed=(k[i] == y[i]).mean(), llm_routed=(d.pred.values[i] == y[i]).mean(), gain=.2*((d.pred.values[i] == y[i]).mean()-(k[i] == y[i]).mean())))
pd.DataFrame(G).to_csv(T/"cascade_routed.csv", index=False); json.dump(OUT, open(RESULTS/"theory.json","w"), indent=1); print(json.dumps(OUT, indent=1)); print(pd.DataFrame(res).round(3).T)
