"""Checks of the paper's derivations: (1) power-law fits and the closed-form n*, (2) the delta-method width of log2 n* against the bootstrap,
(3) the cascade gain identity, (4) what predicts n* (resource class, fertility, number of classes; leave one language out)."""
import warnings; from scipy.optimize import curve_fit; from scipy import stats as st; from stats import *
warnings.filterwarnings("ignore"); T = RESULTS/"tables"; C, N, L = [pd.read_csv(T/f"{f}.csv") for f in ("curves","nstar","llm")]; OUT = {}
pl = lambda n, a, b, c: a-b*n**-c
rows = []
for (cell, m), g in C[C.n.isin(BUDGETS)].groupby(["cell","method"]):
    if len(g) < 5: continue
    g = g.sort_values("n"); p, _ = curve_fit(pl, g.n, g.f1, p0=(.9, 1.5, .4), bounds=([0, 0, .02], [1, 20, 3]), maxfev=20000); r2 = 1-((g.f1-pl(g.n, *p))**2).sum()/((g.f1-g.f1.mean())**2).sum(); row = dict(cell=cell, method=m, a=p[0], b=p[1], c=p[2], r2=r2)
    for k in L.model.unique():
        F = L[(L.cell == cell) & (L.model == k)].f1
        if len(F): gap = p[0]-F.iloc[0]+MARGIN; row[f"nstar_{k}"] = (p[1]/gap)**(1/p[2]) if gap > 0 else np.inf; row[f"dlogn_dF_{k}"] = 1/(p[2]*gap*np.log(2)) if gap > 0 else np.inf
    rows.append(row)
P = pd.DataFrame(rows); P.to_csv(T/"powerlaw.csv", index=False); OUT["powerlaw_r2_median"] = P.groupby("method").r2.median().round(4).to_dict()
for k in L.model.unique():
    j = N[N.llm == k].merge(P, on=["cell","method"]); ok = (j["nstar"] > j["first"]) & np.isfinite(j["nstar"]) & np.isfinite(j[f"nstar_{k}"])
    if ok.sum() > 4: OUT.setdefault("iso_vs_powerlaw", {})[k] = dict(abs_log2_median=float(np.median(abs(np.log2(j["nstar"][ok]/j[f"nstar_{k}"][ok])))), n=int(ok.sum()))
j = N[N.llm == "gemma"].merge(P, on=["cell","method"]); ok = (j["nstar"] > j["first"]) & np.isfinite(j["nstar"]) & np.isfinite(j["nstar_gemma"]); OUT["iso_vs_powerlaw_abs_log2_median"] = float(np.median(abs(np.log2(j["nstar"][ok]/j["nstar_gemma"][ok])))); OUT["iso_vs_powerlaw_n"] = int(ok.sum())
# swapping the opponent: how much n* moves from Gemma to Qwen, predicted by eq. (2) from the fitted curve and the two scores, against the shape-free estimate
if "qwen" in set(N.llm):
    z = N[N.llm == "gemma"].merge(N[N.llm == "qwen"], on=["cell","method"], suffixes=("","_q")).merge(P, on=["cell","method"]); z = z[(z["nstar"] > z["first"]) & (z["nstar_q"] > z["first"]) & np.isfinite(z[["nstar","nstar_q","nstar_gemma","nstar_qwen"]]).all(axis=1)] if "nstar_qwen" in z else z[:0]
    if len(z) > 4: ob, pr = np.log2(z["nstar_q"]/z["nstar"]), np.log2(z["nstar_qwen"]/z["nstar_gemma"]); OUT["swap"] = dict(n=len(z), corr=float(np.corrcoef(ob, pr)[0,1]), abs_err_median=float(np.median(abs(ob-pr))), observed_median=float(ob.median())); pd.DataFrame(dict(cell=z.cell, method=z.method, observed=ob, predicted=pr)).to_csv(T/"swap.csv", index=False)
# the same check for every hosted model, which was scored after the curves had been fitted
for h in hosted():
    z = N[N.llm == "gemma"].merge(N[N.llm == h], on=["cell","method"], suffixes=("","_q")).merge(P, on=["cell","method"]); ph = f"nstar_{h}"; z = z[(z["nstar"] > z["first"]) & (z["nstar_q"] > z["first"]) & np.isfinite(z[["nstar","nstar_q","nstar_gemma",ph]]).all(axis=1)]
    if len(z) > 4: ob, pr = np.log2(z["nstar_q"]/z["nstar"]), np.log2(z[ph]/z["nstar_gemma"]); OUT.setdefault("swap_hosted", {})[h] = dict(n=len(z), corr=float(np.corrcoef(ob, pr)[0,1]), abs_err_median=float(np.median(abs(ob-pr))), observed_median=float(ob.median()))
# unplanned: which orders the cells better, the LLM's score or its distance to the small model's score at the largest budget (the headroom of equation (2) as observed)?
from scipy.stats import spearmanr as _sp
_L, _C = pd.read_csv(RESULTS/"tables/llm.csv"), pd.read_csv(RESULTS/"tables/curves.csv"); OUT["order"] = {}
for k in ("gemma", "qwen", *hosted()):
    for m, top in (("ft", 1024), ("lr", 4096), ("e5", 4096)):
        d = N[(N.llm == k) & (N.method == m)].set_index("cell"); z = np.log2(d["nstar"].where(np.isfinite(d["nstar"]), 2*d["last"])); f = _L[_L.model == k].set_index("cell").f1[z.index]; c = _C[(_C.method == m) & (_C.n == top)].set_index("cell").f1[z.index]
        OUT["order"][f"{k}|{m}"] = dict(score=float(_sp(z, f)[0]), headroom=float(_sp(z, c-f)[0]))
# delta method: sd(log2 n*) ~ sd(F_small(n*) - F_llm) / slope of the curve in log2 n at n*, against the bootstrap interval
W = weights(TEST_N); DM = []
for _, r in N[(N.llm == "gemma") & N.method.isin(["lr","e5","ft"])].iterrows():
    if not (r["first"] < r["nstar"] < r["last"]) or not np.isfinite(r["hi"]) or r["lo"] <= r["first"]: continue
    D = small(r.cell, r.method); ns = [n for n in D if n in BUDGETS]; y, K = y_of(r.cell), len(CELLS[r.cell]["labels"]); x = np.log2(ns); i = min(max(np.searchsorted(x, np.log2(r["nstar"])), 1), len(ns)-1)
    FF = [f1w(y, D[ns[j]].argmax(2), K, W).mean(1) for j in (i-1, i)]; G_ = f1w(y, llm(r.cell, "gemma3-4b").pred.values, K, W)[:, 0]; lam = (np.log2(r["nstar"])-x[i-1])/(x[i]-x[i-1]); d = (1-lam)*FF[0]+lam*FF[1]-G_; slope = (FF[1][0]-FF[0][0])/(x[i]-x[i-1])
    ss = [f1w(y, D[ns[j]].argmax(2), K, W[:1])[0] for j in (i-1, i)]; seedvar = np.mean([s_.var(ddof=1)/len(s_) if len(s_) > 1 else 0 for s_ in ss])
    DM.append(dict(cell=r.cell, method=r.method, nstar=r["nstar"], slope=slope, sd_gap=np.sqrt(d[1:].var()+seedvar), pred_width=3.92*np.sqrt(d[1:].var()+seedvar)/slope, boot_width=np.log2(r["hi"]/r["lo"])))
DM = pd.DataFrame(DM); DM.to_csv(T/"delta.csv", index=False); OUT["delta_corr"] = float(np.corrcoef(DM.pred_width, DM.boot_width)[0,1]); OUT["delta_ratio_median"] = float((DM.pred_width/DM.boot_width).median()); OUT["delta_n"] = len(DM); OUT["boot_width_median_log2"] = float(DM.boot_width.median())
# predictors of n*
tok = pd.read_csv(RESULTS/"tokens.csv").set_index("cell")
def feats(D): return pd.DataFrame(dict(joshi=[JOSHI[CELLS[c]["lang"]] for c in D.cell], fert=[tok.loc[c,"gemma"]/tok.loc[c,"words"] for c in D.cell], logK=[np.log2(len(CELLS[c]["labels"])) for c in D.cell]), index=D.index)
res = []
for k, m in [(k, m) for k in L.model.unique() for m in ("lr","e5","ft","env")]:
    D = N[(N.llm == k) & (N.method == m)].reset_index(drop=True)
    if len(D) < 16 and k != "gemma": continue
    z = np.log2(D["nstar"].where(np.isfinite(D["nstar"]), D["last"]*2).clip(lower=D["first"])); X = feats(D); err, base = [], []
    for lg in D.lang.unique():
        tr, te = D.lang != lg, D.lang == lg; A = np.c_[np.ones(tr.sum()), X[tr]]; w = np.linalg.solve(A.T@A+np.diag([0, 1, 1, 1]), A.T@z[tr]); err += list(np.c_[np.ones(te.sum()), X[te]]@w-z[te]); base += [z[tr].mean()-v for v in z[te]]
    err, base = np.array(err), np.array(base); nw = D.task == "topic"; F = D.F_llm; rho = lambda a, b: st.spearmanr(a, b)
    s256 = C[(C.n == 256) & (C.method == (m if m != "env" else "lr"))].set_index("cell").f1.reindex(D.cell).values
    res.append(dict(llm=k, method=m, within2=(abs(err) <= 1).mean(), mae=np.median(abs(err)), base_within2=(abs(base) <= 1).mean(), base_mae=np.median(abs(base)), rho_joshi_all=rho(X.joshi, z)[0], rho_joshi_news=rho(X.joshi[nw], z[nw])[0], p_joshi_news=rho(X.joshi[nw], z[nw])[1], rho_llm=rho(F, z)[0], p_llm=rho(F, z)[1], rho_small=rho(s256, z)[0], p_small=rho(s256, z)[1], rho_gap=rho(F-s256, z)[0], censored=int((~np.isfinite(D["nstar"])).sum()), at_floor=int((D["nstar"] <= D["first"]).sum())))
pd.DataFrame(res).to_csv(T/"predictors.csv", index=False)
# H4: LLM prompt cost relative to English vs fertility (11 news cells: same prompt apart from label names)
nw = [c for c in CELLS if c.endswith("news")]; t = tok.loc[nw]; en = t.loc["en-news"]; H = pd.DataFrame(dict(text_ratio=t.gemma/en.gemma, fert=t.gemma/t.words, tok_per_char=t.gemma/t.chars, prompt_ratio=[L[(L.cell == c) & (L.model == "gemma")].tokens.mean()/L[(L.cell == "en-news") & (L.model == "gemma")].tokens.mean() for c in nw])); H.to_csv(T/"tokens_h4.csv"); g = np.random.default_rng(SEED); q = [c for c in nw if c != "en-news"]
for y in ("text_ratio","prompt_ratio"):
    r = np.corrcoef(H.loc[q,"fert"], H.loc[q,y])[0,1]; b = [np.corrcoef(H.fert[i], H[y][i])[0,1] for i in (list(g.choice(q, len(q))) for _ in range(2000))]; OUT[f"h4_r_fert_{y}"] = [float(r), *map(float, np.nanquantile(b, [.025,.975]))]
# cascade identity: gain in accuracy = share routed x (LLM accuracy - small-model accuracy) on the routed items
G = []
for cell in CELLS:
  for k_ in [k for k in L.model.unique() if k != "llama"]:
    d = llm(cell, LOCAL[k_][0] if k_ in LOCAL else k_); y = y_of(cell)
    if d is None: continue
    for m in ("ft","lr"):
        D = small(cell, m)
        if 256 not in D: continue
        for s, p in enumerate(D[256]): i = np.argsort(p.max(1), kind="stable")[:80]; k = p.argmax(1); G.append(dict(cell=cell, llm=k_, method=m, seed=s, small_routed=(k[i] == y[i]).mean(), llm_routed=(d.pred.values[i] == y[i]).mean(), gain=.2*((d.pred.values[i] == y[i]).mean()-(k[i] == y[i]).mean())))
pd.DataFrame(G).to_csv(T/"cascade_routed.csv", index=False); json.dump(OUT, open(RESULTS/"theory.json","w"), indent=1); print(json.dumps(OUT, indent=1)); print(pd.DataFrame(res).round(3).T)
