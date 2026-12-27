"""Rupee cost model. Small model: C_s(N) = n r t w / 3600 + F + N c_s.  LLM: C_l(N) = N c_l.  V* = (n r t w / 3600 + F) / (c_l - c_s).
Usage: cost.py            -> tables for the paper
       cost.py calc n=128 llm=0.044 [w=250 r=2 t=15]   -> one calculation"""
import sys; from stats import *
BASE = dict(w=250., r=2., t=15., X=92.9, F=1.0, m=8.0)     # wage Rs/h, labels per item, s per label, Rs per USD, training run Rs, machine Rs/h
RANGE = dict(w=(100, 450), r=(1, 3), t=(8, 30), X=(85, 97), F=(.2, 100), price=(.5, 2.), nstar=None)
PRICE = {"Claude Opus 5.6":(4., 20.), "Claude Haiku 5.5":(.10, .50), "Gemini 3.1 Flash-Lite":(.25, 1.50), "Gemini 2.5 Flash-Lite":(.10, .40)}   # USD per million tokens, list, Dec 2026
OUT_TOK = 6
def label_cost(n, **k): p = BASE | k; return n*p["r"]*p["t"]*p["w"]/3600
def api_cost(tok_in, model, X=BASE["X"], out=OUT_TOK): a, b = PRICE[model]; return X*(tok_in*a+out*b)/1e6
def vstar(n, cl, cs=0., **k): p = BASE | k; return (label_cost(n, **k)+p["F"])/(cl-cs) if cl > cs else np.inf
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "calc":
        k = {a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[2:]}; n, cl = k.pop("n"), k.pop("llm"); print(f"labelling Rs {label_cost(n, **k):,.0f}; break-even volume {vstar(n, cl, **k):,.0f} items"); sys.exit()
    T = RESULTS/"tables"; N = pd.read_csv(T/"nstar.csv"); L = pd.read_csv(T/"llm.csv"); FRT = pd.read_csv(T/"frontier.csv").set_index("cell"); R = []
    S = json.load(open(RESULTS/"speed.json"))     # seconds per item on the study machine: {"gemma3-4b":..,"llama3.2-3b":..,"indicbert":..,"e5":..,"lr":..}
    for cell in CELLS:
        tok = L[(L.cell == cell) & (L.model == "gemma")].tokens.iloc[0]; row = dict(cell=cell, prompt_tokens=tok)
        for m in PRICE: row["c_"+m] = api_cost(tok, m)
        row["c_gemma_local"] = S["gemma3-4b"]*BASE["m"]/3600; cs = S["indicbert"]*BASE["m"]/3600; row["c_small"] = cs
        for m in ("env", "ft", "lr", "e5"):
            q = N[(N.cell == cell) & (N.method == m) & (N.llm == "gemma")]
            if len(q): row[f"n_gemma_{m}"] = q.nstar.iloc[0]; row[f"V_gemma_{m}"] = vstar(q.nstar.iloc[0], row["c_gemma_local"], cs)
        for m in ("ft", "lr", "e5"):
            if f"{m}_n_acc" in FRT: n = FRT.loc[cell, f"{m}_n_acc"]; row[f"n_frontier_{m}"] = n; row[f"V_frontier_{m}"] = vstar(n, row["c_Claude Opus 5.6"], cs)
        R.append(row)
    R = pd.DataFrame(R); R.to_csv(T/"cost.csv", index=False)
    # Monte Carlo over the stated ranges (independent, log-uniform), for reference label counts
    g = np.random.default_rng(SEED); k = 100000; u = lambda a, b: np.exp(g.uniform(np.log(a), np.log(b), k)); M = []
    w, r, t, X, F, pr = u(100, 450), g.integers(1, 4, k), u(8, 30), u(85, 97), u(.2, 100), u(.5, 2)
    tokmean = R.prompt_tokens.mean()
    for m in PRICE:
        for n in (64, 256, 1024): v = (n*r*t*w/3600+F)/(pr*X*(tokmean*PRICE[m][0]+OUT_TOK*PRICE[m][1])/1e6); M.append(dict(llm=m, n=n, base=vstar(n, api_cost(tokmean, m)), q05=np.quantile(v, .05), q50=np.median(v), q95=np.quantile(v, .95)))
    pd.DataFrame(M).to_csv(T/"cost_mc.csv", index=False); print(R.round(4).to_string()); print(pd.DataFrame(M).round(0).to_string())
