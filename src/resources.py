"""H2: rank correlation between a language's resource class (Joshi et al., 2020) and n*, 11 news languages, against each capable LLM (two local, one hosted). Permutation p values, Holm over all tests."""
from stats import *; from scipy import stats as st
N = pd.read_csv(RESULTS/"tables/nstar.csv"); N = N[N.task == "topic"]; g = np.random.default_rng(SEED); R = []; rho = lambda a, b: st.spearmanr(a, b)[0]
for k in ("gemma", "qwen", *hosted()):
    for m in ("lr", "e5", "ft"):
        d = N[(N.llm == k) & (N.method == m)]; j = np.array([JOSHI[CELLS[c]["lang"]] for c in d.cell]); z = np.log2(d["nstar"].where(np.isfinite(d["nstar"]), 2*d["last"])).values; r = rho(j, z); e = (d.cell != "en-news").values
        R.append(dict(llm=k, method=m, rho=r, p=(1+sum(abs(rho(g.permutation(j), z)) >= abs(r)-1e-9 for _ in range(20000)))/20001, rho_no_english=rho(j[e], z[e])))
R = pd.DataFrame(R); R["holm"] = holm(R.p); R.to_csv(RESULTS/"tables/resources.csv", index=False); print(R.round(3))
