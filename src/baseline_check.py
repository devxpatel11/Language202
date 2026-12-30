"""Would better-tuned bag-of-words baselines change the picture? The development check (run_classical.py --tune) favoured C = 100 and alpha = 0.03 over the C = 10 and alpha = 0.3 used in the study.
Both settings are run here on the same training draws (10 per budget, up to 1,024 labels) and n* is compared with the original setting on those draws."""
import warnings; from joblib import Parallel, delayed; from sklearn.linear_model import LogisticRegression; from sklearn.naive_bayes import ComplementNB
from stats import *; from run_classical import feats
warnings.filterwarnings("ignore"); NS = [16, 32, 64, 128, 256, 512, 1024]; S = 10
def one(cell, s, n):
    pool = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz"); te = pd.read_csv(DATA/f"splits/{cell}.test.csv"); K = len(CELLS[cell]["labels"]); tr = pool.iloc[np.random.default_rng(SEED+s).permutation(len(pool))[:n]]
    if tr.y.nunique() < 2: return [(cell, s, n, k, np.full(len(te), tr.y.iloc[0])) for k in ("lr10", "lr100", "cnb.3", "cnb.03")]
    v = feats(); X, T = v.fit_transform(tr.text), v.transform(te.text)
    return [(cell, s, n, k, M.fit(X, tr.y).predict(T)) for k, M in (("lr10", LogisticRegression(C=10, max_iter=300)), ("lr100", LogisticRegression(C=100, max_iter=300)), ("cnb.3", ComplementNB(alpha=.3)), ("cnb.03", ComplementNB(alpha=.03)))]
if __name__ == "__main__":
    R = []
    for cell in CELLS:
        y = y_of(cell); K = len(CELLS[cell]["labels"]); W = np.ones((1, TEST_N), np.float32); D = sum(Parallel(n_jobs=2)(delayed(one)(cell, s, n) for n in NS[::-1] for s in range(S)), [])
        for k in ("lr10", "lr100", "cnb.3", "cnb.03"):
            F = mono(np.array([[np.mean([f1w(y, p, K, W)[0, 0] for c, s, m, q, p in D if m == n and q == k]) for n in NS]]))[0]
            for l in ("gemma", "qwen"):
                g = f1w(y, llm(cell, LOCAL[l][0]).pred.values, K, W)[0, 0]-MARGIN; i = np.argmax(F >= g) if (F >= g).any() else None; x = np.log2(NS)
                R.append(dict(cell=cell, setting=k, llm=l, nstar=np.inf if i is None else NS[0] if i == 0 else 2**(x[i-1]+(g-F[i-1])/(F[i]-F[i-1])*(x[i]-x[i-1])), **{f"f1_{n}": v for n, v in zip(NS, F)}))
        pd.DataFrame(R).to_csv(RESULTS/"tables/baseline_check.csv", index=False); print(cell, flush=True)
    R = pd.DataFrame(R); print(R.groupby(["llm", "setting"]).nstar.median().round(0))
