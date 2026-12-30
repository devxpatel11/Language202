"""SetFit check (src/run_setfit.py): macro-F1 on the same draws and cells for SetFit, the frozen version of the same encoder and IndicBERT v2, and the zero-shot scores of the two LLMs."""
from stats import *
R, W1 = [], np.ones((1, TEST_N), np.float32)
for f in sorted((RESULTS/"raw/setfit").glob("setfit_*.npy")):
    cell, s, n = f.stem[7:].rsplit("_", 2); s, n = int(s), int(n); y = y_of(cell); K = len(CELLS[cell]["labels"]); g = lambda p: f1w(y, p, K, W1)[0, 0]
    R.append(dict(cell=cell, draw=s, n=n, setfit=g(np.load(f).argmax(1)), **{m: g(small(cell, m)[n][s].argmax(1)) for m in ("e5", "ft")}, **{k: g(llm(cell, LOCAL[k][0]).pred.values) for k in ("gemma", "qwen")}))
R = pd.DataFrame(R); R.to_csv(RESULTS/"tables/setfit.csv", index=False); print(R.groupby(["n", "cell"])[["setfit", "e5", "ft", "gemma", "qwen"]].mean().round(3)); print(R.groupby("n")[["setfit", "e5", "ft"]].mean().round(3), R.groupby(["n", "cell"]).size().unique())
