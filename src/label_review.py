"""Blind review of disputed test labels (plan in docs/PROTOCOL.md). `draw` writes the sheet without the key (contains corpus text, kept out of git); `score` joins the answers in results/raw/label_review.json with the key."""
import sys; from stats import *
SHEET, ANS = ROOT/"review", RESULTS/"raw/label_review.json"; PER = 20
def draw():
    g = np.random.default_rng(SEED+31); o = []
    for cell in CELLS:
        y = y_of(cell); a, b = [llm(cell, LOCAL[k][0]).pred.values for k in ("gemma", "qwen")]; d = np.flatnonzero((a == b) & (a != y)); i = np.sort(g.choice(d, min(PER, len(d)), replace=False))
        for r, f in zip(i, g.integers(0, 2, len(i))): o.append((cell, int(r), int(y[r]), int(a[r]), int(f)))   # f = 1: the gold label is shown second
    return pd.DataFrame(o, columns=["cell", "row", "gold", "llm", "gold_second"])
if __name__ == "__main__":
    D = draw()
    if sys.argv[1] == "draw":
        SHEET.mkdir(exist_ok=True)
        for cell, d in D.groupby("cell", sort=False):
            t = pd.read_csv(DATA/f"splits/{cell}.test.csv").text; N_ = list(CELLS[cell]["labels"].values())
            (SHEET/f"{cell}.txt").write_text("\n".join(f"{k+1}. {t[r.row][:300]}  || 1={N_[r.llm if r.gold_second else r.gold]} | 2={N_[r.gold if r.gold_second else r.llm]}" for k, r in enumerate(d.itertuples())), encoding="utf8")
    else:
        A = json.load(open(ANS))["answers"]; D["ans"] = [x for c in D.cell.unique() for x in A[c]]; assert len(D) == sum(map(len, A.values()))
        D["verdict"] = np.where(D.ans == "B", "both", np.where(D.ans == "N", "neither", np.where((D.ans == "2") == (D.gold_second == 1), "gold", "llm")))
        D["task"] = D.cell.str.endswith("news").map({True: "news", False: "subjective"}); g = np.random.default_rng(SEED); o = []
        for t, d in [("all", D), *D.groupby("task")]:
            M = np.stack([(d.verdict == v).values for v in ("gold", "llm", "both", "neither")], 1); C = d.cell.values; idx = [np.flatnonzero(C == c) for c in np.unique(C)]
            bs = np.array([M[np.concatenate([g.choice(i, len(i)) for i in idx])].mean(0) for _ in range(B)])
            for j, v in enumerate(("gold", "llm", "both", "neither")): o.append(dict(group=t, n=len(d), verdict=v, share=M[:, j].mean(), lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5)))
        pd.DataFrame(o).to_csv(RESULTS/"tables/label_review.csv", index=False); D.drop(columns="task").to_csv(RESULTS/"tables/label_review_items.csv", index=False); print(pd.DataFrame(o).round(3)); print(pd.crosstab(D.cell, D.verdict))
