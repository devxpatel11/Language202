"""Error analysis: which label pairs Gemma confuses, how much of the error involves place-based classes, and items where independent systems agree against the gold label."""
from stats import *; T = RESULTS/"tables"; PLACE = ("National news","State news","Kolkata","International","General news","Gulf")
R, CF = [], []
for cell, c in CELLS.items():
    g = list(c["labels"].values()); y = y_of(cell); d = llm(cell, "gemma3-4b"); fr = FR(cell); D = small(cell, "lr"); full = D[max(D)][0].argmax(1); ft = small(cell, "ft"); r = dict(cell=cell)
    pl = np.array([x.startswith(PLACE) for x in g])
    if d is not None:
        p = d.pred.values; w = p != y; r |= dict(gemma_err=w.mean(), place_share_items=pl[y].mean(), place_share_err=(pl[y] | pl[p])[w].mean(), gemma_acc_topical=(p == y)[~pl[y]].mean(), gemma_acc_place=(p == y)[pl[y]].mean() if pl[y].any() else np.nan)
        for (a, b), n in pd.Series(list(zip(y[w], p[w]))).value_counts().head(3).items(): CF.append(dict(cell=cell, gold=g[a], predicted=g[b], n=n, share_of_errors=n/w.sum()))
    for n in (16, 64, 256):
        if n in ft and pl.any(): k = ft[n].argmax(2); r |= {f"ft{n}_topical": (k == y)[:, ~pl[y]].mean(), f"ft{n}_place": (k == y)[:, pl[y]].mean()}
    ic = llm(cell, "gemma3-4b", "name-icl8")
    if ic is not None and pl.any(): m = np.arange(len(ic)); yy = y[m]; r |= {"icl_topical": (ic.pred.values == yy)[~pl[yy]].mean(), "icl_place": (ic.pred.values == yy)[pl[yy]].mean(), "zero200_topical": (d.pred.values[m] == yy)[~pl[yy]].mean(), "zero200_place": (d.pred.values[m] == yy)[pl[yy]].mean()}
    for k, t in {**{k: v[0] for k, v in LOCAL.items() if k != "gemma"}, **{t: t for t in hosted()}}.items():
        q = llm(cell, t)
        if q is not None:
            q = q.pred.values; e = q != y; r |= {f"{k}_acc_topical": (q == y)[~pl[y]].mean(), f"{k}_acc_place": (q == y)[pl[y]].mean() if pl[y].any() else np.nan, f"{k}_place_share_err": (pl[y] | (pl[np.maximum(q, 0)] & (q >= 0)))[e].mean()}
            if d is not None: r |= {f"{k}_same_as_gemma": (q == d.pred.values).mean(), f"{k}_both_wrong": ((q != y) & (d.pred.values != y)).mean(), f"{k}_both_wrong_same": ((q != y) & (q == d.pred.values)).mean()}
    a = fr == full[:100]; r |= dict(agree=a.mean(), agree_vs_gold=(a & (fr != y[:100])).mean(), either_right=((fr == y[:100]) | (full[:100] == y[:100])).mean(), fr_acc_topical=(fr == y[:100])[~pl[y[:100]]].mean(), fr_acc_place=(fr == y[:100])[pl[y[:100]]].mean() if pl[y[:100]].any() else np.nan)
    R.append(r)
R = pd.DataFrame(R); R.to_csv(T/"errors.csv", index=False); pd.DataFrame(CF).to_csv(T/"confusions.csv", index=False); print(R.round(3).to_string()); print(pd.DataFrame(CF).round(2).to_string())
