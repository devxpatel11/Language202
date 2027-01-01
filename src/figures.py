"""Figures for the paper (300 dpi PNG and vector PDF). Reads results/tables only."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from stats import *
T = RESULTS/"tables"; FIGS.mkdir(exist_ok=True); R = lambda f: pd.read_csv(T/f"{f}.csv")
INK, SUB, GRID, BLUE, ORANGE, AQUA, RED = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#00b894", "#ec4647"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.edgecolor":"#bdbdbd","axes.linewidth":.7,"axes.labelcolor":INK,"text.color":INK,"xtick.color":SUB,"ytick.color":SUB,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"grid.linewidth":.6,"axes.axisbelow":True,"legend.frameon":False,"savefig.dpi":300,"savefig.bbox":"tight","pdf.fonttype":42})
SHORT = {"bn-news":"Bengali news","en-news":"English news","gu-news":"Gujarati news","hi-news":"Hindi news","kn-news":"Kannada news","ml-news":"Malayalam news","mr-news":"Marathi news","or-news":"Odia news","pa-news":"Punjabi news","ta-news":"Tamil news","te-news":"Telugu news","mr-hate":"Marathi offence","mr-sent":"Marathi tweets","mr-review":"Marathi reviews","bn-hate":"Bengali hate target","bn-sent":"Bengali comments"}
MS = {"lr":(BLUE,"o","TF-IDF + LR"),"e5":(AQUA,"s","Frozen e5-small + LR"),"ft":(ORANGE,"D","Fine-tuned IndicBERT v2")}
LS = {"gemma":"-", "qwen":(0,(5,1.5)), "llama":(0,(1,1.5))}
NAMES = {"gemma-4-31b-it": "Gemma 4 31B"}; HOST = {t: NAMES.get(t, t) for t in hosted()}; LNAME = {**{k: v[1] for k, v in LOCAL.items()}, **HOST}; LS.update({t: (0,(7,1.5,1.5,1.5)) for t in HOST})
def save(f, name): f.savefig(FIGS/f"{name}.png"); f.savefig(FIGS/f"{name}.pdf"); plt.close(f); print(name)
def xb(ax, ticks=(16, 64, 256, 1024, 4096)): ax.set_xscale("log", base=2); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks]); ax.minorticks_off()
def curves():
    C, L = R("curves"), R("llm"); f, A = plt.subplots(4, 4, figsize=(7.4, 7.6), sharex=True, sharey=True)
    for ax, c in zip(A.flat, CELLS):
        for m, (col, mk, _) in MS.items():
            d = C[(C.cell == c) & (C.method == m) & C.n.isin(BUDGETS)].sort_values("n")
            if len(d): ax.fill_between(d.n, d.lo, d.hi, color=col, alpha=.13, lw=0); ax.plot(d.n, d.f1, color=col, marker=mk, ms=3.2, lw=1.6, mec="white", mew=.4)
        for k, ls in LS.items():
            d = L[(L.cell == c) & (L.model == k)]
            if len(d): ax.axhline(d.f1.iloc[0], color=INK, lw=1.1, ls=ls)
        ax.set_title(SHORT[c], fontsize=8, loc="left", pad=3); xb(ax, (16, 128, 1024)); ax.set_ylim(0, 1)
    for ax in A[-1]: ax.set_xlabel("Labelled items")
    for ax in A[:, 0]: ax.set_ylabel("Macro-F1")
    h = [Line2D([], [], color=c, marker=m, lw=1.6, ms=4, label=l) for c, m, l in MS.values()]+[Line2D([], [], color=INK, lw=1.1, ls=LS[k], label=LNAME[k]+", zero-shot") for k in LS]
    f.legend(handles=h, loc="upper center", ncol=4 if HOST else 3, bbox_to_anchor=(.5, 1.045)); f.tight_layout(h_pad=.8, w_pad=.6); save(f, "fig3_learning_curves")
def nstar():
    N, F = R("nstar"), R("frontier").set_index("cell"); OP = ["gemma", "qwen", *HOST]; f, A = plt.subplots(1, len(OP)+1, figsize=(7.4, 4.6), sharey=True); cells = list(CELLS); off = {"lr":-.24,"e5":0,"ft":.24}
    for j, ax in enumerate(A):
        for i, c in enumerate(cells):
            for m, (col, mk, _) in MS.items():
                if j < len(OP):
                    d = N[(N.cell == c) & (N.method == m) & (N.llm == OP[j])]
                    if not len(d): continue
                    x, lo, hi = d[["nstar","lo","hi"]].iloc[0]
                else:
                    if f"{m}_n_acc" not in F or pd.isna(F.loc[c, f"{m}_n_acc"]): continue
                    x, lo, hi = F.loc[c, [f"{m}_n_acc", f"{m}_n_acc_lo", f"{m}_n_acc_hi"]]
                y = len(cells)-1-i-off[m]; cap = lambda v: 7000 if not np.isfinite(v) else v
                ax.plot([cap(lo), cap(hi)], [y, y], color=col, lw=1.3, alpha=.75, solid_capstyle="round")
                ax.plot(cap(x), y, marker=mk if np.isfinite(x) else ">", ms=4.4, color=col, mec="white", mew=.5)
        xb(ax, (16, 128, 1024)); ax.set_xlim(13, 9000); ax.axvline(4096, color="#bdbdbd", lw=.8, ls=":"); ax.set_yticks(range(len(cells))); ax.set_yticklabels([SHORT[c] for c in cells[::-1]], color=INK); ax.grid(axis="y", visible=False); ax.set_xlabel("Break-even count n*")
        ax.set_title(f"({chr(97+j)}) vs "+(LNAME[OP[j]]+"\n400 items, macro-F1" if j < len(OP) else "frontier labels\n100 items, accuracy"), fontsize=8, loc="left")
    f.legend(handles=[Line2D([], [], color=c, marker=m, lw=1.3, ms=4.5, label=l) for c, m, l in MS.values()]+[Line2D([], [], color=SUB, marker=">", lw=0, label="not reached")], loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.05)); f.tight_layout(); save(f, "fig4_breakeven")
def audit():
    a = pd.read_csv(RESULTS/"audit.csv").set_index("cell"); k = pd.read_csv(RESULTS/"leak.csv").set_index("cell"); q = [c for c in CELLS if c.endswith("news")]; q = sorted(q, key=lambda c: a.leak_pct[c]); y = np.arange(len(q)); f, A = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.15]))
    A[0].barh(y, a.leak_pct[q], color=BLUE, height=.62); [A[0].text(v+1.5, i, f"{v:.1f}", va="center", color=INK, fontsize=7.5) for i, v in enumerate(a.leak_pct[q])]; A[0].set_xlim(0, 103); A[0].set_yticks(y); A[0].set_yticklabels([SHORT[c].replace(" news", "") for c in q], color=INK); A[0].set_xlabel("Published test headlines also in training (%)"); A[0].set_title("(a) Exact duplicates across the split", fontsize=8, loc="left"); A[0].grid(axis="y", visible=False)
    for i, c in enumerate(q):
        u, s = 100*k.acc_unseen[c], 100*k.acc_all[c]; A[1].plot([u, s], [i, i], color="#bdbdbd", lw=1.6, zorder=1); A[1].plot(s, i, "o", color=ORANGE, ms=6, mec="white", mew=.8); A[1].plot(u, i, "D", color=BLUE, ms=5, mec="white", mew=.8); A[1].text(max(u, s)+1, i, f"{s-u:+.1f}", va="center", fontsize=7.5)
    A[1].set_xlabel("Accuracy of TF-IDF + LR (%)"); A[1].set_title("(b) Whole test file vs unseen items only", fontsize=8, loc="left"); A[1].grid(axis="y", visible=False); A[1].legend(handles=[Line2D([], [], marker="o", color=ORANGE, lw=0, label="whole published test file"), Line2D([], [], marker="D", color=BLUE, lw=0, label="items absent from training")], loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=7); f.tight_layout(); save(f, "fig1_leakage")
def artefact():
    f, A = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=True)
    for ax, c in zip(A, ["or-news","pa-news","mr-news"]):
        y, K = y_of(c), len(CELLS[c]["labels"])
        for raw, col, mk in ((True, ORANGE, "o"), (False, BLUE, "D")): D = small(c, "lr", raw); ns = [n for n in D if n in BUDGETS]; ax.plot(ns, [f1w(y, D[n].argmax(2), K, np.ones((1, len(y)), np.float32)).mean() for n in ns], color=col, marker=mk, ms=3.6, mec="white", mew=.4, lw=1.6)
        xb(ax, (16, 128, 1024)); ax.set_title(SHORT[c], fontsize=8, loc="left"); ax.set_xlabel("Labelled items")
    A[0].set_ylabel("Macro-F1, TF-IDF + LR"); A[0].legend(handles=[Line2D([], [], color=ORANGE, marker="o", label="text as published"), Line2D([], [], color=BLUE, marker="D", label="residue removed")], fontsize=7, loc="upper left"); f.tight_layout(); save(f, "fig2_artefacts")
def cost():
    from cost import api_cost, label_cost, vstar, BASE; f, A = plt.subplots(1, 2, figsize=(7.4, 3.1)); N = np.logspace(2, 8, 200); ax = A[0]
    for n, col in ((128, "#84b9f3"), (512, "#338ced"), (2048, "#0f4a96")): v = label_cost(n)+BASE["F"]+N*2e-5; ax.plot(N, v, color=col, lw=1.8); ax.text(1.2e2, v[0]*1.25, f"{n:,} labels", fontsize=7, color=INK, bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))
    tok = R("llm").query("model=='gemma'").tokens.mean()
    for m, ls in (("Claude Opus 5.6","-"),("Claude Haiku 5.5",(0,(4,2)))): v = N*api_cost(tok, m); ax.plot(N, v, color=INK, lw=1.3, ls=ls); i = np.searchsorted(v, 6e4 if "Opus" in m else 20); ax.text(N[i]*(.75 if "Opus" in m else 1.5), v[i]*(1.1 if "Opus" in m else .6), m, fontsize=7, ha="right" if "Opus" in m else "left")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1, 1e6); ax.set_xlabel("Items classified, N"); ax.set_ylabel("Total cost (₹)"); ax.set_title("(a) Total cost at base-case prices", fontsize=8, loc="left"); ax = A[1]; M = R("cost_mc")
    for i, (m, g) in enumerate(M.groupby("llm", sort=False)):
        for j, (_, r) in enumerate(g.iterrows()): y = len(M.llm.unique())-1-i+.22-.22*j; col = ["#84b9f3","#338ced","#0f4a96"][j]; ax.plot([r.q05, r.q95], [y, y], color=col, lw=2.2, solid_capstyle="round"); ax.plot(r.base, y, "o", ms=5, color=col, mec="white", mew=.7)
    ax.set_yticks(range(M.llm.nunique())); ax.set_yticklabels(list(M.llm.unique())[::-1], color=INK); ax.set_xscale("log"); ax.set_xlabel("Break-even volume V* (items)"); ax.set_title("(b) V*: base case and 90% range", fontsize=8, loc="left"); ax.grid(axis="y", visible=False); ax.legend(handles=[Line2D([], [], color=c, marker="o", label=f"n* = {n:,}") for n, c in zip((64, 256, 1024), ("#84b9f3","#338ced","#0f4a96"))], fontsize=7, loc="upper left", bbox_to_anchor=(0, -.2), ncol=3); f.tight_layout(); save(f, "fig7_cost")
def cascade():
    G = R("cascade_routed"); G = G[G.method == "ft"]; Q = G[G.llm == "qwen"].groupby("cell").llm_routed.mean(); HQ = {t: G[G.llm == t].groupby("cell").llm_routed.mean() for t in HOST}; G = G[G.llm == "gemma"].groupby("cell")[["small_routed","llm_routed"]].mean().reindex(list(CELLS)[::-1]).dropna(); f, ax = plt.subplots(figsize=(5.4, 3.6))
    for i, (c, r) in enumerate(G.iterrows()): v = [r.small_routed, r.llm_routed, Q.get(c, r.llm_routed), *[q[c] for q in HQ.values()]]; ax.plot([min(v), max(v)], [i, i], color="#bdbdbd", lw=1.6); ax.plot(Q.get(c, np.nan), i-.17, "s", color=AQUA, ms=5.5, mec="white", mew=.8); [ax.plot(q[c], i, "^", color=BLUE, ms=6, mec="white", mew=.8) for q in HQ.values()]; ax.plot(r.small_routed, i, "D", color=ORANGE, ms=5.5, mec="white", mew=.8); ax.plot(r.llm_routed, i+.17, "o", color=INK, ms=6, mec="white", mew=.8)
    ax.set_yticks(range(len(G))); ax.set_yticklabels([SHORT[c] for c in G.index], color=INK); ax.grid(axis="y", visible=False); ax.set_xlabel("Accuracy on the 20% of items the encoder is least sure of"); ax.legend(handles=[Line2D([], [], marker="D", color=ORANGE, lw=0, label="IndicBERT v2 (256 labels)"), Line2D([], [], marker="o", color=INK, lw=0, label="Gemma 3 4B"), Line2D([], [], marker="s", color=AQUA, lw=0, label="Qwen3 8B"), *[Line2D([], [], marker="^", color=BLUE, lw=0, label=n) for n in HOST.values()]], loc="upper center", bbox_to_anchor=(.42, 1.12), ncol=3+len(HOST), columnspacing=1, handletextpad=.2); f.tight_layout(); save(f, "fig8_cascade")
def theory():
    C, N, L, P, D = R("curves"), R("nstar"), R("llm"), R("powerlaw"), R("delta"); f, A = plt.subplots(1, 3, figsize=(7.4, 2.75)); ax = A[0]
    for c, col in (("hi-news", "#6aabf1"), ("bn-sent", "#0f4a96")):
        q = C[(C.cell == c) & (C.method == "lr") & C.n.isin(BUDGETS)].sort_values("n"); p = P[(P.cell == c) & (P.method == "lr")].iloc[0]; x = np.logspace(4, 13, 100, base=2); g = L[(L.cell == c) & (L.model == "gemma")].f1.iloc[0]; n0 = N[(N.cell == c) & (N.method == "lr") & (N.llm == "gemma")].nstar.iloc[0]
        ax.plot(x, p.a-p.b*x**-p.c, color=col, lw=1.5); ax.plot(q.n, q.f1, "o", ms=3.6, color=col, mec="white", mew=.4); ax.plot([14, n0], [g, g], color=col, lw=.9, ls=(0, (4, 2))); ax.plot([n0, n0], [0, g], color=col, lw=.9, ls=(0, (4, 2))); ax.text(*((15, g+.02) if c == "bn-sent" else (n0*1.25, g-.075)), "Gemma,"+(" " if c == "bn-sent" else chr(10))+SHORT[c], fontsize=6.3, va="bottom" if c == "bn-sent" else "center")
    xb(ax, (16, 256, 4096)); ax.set_ylim(0, 1.03); ax.set_xlabel("Labelled items"); ax.set_ylabel("Macro-F1"); ax.set_title("(a) TF-IDF fits and n*", fontsize=8, loc="left"); ax = A[1]
    for m, (col, mk, lab) in MS.items():
        q = P[(P.method == m) & np.isfinite(P.dlogn_dF_gemma)]
        if not len(q): continue
        gap = q.apply(lambda r: r.a-L[(L.cell == r.cell) & (L.model == "gemma")].f1.iloc[0]+MARGIN, axis=1); ax.plot(gap, 2**(.01*q.dlogn_dF_gemma), mk, color=col, ms=4.4, mec="white", mew=.5, label=lab)
    x = np.linspace(.015, .7, 200)
    for c_, ls in ((.2, "-"), (.6, (0, (4, 2)))): ax.plot(x, 2**(.01/(c_*x*np.log(2))), color=SUB, lw=.9, ls=ls, zorder=0, label="_"); ax.text(*((.33, 1.19) if c_ == .2 else (.012, 1.02)), f"c = {c_}", fontsize=6.3, color=SUB)
    ax.set_ylim(1, 2.2); ax.set_xlabel("Headroom g"); ax.set_ylabel("Growth of n* per LLM point (×)"); ax.set_title("(b) Sensitivity, eq. (3)", fontsize=8, loc="left"); ax = A[2]; hi = max(D.pred_width.max(), D.boot_width.max())*1.05; ax.plot([0, hi], [0, hi], color="#bdbdbd", lw=1)
    for m, (col, mk, lab) in MS.items(): q = D[D.method == m]; ax.plot(q.boot_width, q.pred_width, mk, color=col, ms=4.4, mec="white", mew=.5)
    ax.set_xlabel("Bootstrap width (doublings)"); ax.set_ylabel("Width from eq. (4)"); ax.set_title("(c) Precision, eq. (4)", fontsize=8, loc="left")
    f.legend(handles=[Line2D([], [], color=c, marker=m, lw=0, ms=4.5, label=l) for c, m, l in MS.values()], loc="upper center", ncol=3, bbox_to_anchor=(.55, 1.08)); f.tight_layout(w_pad=1.2); save(f, "fig5_theory")
def place():
    E = R("errors"); E = E[E.cell.str.endswith("news")]; H = list(HOST); X = ["gemma_acc","qwen_acc",*[f"{t}_acc" for t in H],"ft16","ft64","ft256","fr_acc"]; lab = ["Gemma 3 4B\nzero-shot","Qwen3 8B\nzero-shot",*[HOST[t]+"\nzero-shot" for t in H],"IndicBERT\n16 labels","IndicBERT\n64 labels","IndicBERT\n256 labels","Frontier\nzero-shot"]; a = 2+len(H); Z = [*range(a), a+3]; f, ax = plt.subplots(figsize=(6.4, 3.3))
    for kind, col, mk, name in (("topical", BLUE, "o", "topical categories"), ("place", ORANGE, "D", "place-based or catch-all")):
        M = np.array([E[f"{x}_{kind}"].values for x in X]); ax.plot(range(a, a+3), M[a:a+3], color=col, lw=.7, alpha=.22); ax.plot(range(a, a+3), np.nanmean(M[a:a+3], 1), color=col, lw=2, marker=mk, ms=6, mec="white", mew=.8, label=name)
        for i in Z: ax.plot(np.full(M.shape[1], i), M[i], ".", color=col, alpha=.3, ms=4); ax.plot(i, np.nanmean(M[i]), color=col, marker=mk, ms=6, mec="white", mew=.8)
        for i in range(a+4): ax.annotate(f"{100*np.nanmean(M[i]):.0f}", (i, np.nanmean(M[i])), textcoords="offset points", xytext=(0, 8 if kind == "topical" else -14) if i not in Z else (7, -3), ha="center" if i not in Z else "left", fontsize=7.5, color=INK)
    ax.set_xticks(range(a+4)); ax.set_xticklabels(lab, color=INK); ax.set_ylim(0, 1); ax.set_ylabel("Accuracy"); ax.grid(axis="x", visible=False); ax.legend(loc="lower right", fontsize=7.5); f.tight_layout(); save(f, "fig6_place")
if __name__ == "__main__":
    import sys
    for g in (sys.argv[1:] or ["audit","artefact","curves","nstar","theory","place","cost","cascade"]): globals()[g]()
