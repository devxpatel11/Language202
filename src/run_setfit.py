"""Check: does contrastive fine-tuning (SetFit; Tunstall et al., 2022) save labels compared with the frozen sentence encoder and with IndicBERT v2?
Same encoder as the frozen recipe (multilingual-e5-small, mean pooling, 'query: ' prefix) and the same training draws. Settings are the published defaults, not tuned:
cosine-similarity loss on pairs (target 1 = same class, 0 = different class), 20 same-class and 20 different-class pairs per item, batch 16 pairs, learning rate 2e-5, one epoch,
10% warm-up, then logistic regression (C = 1) on the sentence vectors. Word embeddings are frozen, as for IndicBERT v2, to make the run possible on two processor cores."""
import time, argparse, warnings, numpy as np, pandas as pd, torch, transformers
from transformers import AutoModel, get_linear_schedule_with_warmup
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from encoders import *; from config import *
warnings.filterwarnings("ignore"); transformers.logging.set_verbosity_error(); torch.set_num_threads(2)
SIX = ["bn-hate", "en-news", "hi-news", "mr-hate", "or-news", "ta-news"]; R, BS, LR, MAXLEN = 20, 16, 2e-5, 64
def pairs(y, g):
    """R same-class and R different-class partners for every item (an item alone in its class is paired with itself, as in the SetFit library)."""
    y = np.asarray(y); o = []
    for i in range(len(y)):
        s = np.flatnonzero(y == y[i]); s = s[s != i] if len(s) > 1 else s; d = np.flatnonzero(y != y[i])
        o += [(i, j, 1.) for j in g.choice(s, R)]+([(i, j, 0.) for j in g.choice(d, R)] if len(d) else [])
    return [o[k] for k in g.permutation(len(o))]
def train(texts, y, test, K, seed):
    torch.manual_seed(seed); g = np.random.default_rng(seed); tk = tokenizer("e5small"); check(tk, texts); M = AutoModel.from_pretrained(f"{MODELS}/e5small"); M.embeddings.word_embeddings.weight.requires_grad_(False)
    def emb(t):
        b = tk(["query: "+x for x in t], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt", return_token_type_ids=False); m = b["attention_mask"][..., None]; return (M(**b).last_hidden_state*m).sum(1)/m.sum(1)
    P = pairs(y, g); S = int(np.ceil(len(P)/BS)); opt = torch.optim.AdamW([p for p in M.parameters() if p.requires_grad], lr=LR, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, S//10, S); M.train()
    for s in range(S):
        b = P[s*BS:(s+1)*BS]; u = sorted({i for i, j, _ in b} | {j for i, j, _ in b}); w = {k: r for r, k in enumerate(u)}; E = emb([texts[k] for k in u])   # each text is encoded once per batch
        c = torch.cosine_similarity(E[[w[i] for i, _, _ in b]], E[[w[j] for _, j, _ in b]]); loss = ((c-torch.tensor([t for *_, t in b]))**2).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
    M.eval(); enc = lambda t: torch.cat([emb(t[i:i+64]) for i in range(0, len(t), 64)]).numpy(); out = np.zeros((len(test), K), np.float32)
    with torch.no_grad(): X, T = enc(texts), enc(test)
    h = LogisticRegression(max_iter=400).fit(X, y); out[:, h.classes_] = h.predict_proba(T); return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--budgets", default="16,64"); A("--seeds", default="0,1,2"); A("--cells", default=",".join(SIX)); a = ap.parse_args(); (RESULTS/"raw/setfit").mkdir(exist_ok=True, parents=True)
    for seed in map(int, a.seeds.split(",")):
        for cell in a.cells.split(","):
            d = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz"); te = pd.read_csv(DATA/f"splits/{cell}.test.csv"); o = np.random.default_rng(SEED+seed).permutation(len(d))
            for n in map(int, a.budgets.split(",")):
                f = RESULTS/f"raw/setfit/setfit_{cell}_{seed}_{n}.npy"
                if f.exists(): continue
                t = time.time(); tr = d.iloc[o[:n]]; P = train(list(tr.text), list(tr.y), list(te.text), len(CELLS[cell]["labels"]), seed); np.save(f, P.astype(np.float16)); print(cell, seed, n, round(f1_score(te.y, P.argmax(1), average="macro"), 3), round(time.time()-t), "s", flush=True)
