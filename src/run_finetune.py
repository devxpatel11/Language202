"""Arm A4: end-to-end fine-tuning of a pretrained Indic encoder (IndicBERT v2 by default, MuRIL as a check).
Word embeddings are frozen (they hold ~70% of the weights); all 12 transformer layers and the head are trained."""
import sys, time, argparse, numpy as np, pandas as pd, torch, transformers
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from encoders import *; from config import *
transformers.logging.set_verbosity_error(); torch.set_num_threads(2)
LR, BS, MAXLEN = 1e-4, 16, 64   # LR chosen on development items, see --tune
def steps_for(n): return max(200, int(np.ceil(4*n/BS)) if n <= 1024 else int(np.ceil(3*n/BS)))
def train(model, texts, y, test, K, seed, lr=LR):
    torch.manual_seed(seed); tk = tokenizer(model); check(tk, texts[:100])
    M = AutoModelForSequenceClassification.from_pretrained(f"{MODELS}/{model}", num_labels=K)
    M.bert.embeddings.word_embeddings.weight.requires_grad_(False)
    S = steps_for(len(texts)); opt = torch.optim.AdamW([p for p in M.parameters() if p.requires_grad], lr=lr, weight_decay=0.01); sch = get_linear_schedule_with_warmup(opt, S//10, S)
    g = np.random.default_rng(seed); order = []; M.train()
    enc = lambda t: tk(t, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt", return_token_type_ids=False)
    for s in range(S):
        if len(order) < BS: order += list(g.permutation(len(texts)))
        i, order = order[:BS], order[BS:]
        with torch.autocast("cpu", torch.bfloat16): loss = M(**enc([texts[j] for j in i]), labels=torch.tensor([y[j] for j in i])).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
    M.eval(); out = []
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        for i in range(0, len(test), 64): out.append(M(**enc(test[i:i+64])).logits.float().softmax(-1))
    return torch.cat(out).numpy()
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model", default="indicbert"); A("--budgets", default="64,256,1024"); A("--seeds", default="0,1,2"); A("--cells", default=",".join(CELLS)); A("--tune", action="store_true"); a = ap.parse_args()
    if a.tune:
        for cell in ["hi-news", "mr-hate"]:
            d = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz"); dev = d.tail(300); tr = d.head(256)
            for lr in [3e-5, 1e-4]:
                t = time.time(); P = train(a.model, list(tr.text), list(tr.y), list(dev.text), len(CELLS[cell]["labels"]), 0, lr); print(cell, lr, round(f1_score(dev.y, P.argmax(1), average="macro"), 3), round(time.time()-t), "s", flush=True)
        sys.exit()
    (RESULTS/"raw/ft").mkdir(exist_ok=True, parents=True)
    for seed in map(int, a.seeds.split(",")):
        for cell in a.cells.split(","):
            d = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz"); te = pd.read_csv(DATA/f"splits/{cell}.test.csv"); o = np.random.default_rng(SEED+seed).permutation(len(d))
            for n in map(int, a.budgets.split(",")):
                f = RESULTS/f"raw/ft/{a.model}_{cell}_{seed}_{n}.npy"
                if f.exists() or n > len(d): continue
                t = time.time(); tr = d.iloc[o[:n]]; P = train(a.model, list(tr.text), list(tr.y), list(te.text), len(CELLS[cell]["labels"]), seed); np.save(f, P.astype(np.float16))
                print(a.model, cell, seed, n, round(f1_score(te.y, P.argmax(1), average="macro"), 3), round(time.time()-t), "s", flush=True)
