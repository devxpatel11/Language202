"""Frozen multilingual-e5-small sentence embeddings (mean pooling, 'query: ' prefix) for every pool and test text."""
import torch, numpy as np, pandas as pd, time
from transformers import AutoModel
from encoders import *; from config import *
torch.set_num_threads(2); tk = tokenizer("e5small"); M = AutoModel.from_pretrained(f"{MODELS}/e5small").eval(); OUT = Path(MODELS).parent/"emb"; OUT.mkdir(exist_ok=True)
for cell in CELLS:
    f = OUT/f"{cell}.npz"
    if f.exists(): continue
    t = time.time(); E = {}
    for s in ["pool", "test"]:
        d = pd.read_csv(DATA/f"splits/{cell}.{s}.csv{'.gz' if s=='pool' else ''}"); x = ["query: "+q for q in d.text]; check(tk, x[:200])
        o = np.argsort([len(q) for q in x]); R = np.zeros((len(x), 384), np.float16)
        for i in range(0, len(x), 128):
            j = o[i:i+128]; b = tk([x[k] for k in j], padding=True, truncation=True, max_length=96, return_tensors="pt", return_token_type_ids=False)
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16): h = M(**b).last_hidden_state.float()
            m = b["attention_mask"][..., None]; v = (h*m).sum(1)/m.sum(1); R[j] = torch.nn.functional.normalize(v, dim=1).numpy()
        E[s] = R
    np.savez(f, **E); print(cell, {k: v.shape for k, v in E.items()}, round(time.time()-t), "s", flush=True)
