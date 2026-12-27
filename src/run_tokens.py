"""Token counts of the 400 test texts per cell. Usage: run_tokens.py <column> <server-url | hf:model-folder>"""
import sys, requests, pandas as pd; from config import *
col, src = sys.argv[1:3]; f = RESULTS/"tokens.csv"
if src.startswith("hf:"):
    from encoders import tokenizer; tk = tokenizer(src[3:]); fn = lambda s: len(tk(s, add_special_tokens=False)["input_ids"])
else: fn = lambda s: len(requests.post(src+"/tokenize", json={"content": s, "add_special": False}).json()["tokens"])
R = []
for c in CELLS:
    d = pd.read_csv(DATA/f"splits/{c}.test.csv"); R.append(dict(cell=c, words=d.text.str.split().str.len().mean(), chars=d.text.str.len().mean(), **{col: d.text.map(fn).mean()}))
R = pd.DataFrame(R)
if f.exists(): O = pd.read_csv(f); R = O.drop(columns=[col], errors="ignore").merge(R[["cell", col]], on="cell")
R.to_csv(f, index=False); print(R.round(2).to_string())
