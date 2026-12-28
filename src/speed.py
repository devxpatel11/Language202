"""Seconds per classified item on the study machine (2 cores), measured with nothing else running. LLM times come from the saved runs."""
import time, torch, json, joblib; from encoders import *; from config import *; import pandas as pd, numpy as np
from transformers import AutoModelForSequenceClassification, AutoModel
torch.set_num_threads(2); d = pd.read_csv(DATA/"splits/hi-news.test.csv").text.tolist(); out = {}
for name, cls in (("indicbert", AutoModelForSequenceClassification), ("e5small", AutoModel)):
    tk = tokenizer(name); M = cls.from_pretrained(f"{MODELS}/{name}").eval(); ts = []
    for _ in range(4):
        t = time.time()
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
            for i in range(0, len(d), 64): M(**tk(d[i:i+64], padding=True, truncation=True, max_length=64, return_tensors="pt", return_token_type_ids=False))
        ts.append((time.time()-t)/len(d))
    out["e5" if name == "e5small" else name] = min(ts[1:])
g = [pd.read_csv(RESULTS/f"raw/llm_gemma3-4b_name_test_{c}.csv").ms.mean()/1000 for c in CELLS if c.endswith("news") and c != "bn-news"]; out["gemma3-4b"] = float(np.mean(g))   # Bengali was timed while other jobs ran
q = [pd.read_csv(RESULTS/f"raw/llm_qwen3-8b_name_test_{c}.csv").ms.mean()/1000 for c in CELLS if c.endswith("news")]; out["qwen3-8b"] = float(np.mean(q))
json.dump(out, open(RESULTS/"speed.json", "w"), indent=1); print(out)
