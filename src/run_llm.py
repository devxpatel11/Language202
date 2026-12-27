"""Arm B: score every test item with a local GGUF model through llama.cpp's server.

The model is given lettered options and one token of output. The prediction is the option letter with the highest
next-token probability; we also store the unconstrained top token, so format failures can be counted.
Usage: run_llm.py <server-binary> <model.gguf> <tag> [--mode zero|rev|native|icl8] [--cells a,b] [--n 400] [--set test|pool] [--port 8099]"""
import sys, time, json, argparse, subprocess, math, re, requests, numpy as np, pandas as pd
from config import *
ap = argparse.ArgumentParser(); A = ap.add_argument
A("server"); A("gguf"); A("tag"); A("--mode", default="zero"); A("--cells", default=",".join(CELLS)); A("--n", type=int, default=TEST_N)
A("--set", default="test"); A("--port", type=int, default=8099); A("--threads", type=int, default=2); A("--budget", type=int, default=512); A("--ctx", type=int, default=4096); A("--dev", action="store_true")
a = ap.parse_args(); U = f"http://127.0.0.1:{a.port}"; LET = "ABCDEFGHIJKL"
def prompt(cell, text, mode, shots=()):
    c = CELLS[cell]; g = list(c["labels"].values()); idx = list(range(len(g)))
    if mode == "rev": idx = idx[::-1]                     # sensitivity check: reversed option order
    opts = "\n".join(f"{LET[p]}. {g[i]}" for p, i in enumerate(idx))
    if mode == "alt": head = f"What is the best label for this {c['lang']} {c['noun']}?\n{opts}\nRespond with one letter and nothing else."
    else: head = f"Classify the {c['lang']} {c['noun']} by {c['what']}. Choose exactly one option.\n\n{opts}\n\nAnswer with the letter only."
    ex = "".join(f"\n\nText: {t[:400]}\nAnswer: {LET[idx.index(y)]}" for t, y in shots)
    return head + ex + f"\n\nText: {text[:600]}\nAnswer:", idx
def close_think(full):
    """Reasoning models: make sure the prompt ends after an empty, closed thinking block, so the answer is scored directly."""
    if full.rstrip().endswith("<think>"): return full.rstrip() + "\n\n</think>\n\n"
    if "qwen3" in a.tag and not full.rstrip().endswith("</think>"): return full + "<think>\n\n</think>\n\n"
    return full
def esc(x): return x.replace("\\", "\\\\").replace('"', '\\"')
def name_prompt(cell, text, mode, shots=()):
    """Answer by category name instead of letter; decoding is restricted to the listed names by a grammar."""
    c = CELLS[cell]; g = list(c["labels"].values()); o = g[::-1] if mode == "name-rev" else g; opts = "\n".join("- " + x for x in o)
    if mode == "name-alt": head = f"What is the best label for this {c['lang']} {c['noun']}? Pick one from the list.\n{opts}\nReply with the label text and nothing else."
    else: head = f"Classify the {c['lang']} {c['noun']} by {c['what']}. Choose exactly one of these categories:\n\n{opts}\n\nAnswer with the category name only, exactly as written above."
    ex = "".join(f"\n\nText: {t[:400]}\nCategory: {g[y]}" for t, y in shots)
    return head + ex + f"\n\nText: {text[:600]}\nCategory:", g
def ask_name(cell, text, mode, shots=()):
    p, g = name_prompt(cell, text, mode, shots)
    full = requests.post(U+"/apply-template", json={"messages":[{"role":"user","content":p}], "chat_template_kwargs":{"enable_thinking":False}}).json()["prompt"]
    full = close_think(full)
    r = requests.post(U+"/completion", json={"prompt":full,"n_predict":24,"temperature":0,"n_probs":1,"cache_prompt":True,"grammar":"root ::= " + " | ".join('"'+esc(x)+'"' for x in g)}).json()
    out = r["content"].strip(); lp = np.full(len(g), -30.0); ok = out in g
    lp[g.index(out) if ok else 0] = sum(t["logprob"] for t in r["completion_probabilities"]) if ok else -30
    return lp, ok, r["tokens_evaluated"], r["timings"]["prompt_n"], r["timings"]["prompt_ms"]+r["timings"]["predicted_ms"]
def ask(cell, text, mode, shots=()):
    if mode.startswith("name"): return ask_name(cell, text, mode, shots)
    p, idx = prompt(cell, text, mode, shots)
    full = requests.post(U+"/apply-template", json={"messages":[{"role":"user","content":p}], "chat_template_kwargs":{"enable_thinking":False}}).json()["prompt"]
    full = close_think(full)
    r = requests.post(U+"/completion", json={"prompt":full,"n_predict":1,"temperature":0,"n_probs":200,"cache_prompt":True}).json()
    lp = np.full(len(idx), -30.0)
    for t in r["completion_probabilities"][0]["top_logprobs"]:
        s = t["token"].strip()
        if len(s) == 1 and s in LET[:len(idx)]: j = idx[LET.index(s)]; lp[j] = np.logaddexp(lp[j], t["logprob"])
    return lp, r["content"].strip() in list(LET[:len(idx)]), r["tokens_evaluated"], r["timings"]["prompt_n"], r["timings"]["prompt_ms"]+r["timings"]["predicted_ms"]
if __name__ == "__main__":
    srv = subprocess.Popen([a.server,"-m",a.gguf,"-c",str(a.ctx),"-np","1","-t",str(a.threads),"--port",str(a.port),"--jinja","--swa-full","--cache-ram","0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                if requests.get(U+"/health", timeout=2).status_code == 200: break
            except Exception: pass
            time.sleep(1)
        for cell in a.cells.split(","):
            f = RESULTS/f"raw/llm_{a.tag}_{a.mode}_{'dev' if a.dev else a.set}_{cell}.csv"
            if f.exists(): continue
            d = pd.read_csv(str(DATA/f"splits/{cell}.{a.set}.csv") + (".gz" if a.set == "pool" else ""))
            d = d.tail(a.n) if a.set == "pool" and a.dev else d.head(a.n)
            shots = [()]*len(d)
            if a.mode.endswith("icl8"):
                from sklearn.feature_extraction.text import TfidfVectorizer
                pool = pd.read_csv(DATA/f"splits/{cell}.pool.csv.gz"); tr = pool.iloc[np.random.default_rng(SEED).permutation(len(pool))[:a.budget]]
                v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), sublinear_tf=True); S = (v.fit_transform(tr.text) @ v.transform(d.text).T).toarray().T
                shots = [[(tr.text.iloc[j], int(tr.y.iloc[j])) for j in np.argsort(-s, kind="stable")[:8][::-1]] for s in S]
            t0 = time.time(); R = []
            for i, (t, y) in enumerate(zip(d.text, d.y)):
                lp, ok, nt, pn, ms = ask(cell, t, a.mode, shots[i]); R.append([i, y, int(lp.argmax()), int(ok), nt, pn, round(ms)] + [round(float(x), 4) for x in lp])
            pd.DataFrame(R, columns=["i","y","pred","format_ok","tokens","tokens_new","ms"]+[f"lp{k}" for k in range(len(lp))]).to_csv(f, index=False)
            R = np.array([r[:7] for r in R]); print(a.tag, a.mode, cell, f"acc={np.mean(R[:,1]==R[:,2]):.3f} fmt={R[:,3].mean():.2f} tok={R[:,4].mean():.0f} {time.time()-t0:.0f}s", flush=True)
    finally: srv.terminate()
