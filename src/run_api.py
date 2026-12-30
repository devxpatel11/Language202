"""Score the 400 test items of every task with a hosted model (Gemini, Claude, any OpenAI-compatible service) or a local Ollama model.

Same prompt as the local runs (run_llm.py, mode "name"), one item per request, no examples. Only the Python standard library is used.
  python src/run_api.py                                        asks what to do, step by step
  python src/run_api.py --provider gemini --model gemma-4-31b-it --rpm 25   free Google AI Studio key; add --dry-run to see the cost estimate without sending anything
  python src/run_api.py --provider ollama --model gemma3:12b   no key, no cost, runs on this computer

The key is typed at a hidden prompt (or read from GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY). It is never printed or saved.
Every reply is saved as it arrives, so the run can be stopped with Ctrl+C and started again; finished items are not sent twice.
Output: results/raw/api/<tag>/<cell>.jsonl (every reply), meta.json (model, dates, settings) and results/raw/llm_<tag>_name_test_<cell>.csv."""
import sys, os, json, csv, re, time, argparse, getpass, datetime, unicodedata, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from config import CELLS, DATA, RESULTS, TEST_N
HOST = {"gemini": "https://generativelanguage.googleapis.com", "anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com/v1", "ollama": "http://127.0.0.1:11434"}
ENV = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
# USD per million tokens (input, output), only for the estimate shown before a run. Check the provider's price page first.
PRICE = {"claude-opus-5-6": (4, 20), "claude-haiku-5-5": (.10, .50), "gemini-3.1-flash-lite": (.25, 1.50)}
INR = 92.9
clean = lambda s: unicodedata.normalize("NFKC", re.sub(r"\s+", " ", s)).strip().strip("*_`\"'.:- ").casefold()
def build_prompt(cell, text):
    c = CELLS[cell]; opts = "\n".join("- " + g for g in c["labels"].values())
    return (f"Classify the {c['lang']} {c['noun']} by {c['what']}. Choose exactly one of these categories:\n\n{opts}\n\n"
            f"Answer with the category name only, exactly as written above.\n\nText: {text[:600]}\nCategory:")
def parse(reply, names):
    """Exact category name after trimming quotes, stars and case; otherwise the one category named in the reply; otherwise -1 (counted as wrong)."""
    r, g = clean(reply), [clean(n) for n in names]
    if r in g: return g.index(r), 1
    short = [clean(n.split("(")[0]) for n in names]                          # "National news" for "National news (India)"
    if short.count(r) == 1: return short.index(r), 0
    hit = [i for i, n in enumerate(g) if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", r)]
    hit = [i for i in hit if not any(i != j and g[i] in g[j] for j in hit)]   # "not hate" contains "hate": keep the longer name
    return (hit[0], 0) if len(hit) == 1 else (-1, 0)
class Refused(Exception): pass
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None      # a redirect could carry the key to another address
OPEN = urllib.request.build_opener(NoRedirect)
def post(url, body, head, timeout):
    q = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "indic-label-breakeven/1.0", **head})
    with OPEN.open(q, timeout=timeout) as r: return json.loads(r.read())
def call(a, key, prompt, opt):
    """One request. Returns reply text, input tokens, output tokens (with reasoning), and the model version the service reports."""
    if a.provider == "gemini":
        g = {"maxOutputTokens": 4096}
        if opt["temperature"]: g["temperature"] = 0
        if opt["reasoning"]: g["thinkingConfig"] = {"thinkingLevel": opt["reasoning"]}
        r = post(f"{a.base}/v1beta/models/{a.model}:generateContent", {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": g}, {"x-goog-api-key": key}, a.timeout)
        u = r.get("usageMetadata", {}); c = (r.get("candidates") or [{}])[0]
        return "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought")), u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)+u.get("thoughtsTokenCount", 0), r.get("modelVersion", a.model)
    if a.provider == "anthropic":
        b = {"model": a.model, "max_tokens": 4096 if not opt["reasoning"] else 64, "messages": [{"role": "user", "content": prompt}]}
        if opt["temperature"]: b["temperature"] = 0
        if opt["reasoning"]: b["thinking"] = {"type": opt["reasoning"]}
        r = post(f"{a.base}/v1/messages", b, {"x-api-key": key, "anthropic-version": "2023-06-01"}, a.timeout); u = r["usage"]
        return "".join(p.get("text", "") for p in r["content"]), u["input_tokens"], u["output_tokens"], r["model"]
    if a.provider == "openai":
        b = {"model": a.model, "messages": [{"role": "user", "content": prompt}]}
        if opt["temperature"]: b["temperature"] = 0
        if opt["reasoning"]: b["reasoning_effort"] = opt["reasoning"]
        r = post(f"{a.base}/chat/completions", b, {"Authorization": "Bearer "+key}, a.timeout); u = r.get("usage", {})
        return r["choices"][0]["message"].get("content") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0), r.get("model", a.model)
    b = {"model": a.model, "stream": False, "keep_alive": "30m", "messages": [{"role": "user", "content": prompt}], "options": {"temperature": 0, "seed": 0, "num_predict": 24, "num_ctx": 2048}}
    if opt["reasoning"]: b["think"] = False
    r = post(f"{a.base}/api/chat", b, {}, a.timeout); return r["message"]["content"], r.get("prompt_eval_count", 0), r.get("eval_count", 0), r["model"]
SAID = [0]
def say(msg):
    """Tell the person why nothing seems to happen, at most every 10 seconds."""
    if time.time()-SAID[0] > 10: SAID[0] = time.time(); print("\n  "+msg, flush=True)
PATIENCE = 3*3600   # seconds to keep trying one item while the service is busy or the connection is down
def stay_awake():
    """Windows only: ask the computer not to go to sleep by itself while this program runs. It ends with the program."""
    if os.name == "nt":
        try: import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except Exception: pass
def steady(a, key, prompt, opt, patience=None):
    """Retry when the service is busy; stop at once when the key, the model name or the request is refused."""
    t, start = -1, time.time()
    while t < 0 or time.time()-start < (PATIENCE if patience is None else patience):
        t += 1
        try: return call(a, key, prompt, opt)
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf8", "replace")[:600]
            if e.code == 429 and re.search(r"per ?day|daily|insufficient_quota", msg, re.I): raise Refused("Daily or account limit reached. Start the same command again after it resets; finished items are kept.")
            if e.code not in (408, 409, 429, 500, 502, 503, 504, 529): raise Refused(f"HTTP {e.code}: {msg.replace(key, '[key]') if key else msg}")
            wait = float(e.headers.get("retry-after") or 0) if (e.headers.get("retry-after") or "0").replace(".", "").isdigit() else 0
            m = re.search(r'"message":\s*"([^"\\]{1,160})', msg); say(f"The service answered HTTP {e.code} ({(m.group(1) if m else 'busy or rate limit').replace(key, '[key]') if key else 'busy'}). Waiting and trying again.")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if a.provider == "ollama" and t == 0 and "refused" in str(e).lower(): raise Refused("Ollama is not running on this computer. Open the Ollama app and start again.")
            wait = 0; say(f"No answer from the service ({type(e).__name__}). Trying again.")
        time.sleep(max(wait, min(60, 2**min(t, 6))))
    raise Refused("The service kept failing. Start the same command again later; finished items are kept.")
def settle(a, key):
    """Find the settings this model accepts: temperature 0 and as little hidden reasoning as it allows. The outcome is written to meta.json."""
    levels = {"gemini": ["minimal", "low", None], "anthropic": ["disabled", None], "openai": ["none", "minimal", "low", None], "ollama": ["off", None]}[a.provider]
    last = None
    for r in levels:
        for temp in (True, False):
            if a.provider == "ollama" and not temp: continue
            try: out = steady(a, key, build_prompt("en-news", "Local team wins the cup after extra time"), {"temperature": temp, "reasoning": r}); return {"temperature": temp, "reasoning": r}, out
            except Refused as e:
                last = e
                if "HTTP 400" not in str(e) and "HTTP 422" not in str(e): raise
                if "api key" in str(e).lower() or "api_key" in str(e).lower(): raise
    raise last
def items(cell, n):
    f = DATA/f"splits/{cell}.test.csv"
    if not f.exists(): raise SystemExit(f"{f} is missing. Run scripts/get_data.sh first.")
    with open(f, encoding="utf8", newline="") as h: d = list(csv.DictReader(h))
    return [(i, r["text"], int(r["y"])) for i, r in enumerate(d[:n])]
def run(a, key):
    stay_awake()
    d = RESULTS/f"raw/api/{a.tag}"; d.mkdir(parents=True, exist_ok=True); mf = d/"meta.json"
    print("Sending one test request (this can take a minute) ...", flush=True); full, a.timeout = a.timeout, 60 if a.provider != "ollama" else a.timeout; opt, probe = settle(a, key); a.timeout = full; now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    conf = {"provider": a.provider, "model_requested": a.model, "settings": opt, "prompt": "run_llm.py mode name", "n": a.n}
    old = json.loads(mf.read_text(encoding="utf8")) if mf.exists() else {**conf, "started": now(), "model_reported": []}
    if any(old[k] != conf[k] for k in conf): raise SystemExit(f"{mf} was made with other settings. Use another --tag.")
    print(f"Test request worked: {probe[0].strip()!r}. Settings: {opt}\n", flush=True)
    seen = set(old["model_reported"]) | {probe[3]}
    for cell in a.cells:
        f = d/f"{cell}.jsonl"; done = {}
        if f.exists():
            for line in f.read_text(encoding="utf8").splitlines():
                try: r = json.loads(line); done[r["i"]] = r
                except ValueError: pass                                   # a line cut off when the run was stopped
        D = items(cell, a.n); names = list(CELLS[cell]["labels"].values()); todo = [x for x in D if x[0] not in done]
        def one(x):
            t = time.time(); out, ti, to, mv = steady(a, key, build_prompt(cell, x[1]), opt); return {"i": x[0], "reply": out, "in": ti, "out": to, "model": mv, "time": now(), "ms": round(1000*(time.time()-t))}
        with open(f, "a", encoding="utf8") as h, ThreadPoolExecutor(a.workers) as ex:
            if f.stat().st_size and not f.read_bytes().endswith(b"\n"): h.write("\n")
            fut, gap = [], 60/a.rpm if a.rpm else 0
            def take(q): r = q.result(); done[r["i"]] = r; seen.add(r["model"]); h.write(json.dumps(r, ensure_ascii=False)+"\n"); h.flush()
            try:
                for k, x in enumerate(todo):
                    while len(fut) >= 2*a.workers: q = next(as_completed(fut)); fut.remove(q); take(q)
                    fut.append(ex.submit(one, x)); time.sleep(gap)
                    if k % 50 == 0: print(f"\r{cell}: {len(done)}/{len(D)}", end="", flush=True)
                for q in as_completed(fut): take(q)
            except BaseException:
                for q in fut: q.cancel()
                raise
            finally: mf.write_text(json.dumps({**old, "model_reported": sorted(seen), "last_used": now()}, indent=1), encoding="utf8")
        P = [(i, y, *parse(done[i]["reply"], names), done[i]["in"], done[i]["in"], done[i]["ms"], done[i]["out"]) for i, _, y in D]
        with open(RESULTS/f"raw/llm_{a.tag}_name_test_{cell}.csv", "w", encoding="utf8", newline="") as h: w = csv.writer(h, lineterminator="\n"); w.writerow("i y pred format_ok tokens tokens_new ms out".split()); w.writerows(P)
        print(f"\r{cell}: {len(D)}/{len(D)}  accuracy {sum(p[1] == p[2] for p in P)/len(P):.3f}, answers in the asked form {sum(p[3] for p in P)/len(P):.3f}, no usable answer {sum(p[2] < 0 for p in P)}", flush=True)
def ask(q, ok, default=None):
    while True:
        r = input(q).strip() or (default or "")
        if ok(r): return r
def wizard(a):
    print("Which model should label the test items?\n  1  Gemma 4 31B through Google (free: needs a Google AI Studio key, no payment card)\n  2  Ollama on this computer (free, no key, slow)\n"
          "  3  Another Gemini model (needs a Google AI Studio key; may cost money)\n  4  Claude (needs an Anthropic key; costs money)\n  5  Another service with an OpenAI-style address (needs its key; may cost money)")
    k = ask("Type 1, 2, 3, 4 or 5: ", lambda r: r in list("12345"))
    a.provider = {"1": "gemini", "2": "ollama", "3": "gemini", "4": "anthropic", "5": "openai"}[k]
    if k == "1":
        a.model, a.rpm = "gemma-4-31b-it", a.rpm or 25
        print("\nTo be sure nothing can be charged, make the key in a Google AI Studio project that has no billing set up. The run takes about four to five hours. If the daily limit is reached, start it again the next day.")
        return
    if k == "5": a.base = ask("Address of the service, for example https://api.openai.com/v1: ", lambda r: r.startswith("https://"))
    sug = {"2": "gemma3:12b", "4": "claude-opus-5-6"}.get(k, "")
    a.model = ask(f"Model name{f' (Enter = {sug})' if sug else ''}: ", bool, sug)
def main():
    p = argparse.ArgumentParser(); A = p.add_argument
    A("--provider", choices=list(HOST)); A("--model"); A("--tag"); A("--base"); A("--cells", default=",".join(CELLS)); A("--n", type=int, default=TEST_N)
    A("--rpm", type=float, default=0, help="requests per minute, 0 = no limit"); A("--workers", type=int); A("--timeout", type=float); A("--dry-run", action="store_true"); A("--yes", action="store_true", help="skip the final question (for a run you have already priced)")
    a = p.parse_args()
    if not a.provider: wizard(a)
    if not a.model: p.error("--model is needed")
    a.base = (a.base or HOST[a.provider]).rstrip("/"); a.cells = a.cells.split(","); a.tag = a.tag or re.sub(r"[^a-z0-9.]+", "-", a.model.lower()).strip("-")
    a.timeout = a.timeout or (600 if a.provider == "ollama" else 120); a.workers = a.workers or (1 if a.provider == "ollama" else 8 if a.rpm else 4)
    if a.provider != "ollama" and not a.base.startswith("https://") and not re.match(r"http://127\.0\.0\.1(:\d+)?$", a.base): raise SystemExit("The address must start with https://")
    chars = left = 0
    for c in a.cells:
        f = RESULTS/f"raw/api/{a.tag}/{c}.jsonl"; k = len(f.read_text(encoding="utf8").splitlines()) if f.exists() else 0; P = [build_prompt(c, t) for _, t, _ in items(c, a.n)]; left += max(0, len(P)-k); chars += sum(len(x) if x.isascii() else 1.2*len(x) for x in P)*max(0, len(P)-k)/len(P)
    tin = chars/2.6                                     # rough and on the high side: local tokenizers gave about 110 to 200 tokens per prompt
    print(f"\n{a.provider} / {a.model}: {left} requests left, about {tin/1e6:.2f} million input tokens.")
    if a.provider == "ollama": print("Runs on this computer. No cost.")
    elif a.model.startswith("gemma-") and a.provider == "gemini": print("Free on a Google AI Studio project without billing.")
    elif a.model in PRICE: i, o = PRICE[a.model]; usd = tin/1e6*i+left*10/1e6*o; print(f"Rough cost at the list price in this file (${i} in, ${o} out per million tokens): ${usd:.2f}, about Rs {usd*INR:.0f}.")
    else: print("No price stored for this model. Multiply the token count by the input price on the provider's page before you go on.")
    if a.dry_run: return
    if not a.yes and ask("Start now? This sends the requests. Type yes or no: ", lambda r: r.lower() in ("yes", "no")).lower() == "no": return
    key = "" if a.provider == "ollama" else (os.environ.get(ENV[a.provider]) or getpass.getpass("Paste your API key and press Enter (nothing will be shown): ")).strip()
    if a.provider != "ollama" and not key: raise SystemExit("No key given.")
    try: run(a, key); print("\nAll done. The files are in results/raw.")
    except Refused as e: raise SystemExit(f"\nStopped: {e}")
    except KeyboardInterrupt: raise SystemExit("\nStopped by you. Finished items are kept; start the same command to go on.")
if __name__ == "__main__": main()
