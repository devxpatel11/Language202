"""Runner for hosted models, tested against a small fake server on this computer. No key and no outside network are used."""
import sys, json, threading, subprocess, shutil, os, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import run_api as R
from config import CELLS
KEY = "test-key-not-real-0123456789"
class Fake(BaseHTTPRequestHandler):
    n = 0; stop_at = None; seen = []
    def log_message(self, *a): pass
    def send(self, code, d):
        b = json.dumps(d).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        F = Fake; b = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); F.n += 1
        got = self.headers.get("x-goog-api-key") or self.headers.get("x-api-key") or (self.headers.get("Authorization") or "")[7:]
        if got != KEY: return self.send(401, {"error": "bad key"})
        gem = "generateContent" in self.path; p = b["contents"][0]["parts"][0]["text"] if gem else b["messages"][0]["content"]
        if gem and b["generationConfig"].get("thinkingConfig", {}).get("thinkingLevel") == "minimal": return self.send(400, {"error": "minimal is not supported"})
        if not gem and "temperature" in b: return self.send(400, {"error": "temperature is not supported for this model"})
        if F.stop_at and F.n > F.stop_at: return self.send(429, {"error": "quota: GenerateRequestsPerDay"})
        if F.n % 17 == 0: return self.send(503, {"error": "busy"})
        F.seen.append(p); o = re.findall(r"^- (.+)$", p, re.M); a = o[len(p) % len(o)]
        if gem: return self.send(200, {"candidates": [{"content": {"parts": [{"text": "**"+a+"**\n"}]}}], "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 3, "thoughtsTokenCount": 5}, "modelVersion": "fake-001"})
        self.send(200, {"content": [{"type": "text", "text": a}], "usage": {"input_tokens": 100, "output_tokens": 3}, "model": "fake-001"})
@pytest.fixture
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=s.serve_forever, daemon=True).start(); Fake.n = 0; Fake.stop_at = None; Fake.seen = []; yield f"http://127.0.0.1:{s.server_port}"; s.shutdown()
def go(url, prov, tag, key=KEY):
    env = {**os.environ, "GEMINI_API_KEY": key, "ANTHROPIC_API_KEY": key, "NO_PROXY": "127.0.0.1"}
    return subprocess.run([sys.executable, str(ROOT/"src/run_api.py"), "--provider", prov, "--model", "fake", "--tag", tag, "--base", url, "--cells", "hi-news,bn-sent", "--n", "40", "--yes"], env=env, capture_output=True, text=True)
def clean(tag):
    shutil.rmtree(ROOT/f"results/raw/api/{tag}", ignore_errors=True)
    for f in (ROOT/"results/raw").glob(f"llm_{tag}_*"): f.unlink()
@pytest.mark.skipif(not (ROOT/"data/splits/hi-news.test.csv").exists(), reason="corpus not downloaded")
@pytest.mark.parametrize("prov", ["gemini", "anthropic"])
def test_stop_resume_and_no_key_on_disk(server, prov):
    tag = "zz-fake-"+prov; clean(tag)
    try:
        Fake.stop_at = 30; r = go(server, prov, tag); assert r.returncode and "Daily or account limit" in r.stderr
        d = ROOT/f"results/raw/api/{tag}"; k = len((d/"hi-news.jsonl").read_text().splitlines()); assert 10 < k < 40
        with open(d/"hi-news.jsonl", "a") as h: h.write('{"i": 39, "rep')                          # a line cut off by a crash
        Fake.stop_at = None; Fake.seen = []; r2 = go(server, prov, tag); assert r2.returncode == 0, r2.stderr
        assert len(Fake.seen) == 80-k+1                                                          # only the missing items and one test request
        rows = (ROOT/f"results/raw/llm_{tag}_name_test_hi-news.csv").read_text().splitlines(); assert len(rows) == 41 and rows[0].startswith("i,y,pred,format_ok,tokens")
        m = json.loads((d/"meta.json").read_text()); assert m["model_reported"] == ["fake-001"] and m["settings"] == ({"temperature": True, "reasoning": "low"} if prov == "gemini" else {"temperature": False, "reasoning": "disabled"})
        assert KEY not in r.stdout+r.stderr+r2.stdout+r2.stderr and not any(KEY in f.read_text() for f in d.iterdir())
    finally: clean(tag)
@pytest.mark.skipif(not (ROOT/"data/splits/hi-news.test.csv").exists(), reason="corpus not downloaded")
def test_wrong_key_stops_at_once(server):
    try: r = go(server, "gemini", "zz-bad", "wrong"); assert r.returncode and "HTTP 401" in r.stderr and Fake.n == 1
    finally: clean("zz-bad")
def test_parse():
    g = ["Sports", "National news (India)", "State news (Odisha)", "Hate", "Not hate"]
    assert R.parse(" sports.\n", g) == (0, 1) and R.parse("National news", g) == (1, 0) and R.parse("Category: Not hate", g) == (4, 0)
    assert R.parse("Sports or Hate", g) == (-1, 0) and R.parse("", g) == (-1, 0) and R.parse("**National news (India)**", g) == (1, 1)
def test_same_prompt_as_local_runs():
    s = (ROOT/"src/run_llm.py").read_text(); ns = {"CELLS": CELLS}; i = s.index("def name_prompt"); exec(s[i:s.index("def ask_name")], ns)
    for c in CELLS: assert ns["name_prompt"](c, "abc "*300, "name")[0] == R.build_prompt(c, "abc "*300)
