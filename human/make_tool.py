"""Build label_tool.html: an offline page on which a person labels the first 100 test items of a task, the same items the frontier model labelled.
The page contains corpus texts, so it is for local use only and is not committed. Usage: python human/make_tool.py"""
import sys, json; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
import pandas as pd; from config import CELLS, DATA, SEED; import numpy as np
D = {}
for c, v in CELLS.items():
    t = pd.read_csv(DATA/f"splits/{c}.test.csv").head(100); o = [int(i) for i in np.random.default_rng(SEED+99).permutation(len(t))]
    D[c] = dict(lang=v["lang"], noun=v["noun"], what=v["what"], cats=list(v["labels"].values()), items=[[i, t.text[i][:600]] for i in o])
H = (ROOT/"human/template.html").read_text(encoding="utf8").replace("/*DATA*/null", json.dumps(D, ensure_ascii=False).replace("</", "<\\/"))
(ROOT/"human/label_tool.html").write_text(H, encoding="utf8"); print("written human/label_tool.html", len(H)//1024, "KB")
