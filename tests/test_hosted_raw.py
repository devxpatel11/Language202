"""The stored predictions of every hosted model must follow from its stored raw replies, one reply per item, without using the parser in src/run_api.py for exact answers."""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src")); import pandas as pd, pytest; from config import *
@pytest.mark.parametrize("tag", list(hosted()) or [None])
def test_replies_match_predictions(tag):
    if tag is None: pytest.skip("no finished hosted run")
    for cell, c in CELLS.items():
        r = {}
        for line in (RESULTS/f"raw/api/{tag}/{cell}.jsonl").read_text(encoding="utf8").splitlines(): x = json.loads(line); assert x["i"] not in r, (cell, x["i"]); r[x["i"]] = x
        d = pd.read_csv(RESULTS/f"raw/llm_{tag}_name_test_{cell}.csv"); names = [n.casefold() for n in c["labels"].values()]; assert sorted(r) == list(range(TEST_N)) == list(d.i)
        for i, p, ok in zip(d.i, d.pred, d.format_ok):
            s = r[i]["reply"].strip().strip("*.`\"' ").casefold()
            if ok: assert s == names[p], (cell, i, s)
            else: assert s not in names, (cell, i, s)
