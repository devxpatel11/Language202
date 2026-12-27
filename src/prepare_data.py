"""Audit the source corpora, then build leak-free splits.

Cleaning: collapse whitespace; drop rows whose label is not in the label map (e.g. stray header
rows); key each text on its letters and digits only; drop every key that carries more than one
label anywhere in the corpus; keep one copy of each remaining key; pool the original splits;
draw a stratified test set of TEST_N; everything else is the training pool."""
import re, sys, glob, json, unicodedata
import pandas as pd
from sklearn.model_selection import train_test_split
from config import *
EXT = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
def norm(s): return re.sub(r"\s+", " ", str(s)).strip()
def key(s): return "".join(c for c in unicodedata.normalize("NFC", str(s)).lower() if unicodedata.category(c)[0] in "LNM")
STAMP = re.compile(r"\s*\d{1,2}:\d{2}\s*[ap]m\s*[A-Z][a-z]+ \d{1,2}, \d{4}.*$")
def fix(cell, s):
    """Remove scraper residue that leaks the label (Odia timestamp + section code, Punjabi trailing 'Print')
    and repair Marathi headlines whose UTF-8 bytes were decoded as code page 866."""
    if cell == "or-news": return norm(STAMP.sub("", s))
    if cell == "pa-news": return norm(re.sub(r"\s*Print\s*$", "", s))
    if cell == "mr-news" and re.search("[\u0430-\u044f\u0410-\u042f]{2}", s):
        t = norm(s.replace("\xa0", "\xff").encode("cp866", "ignore").decode("utf-8", "ignore"))
        return t if len(re.findall("[\u0900-\u097f]", t)) >= 5 else ""
    return s
def read(p, tc, lc, **k):
    d = pd.read_csv(p, **k) if not str(p).endswith("xlsx") else pd.read_excel(p)
    return pd.DataFrame({"text": d[tc].map(norm), "label": d[lc].astype(str).str.strip()})
def load(cell):
    c = CELLS[cell]; out = {}
    if cell.endswith("news"):
        for sp, pat in [("train","rain"),("valid","alid"),("test","est")]:
            f = [x for x in glob.glob(str(EXT/f"indic-nlp/L3Cube-IndicNews/{c['lang']}/SHC/*.csv")) if pat in x.split("/")[-1]][0]
            d = pd.read_csv(f); d.columns = [x.lower().rstrip("s") for x in d.columns]
            out[sp] = pd.DataFrame({"text": d.text.map(norm), "label": d.label.astype(str).str.strip()})
    elif cell == "mr-hate":
        for sp in ["train","valid","test"]: out[sp] = read(EXT/f"MarathiNLP/L3Cube-MahaHate/4-class/hate_{sp}.xlsx","text","label")
    elif cell == "mr-sent":
        for sp in ["train","valid","test"]: out[sp] = read(EXT/f"MarathiNLP/L3CubeMahaSent Dataset/tweets-{sp}.csv","tweet","label")
    elif cell == "mr-review":
        for sp, s in [("train","Train"),("valid","Val"),("test","Test")]: out[sp] = read(EXT/f"MarathiNLP/L3Cube-MahaSent-MD/MahaSent_MR/MahaSent_MR_{s}.csv","marathi_sentence","label")
    elif cell == "bn-hate": out["train"] = read(EXT/"Bengali-Hate-Speech-Dataset/bengali_hate_v2.0.csv","text","label")
    elif cell == "bn-sent":
        for sp, s in [("train","train"),("valid","dev"),("test","test")]: out[sp] = read(EXT/f"bnlp-resources/sentiment/sazzadcsedu/sazzadcsedu_{s}.tsv","text","class_label",sep="\t",quoting=3)
    return out
if __name__ == "__main__":
    audit = []
    for cell, c in CELLS.items():
        S = load(cell); a = dict(cell=cell, lang=c["lang"], K=len(c["labels"]), raw=sum(map(len, S.values())))
        for d in S.values(): d["key"] = d.text.map(key)
        A = pd.concat(S.values(), ignore_index=True)
        a["bad_label_rows"] = int((~A.label.isin(c["labels"])).sum())
        if "test" in S:
            tr, te = S["train"], S["test"]; seen = set(tr.key); first = tr.drop_duplicates("key").set_index("key").label
            ov = te[te.key.isin(seen)]
            a |= dict(orig_test=len(te), leak_pct=100*len(ov)/len(te), dup_pct=100*te.key.duplicated().mean(),
                      leak_label_agree=100*(ov.key.map(first).values == ov.label.values).mean() if len(ov) else float("nan"))
        A = A[A.label.isin(c["labels"]) & (A.key.str.len() >= 5)]
        nl = A.groupby("key").label.nunique(); a["conflict_keys"] = int((nl > 1).sum()); a["unique_keys"] = int(len(nl))
        A = A[A.key.map(nl) == 1].drop_duplicates("key")
        A = A.assign(y=A.label.map({l: i for i, l in enumerate(c["labels"])})).sort_values("key").reset_index(drop=True)
        pool, test = train_test_split(A, test_size=TEST_N, stratify=A.y, random_state=SEED)
        test = test.sample(frac=1, random_state=SEED); pool = pool.sample(frac=1, random_state=SEED)
        assert not set(pool.key) & set(test.key)
        raw_pool, raw_test = pool, test
        pool, test = pool.assign(text=pool.text.map(lambda s: fix(cell, s))), test.assign(text=[fix(cell, s) or s for s in test.text])
        a["texts_repaired"] = int((pool.text.values != raw_pool.text.values).sum() + (test.text.values != raw_test.text.values).sum())
        if a["texts_repaired"]:
            (DATA/"splits_raw").mkdir(exist_ok=True)
            raw_pool[["text","y"]].to_csv(DATA/f"splits_raw/{cell}.pool.csv.gz", index=False); raw_test[["text","y"]].to_csv(DATA/f"splits_raw/{cell}.test.csv", index=False)
            pool = pool.assign(key=pool.text.map(key)); pool = pool[(pool.key.str.len() >= 5) & ~pool.key.isin(set(test.text.map(key)))].drop_duplicates("key")
        a |= dict(clean=len(A), pool=len(pool), test=len(test)); audit.append(a)
        (DATA/"splits").mkdir(parents=True, exist_ok=True)
        pool[["text","y"]].to_csv(DATA/f"splits/{cell}.pool.csv.gz", index=False); test[["text","y"]].to_csv(DATA/f"splits/{cell}.test.csv", index=False)
    D = pd.DataFrame(audit); D.to_csv(RESULTS/"audit.csv", index=False); print(D.round(1).to_string())
