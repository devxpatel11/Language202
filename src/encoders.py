"""Pretrained encoder loading. Tokenizers are built explicitly and checked for unknown-token collapse."""
import os, torch
from tokenizers import BertWordPieceTokenizer
from transformers import PreTrainedTokenizerFast
MODELS = os.environ.get("MODELS_DIR", os.path.expanduser("~/work/models"))
def tokenizer(name):
    p = f"{MODELS}/{name}"; B = dict(cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]", unk_token="[UNK]", mask_token="[MASK]")
    if name == "muril": return PreTrainedTokenizerFast(tokenizer_object=BertWordPieceTokenizer(p+"/vocab.txt", lowercase=False, strip_accents=False)._tokenizer, **B)
    if name == "indicbert": return PreTrainedTokenizerFast(tokenizer_file=p+"/tokenizer.json", **B)
    return PreTrainedTokenizerFast(tokenizer_file=p+"/tokenizer.json", cls_token="<s>", sep_token="</s>", pad_token="<pad>", unk_token="<unk>", mask_token="<mask>")
def check(tk, texts, limit=0.10):
    ids = [i for t in texts for i in tk(t)["input_ids"]]; r = ids.count(tk.unk_token_id)/len(ids)
    assert r < limit, f"{r:.0%} unknown tokens"; return r
