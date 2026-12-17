"""Build final tokenizers from a raw trained BPE (truncate merges to target size, append 16 special/added tokens at the end)."""
import json, sys
from tokenizers import Tokenizer, AddedToken
from common import *


def build(raw_path, n_total, out_path=None):
    j = json.load(open(raw_path))
    vocab = j["model"]["vocab"]; merges = j["model"]["merges"]
    nm = n_total - len(SPECIALS) - 256
    assert len(vocab) == 256 + len(merges), (len(vocab), len(merges))
    assert nm <= len(merges), (nm, len(merges))
    inv = sorted(vocab.items(), key=lambda kv: kv[1])
    keep = {k: v for k, v in inv if v < 256 + nm}
    assert len(keep) == 256 + nm
    j["model"]["vocab"] = keep; j["model"]["merges"] = merges[:nm]
    j["added_tokens"] = []
    tok = Tokenizer.from_str(json.dumps(j))
    for i, s in enumerate(SPECIALS):
        special = s not in CHAT
        tok.add_tokens([AddedToken(s, special=special, normalized=False, single_word=False, lstrip=False, rstrip=False)]) if not special else \
            tok.add_special_tokens([AddedToken(s, special=True, normalized=False)])
        assert tok.token_to_id(s) == 256 + nm + i, (s, tok.token_to_id(s))
    assert tok.get_vocab_size() == n_total
    tok.encode_special_tokens = True   # literal "<|endoftext|>" in text is plain text; chat markers (non-special) still match
    if out_path: tok.save(out_path)
    return tok


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]), sys.argv[3])
