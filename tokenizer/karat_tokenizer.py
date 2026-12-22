"""Loader for the Karat-24K tokenizer (byte-level BPE, HF `tokenizers`).
    from karat_tokenizer import load, EOS
    tok = load(); ids = tok.encode(text, add_special_tokens=False).ids; text = tok.decode(ids, skip_special_tokens=False)
Chat markers (<|system|> <|user|> <|assistant|> <think> </think>) are added tokens matched inside text; the true specials
(<|endoftext|>, <|bos|>, <|pad|>, <|reserved_k|>) are NOT matched in text (encode_special_tokens=True): data never contains them
as text-derived ids; EOS is appended by id after every document."""
import os
from tokenizers import Tokenizer
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.json")


def load(path=PATH):
    tok = Tokenizer.from_file(path); tok.encode_special_tokens = True; tok.no_padding(); tok.no_truncation()
    return tok


_t = Tokenizer.from_file(PATH)
VOCAB_SIZE = _t.get_vocab_size()
EOS = _t.token_to_id("<|endoftext|>"); BOS = _t.token_to_id("<|bos|>"); PAD = _t.token_to_id("<|pad|>")
SYSTEM = _t.token_to_id("<|system|>"); USER = _t.token_to_id("<|user|>"); ASSISTANT = _t.token_to_id("<|assistant|>")
THINK = _t.token_to_id("<think>"); END_THINK = _t.token_to_id("</think>")
RESERVED = [_t.token_to_id(f"<|reserved_{i}|>") for i in range(8)]
del _t
