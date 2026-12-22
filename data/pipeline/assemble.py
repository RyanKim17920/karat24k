#!/usr/bin/env python
"""LAST pool step: write train.bin / val.bin for one stage with a given tokenizer, from the tokenizer-independent plan.

  python assemble.py <stage> <tokenizer> <outdir> [--nproc 32]
    tokenizer = gpt2                      -> GPT-2 ids copied from the pools (EOS 50256), same format as the extended build
              = /path/to/tokenizer.json   -> HF `tokenizers` byte-level BPE; every pool doc is decoded from its GPT-2 ids to the exact source
                                             bytes and re-encoded (encode_special_tokens=True, add_special_tokens=False: chat markers such as
                                             <|user|> are matched as added tokens exactly as in tokenizer/retok.py; true specials never come from text);
                                             EOS = id of --eos (default <|endoftext|>) appended after every doc. Docs whose GPT-2 bytes are not
                                             valid UTF-8 are encoded losslessly (valid stretches normally, each invalid byte -> its byte token),
                                             as tokenizer/retok.py does.
Output (<outdir>): train.bin, val.bin (flat little-endian uint16 if vocab <= 65536 else uint32, no header, EOS after every doc, doc order = plan
order), train_docsrc.npy (uint8 source id per train doc, names in mix.json), mix.json (per-source tokens in this tokenizer and in GPT-2, sha256).
val.bin = the plan's val bins (GPT-2) re-tokenized doc by doc.
"""
import argparse, hashlib, json, os, sys, time
os.environ["RAYON_NUM_THREADS"] = "1"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

CH_DOCS = 4000
_T = _B2ID = _A = _ENC = None; _EOSN = None; _DT = None
_ST = _BEG = _NT = _SR = None   # doc table (stream, start, ntok, source id) set before the Pool forks
FIM_MAP = {"<|fim_prefix|>": "<|reserved_0|>", "<|fim_middle|>": "<|reserved_1|>", "<|fim_suffix|>": "<|reserved_2|>"}   # literal -> special-token NAME
_SMAP = {}; _SMAP_SRC = set(); _SMAP_RE = None   # --special-map: literal strings -> token ids, only in docs of sources whose name contains "fim"


def bytes_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def init(tok, eos, pools):
    global _T, _B2ID, _A, _ENC, _EOSN, _DT
    _A = [mm(p) for p in pools]
    if tok == "gpt2": _T = None; _EOSN = EOS; _DT = np.uint16; return
    from tokenizers import Tokenizer
    import tiktoken
    _T = Tokenizer.from_file(tok); _T.encode_special_tokens = True; _T.no_padding(); _T.no_truncation()
    _EOSN = _T.token_to_id(eos); assert _EOSN is not None, eos
    _DT = np.uint16 if _T.get_vocab_size() <= 65536 else np.uint32
    _B2ID = {b: _T.token_to_id(c) for b, c in bytes_unicode().items()}; assert None not in _B2ID.values()
    _ENC = tiktoken.get_encoding("gpt2")
    global _SMAP_RE
    if _SMAP:
        import re
        _SMAP_RE = re.compile("(" + "|".join(re.escape(k) for k in _SMAP) + ")")
        for k, v in list(_SMAP.items()): _SMAP[k] = _T.token_to_id(v); assert _SMAP[k] is not None, v


def enc_raw(b):
    ids = []; i = 0
    while i < len(b):
        try: ids += _T.encode(b[i:].decode("utf-8"), add_special_tokens=False).ids; break
        except UnicodeDecodeError as ex:
            if ex.start > 0: ids += _T.encode(b[i:i + ex.start].decode("utf-8"), add_special_tokens=False).ids
            ids.append(_B2ID[b[i + ex.start]]); i += ex.start + 1
    return ids


def work(job):
    """job = (i0, i1) rows of the doc table -> (tokens, per-doc new lengths, n bad utf8, text bytes)"""
    i0, i1 = job
    docs = [np.asarray(_A[p][s:s + n]) for p, s, n in zip(_ST[i0:i1].tolist(), _BEG[i0:i1].tolist(), _NT[i0:i1].tolist())]
    srcs = _SR[i0:i1].tolist() if _SR is not None else [None] * len(docs)
    if _T is None:
        x = np.concatenate(docs); return x, np.array([len(d) for d in docs], np.int64), 0, 0
    texts, raw, nb = [], {}, 0
    for k, d in enumerate(docs):
        assert d[-1] == EOS
        b = _ENC.decode_bytes(d[:-1].tolist()); nb += len(b)
        try: texts.append(b.decode("utf-8"))
        except UnicodeDecodeError: raw[k] = b; texts.append("")
    out = _T.encode_batch_fast(texts, add_special_tokens=False); ids = []; ln = np.zeros(len(docs), np.int64)
    for k, o in enumerate(out):
        if _SMAP_RE is not None and srcs[k] in _SMAP_SRC and k not in raw and _SMAP_RE.search(texts[k]):
            parts = _SMAP_RE.split(texts[k]); y = []
            for j, pt in enumerate(parts):
                if j % 2: y.append(_SMAP[pt])
                elif pt: y += _T.encode(pt, add_special_tokens=False).ids
            x = np.asarray(y, np.int64)
        else: x = np.asarray(enc_raw(raw[k]) if k in raw else o.ids, np.int64)
        ids.append(x); ids.append(np.array([_EOSN])); ln[k] = len(x) + 1
    x = np.concatenate(ids); assert x.max() < np.iinfo(_DT).max
    return x.astype(_DT), ln, len(raw), nb


def write(table, path, nproc, tok, eos, pools, label=""):
    global _ST, _BEG, _NT, _SR
    _ST, _BEG, _NT = table[:3]; _SR = table[3] if len(table) > 3 else None; jobs = [(i, min(i + CH_DOCS, len(_ST))) for i in range(0, len(_ST), CH_DOCS)]
    H = hashlib.sha256(); t0 = time.time(); lens = []; bad = nb = 0; mx = 0; neos = 0
    with open(path + ".part", "wb") as fo, Pool(nproc, initializer=init, initargs=(tok, eos, pools)) as pool:
        for i, (x, ln, nbad, nbytes) in enumerate(pool.imap(work, jobs, chunksize=1)):
            fo.write(x.tobytes()); H.update(x.tobytes()); lens.append(ln); bad += nbad; nb += nbytes; mx = max(mx, int(x.max()))
            if i % 500 == 0 or i == len(jobs) - 1:
                el = time.time() - t0; print(f"  {label} chunk {i+1}/{len(jobs)} {sum(len(l) for l in lens):,} docs {sum(int(l.sum()) for l in lens)/1e9:.3f}B tok "
                                              f"eta {el/(i+1)*(len(jobs)-i-1)/60:.0f} min", flush=True)
    os.replace(path + ".part", path); L = np.concatenate(lens)
    return dict(tokens=int(L.sum()), docs=int(len(L)), sha256=H.hexdigest(), max_id=mx, bad_utf8_docs=bad, text_bytes=nb, sec=round(time.time() - t0)), L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("tokenizer"); ap.add_argument("outdir")
    ap.add_argument("--eos", default="<|endoftext|>")
    ap.add_argument("--special-map", default="", help="e.g. '<|fim_prefix|>=<|reserved_0|>,<|fim_middle|>=<|reserved_1|>,<|fim_suffix|>=<|reserved_2|>'")
    ap.add_argument("--nproc", type=int, default=workers())
    a = ap.parse_args(); t0 = time.time()
    if a.special_map == "fim": a.special_map = ",".join(f"{k}={v}" for k, v in FIM_MAP.items())
    if a.special_map and a.tokenizer != "gpt2":
        from tokenizers import Tokenizer
        _t = Tokenizer.from_file(a.tokenizer)
        for kv in a.special_map.split(","):
            k, v = kv.split("="); _SMAP[k] = v
            assert _t.token_to_id(v) is not None, f"tokenizer {a.tokenizer} has no special token named {v} (required by --special-map)"
    P = np.load(f"{POOL_BUILD}/plans/{a.stage}.npz"); PJ = json.load(open(f"{POOL_BUILD}/plans/{a.stage}.json"))
    if _SMAP: _SMAP_SRC.update(i for i, n in enumerate(PJ["src_names"]) if "fim" in n)
    pools = [f"{POOLS}/{s}/pool.bin" for s in PJ["streams"]]; starts = [np.load(f"{POOLS}/{s}/index.npz")["start"] for s in PJ["streams"]]
    st, dc, nt = P["stream"], P["doc"], P["ntok"]
    beg = np.zeros(len(dc), np.int64)
    for i in range(len(pools)): beg[st == i] = starts[i][dc[st == i]]
    od = a.outdir; os.makedirs(od, exist_ok=True)
    print(f"[assemble {a.stage}] {len(dc):,} docs {int(nt.sum())/1e9:.3f}B GPT-2 tok, tokenizer {a.tokenizer} -> {od}", flush=True)
    tr, L = write((st, beg, nt, P["src"]), f"{od}/train.bin", a.nproc, a.tokenizer, a.eos, pools, "train")
    np.save(f"{od}/train_docsrc.npy", P["src"])
    # val: GPT-2 val bins, doc by doc
    VS, VB, VN, vpools = [], [], [], []
    for vi, vp in enumerate(PJ["val"]):
        s, e = doc_bounds(vp); vpools.append(vp); VS.append(np.full(len(s), vi)); VB.append(s); VN.append(e - s)
    va, _ = write((np.concatenate(VS), np.concatenate(VB), np.concatenate(VN)), f"{od}/val.bin", a.nproc, a.tokenizer, a.eos, vpools, "val")
    names = PJ["src_names"]; per = {}
    for i, n in enumerate(names):
        m = P["src"] == i
        if m.any(): per[n] = dict(tokens=int(L[m].sum()), gpt2_tokens=int(nt[m].sum()), docs=int(m.sum()))
    tot = tr["tokens"]
    for v in per.values(): v["share"] = round(v["tokens"] / tot, 5); v["gpt2_share"] = round(v["gpt2_tokens"] / int(nt.sum()), 5)
    tokname = "gpt2" if a.tokenizer == "gpt2" else a.tokenizer
    tsha = None if a.tokenizer == "gpt2" else hashlib.sha256(open(a.tokenizer, "rb").read()).hexdigest()
    J = dict(stage=a.stage, written=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), tokenizer=tokname, tokenizer_sha256=tsha, eos_id=EOS if a.tokenizer == "gpt2" else None,
             dtype="uint16" if tr["max_id"] < 65536 else "uint32", train=tr, val=va, train_tokens=tot, train_docs=tr["docs"], per_source=per,
             src_names=names, special_map=a.special_map or None, special_map_sources=sorted(n for n in names if "fim" in n) if a.special_map else None, plan_tokens_gpt2=int(nt.sum()), wall_s=round(time.time() - t0))
    if a.tokenizer != "gpt2":
        from tokenizers import Tokenizer
        J["eos_id"] = Tokenizer.from_file(a.tokenizer).token_to_id(a.eos)
    if _SMAP:
        from tokenizers import Tokenizer
        _t = Tokenizer.from_file(a.tokenizer)
        jdump(dict(note="Stack-Edu FIM sentinel strings (Dolmino SPM format) -> special tokens, applied ONLY inside docs of FIM sources "
                        "(names containing 'fim'); keyed by token NAME so any replacement tokenizer must define these names",
                   sources=J["special_map_sources"], map={k: dict(token=v, id=_t.token_to_id(v)) for k, v in _SMAP.items()}), f"{od}/fim_map.json")
    jdump(J, f"{od}/mix.json"); status(f"assemble {a.stage} [{os.path.basename(os.path.dirname(a.tokenizer)) if a.tokenizer!='gpt2' else 'gpt2'}] -> {od}: train {tot:,} tok, {tr['docs']:,} docs, {J['wall_s']}s")
    print("ASSEMBLE DONE", json.dumps(J, indent=1), flush=True)


if __name__ == "__main__":
    main()
