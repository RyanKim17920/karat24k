"""Retokenize a bin of the extended build (GPT-2 uint16, EOS 50256 after every doc) with the new tokenizer, keeping doc order.
Usage: retok.py <stage>/<split> ...   (split = train | val). Writes $GOLDEN_DATA/extended_tokens/<stage>/<split>.bin (+ <split>_mask.bin for sft)
SFT: the GPT-2 mask is per token; prep_sft.py tokenized each template segment separately, so mask changes only at segment
boundaries (char-aligned). Each doc is cut into maximal runs of equal mask, each run is decoded and re-encoded separately,
and every new token inherits its run's mask (so no new token straddles an assistant/non-assistant boundary). EOS keeps its mask."""
import os, sys, json, time, hashlib
os.environ["RAYON_NUM_THREADS"] = "1"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from multiprocessing import Pool
from common import *

OUT = f"{GOLDEN_DATA}/extended_tokens"
TOK = f"{OUT}/tokenizer/tokenizer.json"
CH = 4_000_000
_tok = _a = _m = EOS_N = _B2ID = None


def enc_raw(b):
    """lossless encoding of bytes that are not valid UTF-8: valid stretches are encoded normally, each invalid byte -> its byte token"""
    ids = []; i = 0
    while i < len(b):
        try: t = b[i:].decode("utf-8"); ids += _tok.encode(t, add_special_tokens=False).ids; break
        except UnicodeDecodeError as ex:
            if ex.start > 0: ids += _tok.encode(b[i:i + ex.start].decode("utf-8"), add_special_tokens=False).ids
            ids.append(_B2ID[b[i + ex.start]]); i += ex.start + 1
    return ids


def init(src, msrc):
    global _tok, _a, _m, EOS_N, _B2ID
    from tokenizers import Tokenizer
    _tok = Tokenizer.from_file(TOK); _tok.encode_special_tokens = True
    EOS_N = _tok.token_to_id("<|endoftext|>")
    _B2ID = {b: _tok.token_to_id(c) for b, c in byte_chars().items()}; assert None not in _B2ID.values()
    _a = mm(src); _m = np.memmap(msrc, dtype=np.uint8, mode="r") if msrc else None


def work(se):
    s, e = se; a = np.asarray(_a[s:e]); enc = gpt2()
    ends = np.flatnonzero(a == EOS_G); assert len(ends) and ends[-1] == len(a) - 1
    st = dict(docs=len(ends), bytes=0, bad_utf8=0, source_tokens=int(e - s), bad_runs=0)
    if _m is None:
        texts = []; raw = {}; p = 0
        for q in ends:
            b = enc.decode_bytes(a[p:q].tolist()); p = q + 1; st["bytes"] += len(b)
            try: texts.append(b.decode("utf-8"))
            except UnicodeDecodeError: raw[len(texts)] = b; texts.append(""); st["bad_utf8"] += 1
        out = _tok.encode_batch_fast(texts, add_special_tokens=False)
        ids = []
        for k, o in enumerate(out):
            ids.append(np.asarray(enc_raw(raw[k]) if k in raw else o.ids, np.uint32)); ids.append(np.array([EOS_N], np.uint32))
        x = np.concatenate(ids); assert x.max() < 65536
        return x.astype(np.uint16), None, st
    m = np.asarray(_m[s:e]); texts, tm, raw = [], [], {}; p = 0; doc_runs = []
    for q in ends:
        d, md = a[p:q], m[p:q]; nrun = 0
        cut = np.flatnonzero(np.diff(md.astype(np.int8))) + 1 if len(md) else np.array([], np.int64)
        for r0, r1 in zip(np.r_[0, cut], np.r_[cut, len(d)]):
            if r1 <= r0: continue
            b = enc.decode_bytes(d[r0:r1].tolist()); st["bytes"] += len(b)
            try: t = b.decode("utf-8")
            except UnicodeDecodeError: raw[len(texts)] = b; t = ""; st["bad_runs"] += 1
            texts.append(t); tm.append(int(md[r0])); nrun += 1
        doc_runs.append((nrun, int(m[q]))); p = q + 1
    out = _tok.encode_batch_fast(texts, add_special_tokens=False)
    ids, ms = [], []; k = 0
    for nrun, meos in doc_runs:
        for _ in range(nrun):
            x = np.asarray(enc_raw(raw[k]) if k in raw else out[k].ids, np.uint32); ids.append(x); ms.append(np.full(len(x), tm[k], np.uint8)); k += 1
        ids.append(np.array([EOS_N], np.uint32)); ms.append(np.array([meos], np.uint8))
    x = np.concatenate(ids); assert x.max() < 65536
    return x.astype(np.uint16), np.concatenate(ms), st


def main(stage, split):
    src = f"{EXT_BUILD}/{stage}/{split}.bin"; msrc = f"{EXT_BUILD}/{stage}/{split}_mask.bin" if stage == "sft" else None
    a = mm(src); L = len(a); assert a[-1] == EOS_G
    forced = []
    if stage == "sft" and split == "train":
        mix = json.load(open(f"{EXT_BUILD}/sft/mix.json")); forced = [g["start_token"] for g in mix["groups"][1:]]
        for f in forced: assert a[f - 1] == EOS_G, f
    bounds = sorted(set([0, L] + forced + [align(a, k) for k in range(CH, L, CH)]))
    bounds = [b for b in bounds if b <= L]
    chunks = list(zip(bounds[:-1], bounds[1:]))
    od = f"{OUT}/{stage}"; os.makedirs(od, exist_ok=True)
    fo = open(f"{od}/{split}.bin.part", "wb"); fm = open(f"{od}/{split}_mask.bin.part", "wb") if msrc else None
    h = hashlib.sha256(); hm = hashlib.sha256()
    tot = dict(docs=0, bytes=0, bad_utf8=0, source_tokens=0, bad_runs=0, new_tokens=0, masked=0, max_id=0, eos=0)
    old2new = {0: 0}; t0 = time.time()
    with Pool(workers("DEFAULT_WORKERS_FULL"), initializer=init, initargs=(src, msrc)) as pool:
        for i, (x, mk, st) in enumerate(pool.imap(work, chunks, chunksize=1)):
            fo.write(x.tobytes()); h.update(x.tobytes())
            if mk is not None:
                assert len(mk) == len(x); fm.write(mk.tobytes()); hm.update(mk.tobytes()); tot["masked"] += int(mk.sum())
            for k in st: tot[k] += st[k]
            tot["new_tokens"] += len(x); tot["max_id"] = max(tot["max_id"], int(x.max())); tot["eos"] += int((x == x[-1]).sum())
            old2new[chunks[i][1]] = tot["new_tokens"]
            if i % 200 == 0 or i == len(chunks) - 1:
                el = time.time() - t0
                print(f"  {stage}/{split} chunk {i+1}/{len(chunks)} old {tot['source_tokens']/1e9:.3f}B new {tot['new_tokens']/1e9:.3f}B "
                      f"{tot['bytes']/1e9:.1f} GB text {tot['bytes']/1e6/max(el,1):.1f} MB/s eta {el/(i+1)*(len(chunks)-i-1)/60:.0f} min", flush=True)
    fo.close(); os.replace(f"{od}/{split}.bin.part", f"{od}/{split}.bin")
    if fm: fm.close(); os.replace(f"{od}/{split}_mask.bin.part", f"{od}/{split}_mask.bin")
    assert tot["source_tokens"] == L
    tot.update(stage=stage, split=split, sha256=h.hexdigest(), mask_sha256=hm.hexdigest() if msrc else None,
               bytes_per_token=tot["bytes"] / tot["new_tokens"], gpt2_bytes_per_token=tot["bytes"] / L,
               forced_boundaries={str(f): old2new[f] for f in forced}, sec=time.time() - t0)
    json.dump(tot, open(f"{od}/{split}_stats.json", "w"), indent=1)
    print(json.dumps(tot), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        st, sp = arg.split("/"); main(st, sp)
