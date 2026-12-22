"""Verify retokenized extended_tokens bins against extended_build (read as flat uint16 memmaps, like the trainer)."""
import os, sys, json, hashlib, re, numpy as np
from tokenizers import Tokenizer
from common import *
OUT = f"{GOLDEN_DATA}/extended_tokens"
tok = Tokenizer.from_file(f"{OUT}/tokenizer/tokenizer.json"); tok.encode_special_tokens = True
EOS_N = tok.token_to_id("<|endoftext|>")
# id -> bytes table for the output tokenizer
U2B = {c: b for b, c in byte_chars().items()}
NB = [b""] * tok.get_vocab_size()
added = {t.content for t in tok.get_added_tokens_decoder().values()}
for s, i in tok.get_vocab().items():
    NB[i] = s.encode() if s in added else bytes(U2B[c] for c in s)
GB_ = [gpt2().decode_single_token_bytes(i) for i in range(50257)]
MK = re.compile(r"(?:^|(?<=\n))<\|(system|user|assistant)\|>\n")


def doc_ends(a, eos):
    out = []; B = 1 << 28
    for s in range(0, len(a), B): out.append(np.flatnonzero(np.asarray(a[s:s + B]) == eos) + s)
    return np.concatenate(out)


def bytemask(ids, m, table):
    return np.concatenate([np.full(len(table[i]), mm_, np.uint8) for i, mm_ in zip(ids, m)]) if len(ids) else np.zeros(0, np.uint8)


def role_mask(text):
    b = text.encode(); out = np.zeros(len(b), np.uint8); ms = list(MK.finditer(text))
    for k, mt in enumerate(ms):
        if mt.group(1) != "assistant": continue
        s = len(text[:mt.end()].encode()); e = len(text[:ms[k + 1].start()].encode()) if k + 1 < len(ms) else len(b)
        out[s:e] = 1
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 26), b""): h.update(blk)
    return h.hexdigest()


def check(stage, split, nsample=3000):
    r = dict(stage=stage, split=split)
    a_source = mm(f"{EXT_BUILD}/{stage}/{split}.bin"); a = mm(f"{OUT}/{stage}/{split}.bin")
    eo = doc_ends(a_source, EOS_G); en = doc_ends(a, EOS_N)
    r.update(tokens=int(len(a)), bytes=int(os.path.getsize(f"{OUT}/{stage}/{split}.bin")), docs=int(len(en)), docs_source=int(len(eo)),
             docs_equal=bool(len(en) == len(eo)), last_is_eos=bool(a[-1] == EOS_N), eos_frac=float(len(en) / len(a)))
    mx = 0
    for s in range(0, len(a), 1 << 28): mx = max(mx, int(np.asarray(a[s:s + (1 << 28)]).max()))
    r["max_id"] = mx; r["sha256"] = sha(f"{OUT}/{stage}/{split}.bin")
    rng = np.random.default_rng(7); idx = rng.choice(len(eo), min(nsample, len(eo)), replace=False)
    bad_rt = 0; rt_ex = []
    sft = stage == "sft"
    if sft:
        m_source = np.memmap(f"{EXT_BUILD}/{stage}/{split}_mask.bin", dtype=np.uint8, mode="r"); m_output = np.memmap(f"{OUT}/{stage}/{split}_mask.bin", dtype=np.uint8, mode="r")
        r["mask_len_equal"] = bool(len(m_output) == len(a)); r["mask_sha256"] = sha(f"{OUT}/{stage}/{split}_mask.bin")
        r["mask_frac"] = float(sum(int(np.asarray(m_output[s:s + (1 << 28)], np.int64).sum()) for s in range(0, len(m_output), 1 << 28)) / len(m_output))
        r["eos_unmasked"] = int(sum(int((np.asarray(m_output[en[s:s + (1 << 22)]]) == 0).sum()) for s in range(0, len(en), 1 << 22)))
        bad_mask = 0; role_disagree = 0; role_ex = []
    for i in idx:
        os_ = 0 if i == 0 else eo[i - 1] + 1; ns = 0 if i == 0 else en[i - 1] + 1
        source = np.asarray(a_source[os_:eo[i]]); output = np.asarray(a[ns:en[i]])
        tb = gpt2().decode_bytes(source.tolist()); nb = b"".join(NB[j] for j in output.tolist())
        if tb != nb:
            bad_rt += 1
            if len(rt_ex) < 3: rt_ex.append(dict(doc=int(i), source=tb[:120].decode("utf-8", "replace"), output=nb[:120].decode("utf-8", "replace")))
        if sft:
            bo = bytemask(source.tolist(), np.asarray(m_source[os_:eo[i]]), GB_); bn = bytemask(output.tolist(), np.asarray(m_output[ns:en[i]]), NB)
            if len(bo) != len(bn) or (bo != bn).any() or m_output[en[i]] != m_source[eo[i]]: bad_mask += 1
            rm = role_mask(tb.decode("utf-8", "replace"))
            if len(rm) != len(bn) or (rm != bn).any():
                role_disagree += 1
                if len(role_ex) < 3:
                    d = np.flatnonzero(rm[:len(bn)] != bn[:len(rm)]); j = int(d[0]) if len(d) else min(len(rm), len(bn))
                    role_ex.append(dict(doc=int(i), at=j, ctx=tb[max(0, j - 60):j + 60].decode("utf-8", "replace")))
    r.update(sampled_docs=int(len(idx)), roundtrip_bad=bad_rt, roundtrip_examples=rt_ex)
    if sft:
        r.update(byte_mask_mismatch=bad_mask, role_parse_disagree=role_disagree, role_examples=role_ex)
        if split == "train":
            st = json.load(open(f"{OUT}/sft/train_stats.json")); mix = json.load(open(f"{EXT_BUILD}/sft/mix.json"))
            gb = []
            for g in mix["groups"][1:]:
                nb_ = st["forced_boundaries"][str(g["start_token"])]
                source_doc = int(np.searchsorted(eo, g["start_token"] - 1)); output_doc = int(np.searchsorted(en, nb_ - 1))
                gb.append(dict(group=g["group"], source_start=g["start_token"], output_start=nb_, prev_is_eos=bool(a[nb_ - 1] == EOS_N),
                               doc_index_source=source_doc, doc_index_output=output_doc, same_doc=source_doc == output_doc))
            r["group_boundaries"] = gb
    print(json.dumps(r), flush=True)
    return r


if __name__ == "__main__":
    res = [check(*x.split("/")) for x in sys.argv[1:]]
    p = f"{OUT}/verify.json"; done = json.load(open(p)) if os.path.exists(p) else {}
    for r in res: done[f"{r['stage']}/{r['split']}"] = r
    json.dump(done, open(p, "w"), indent=1)
