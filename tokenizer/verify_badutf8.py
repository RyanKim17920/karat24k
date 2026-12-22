"""Check every doc whose GPT-2 bytes are not valid UTF-8 (encoded via retok.enc_raw) round-trips byte-exactly. Exits with 1 if one does not."""
import sys, json, numpy as np
from multiprocessing import Pool
from common import *
import verify_tok as vt

def scan(se):
    s, e = se; a = np.asarray(mm(SRC)[s:e]); ends = np.flatnonzero(a == EOS_G); p = 0; bad = []
    for q in ends:
        try: gpt2().decode_bytes(a[p:q].tolist()).decode("utf-8")
        except UnicodeDecodeError: bad.append(s + q)   # global EOS position of the bad doc
        p = q + 1
    return bad

if __name__ == "__main__":
    out = {}
    for arg in sys.argv[1:]:
        st, sp = arg.split("/"); SRC = f"{EXT_BUILD}/{st}/{sp}.bin"; a = mm(SRC); L = len(a)
        b = sorted(set([0, L] + [align(a, k) for k in range(8_000_000, L, 8_000_000)]))
        with Pool(workers("DEFAULT_WORKERS_FULL")) as pool: bad = [x for r in pool.map(scan, list(zip(b[:-1], b[1:]))) for x in r]
        eo = vt.doc_ends(a, EOS_G); an = mm(f"{vt.OUT}/{st}/{sp}.bin"); en = vt.doc_ends(an, vt.EOS_N); nbad = 0
        for q in bad:
            i = int(np.searchsorted(eo, q)); os_ = 0 if i == 0 else eo[i - 1] + 1; ns = 0 if i == 0 else en[i - 1] + 1
            ob = gpt2().decode_bytes(np.asarray(a[os_:q]).tolist()); nb = b"".join(vt.NB[j] for j in np.asarray(an[ns:en[i]]).tolist())
            nbad += ob != nb
        out[arg] = dict(invalid_utf8_docs=len(bad), mismatched=nbad); print(arg, out[arg], flush=True)
    json.dump(out, open(f"{vt.OUT}/_work/badutf8_check.json", "w"), indent=1)
    sys.exit(1 if any(r["mismatched"] for r in out.values()) else 0)
